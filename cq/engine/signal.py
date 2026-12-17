"""
信号生成与无资金统计评估 (cq.engine.signal)

提供双轨信号研究闭环：
1. 生成层：向量化函数（配合 cq.engine.guard.check_lookahead）与循环状态机
   `generate_signal(step_fn, panel)`（通过 `SignalContext` 严格 [:t+1] 物理隔离）。
2. 评估层：`analyze_signal(signal, panel, ...)` 统一按信号形态路由至连续因子评估
   （IC/RankIC/ICIR、分层收益与单调性、多空净值、换手与覆盖率）或离散事件评估
   （触发统计、多期远期收益/胜率/盈亏比、持仓窗口 MAE/MFE）。
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
from numba import njit
import numpy as np

from cq.engine.context import _BaseStepContext
from cq.engine.panel import Panel, is_real_numeric_or_bool, nan_safe_float
from cq.engine.time_utils import resolve_annualization_factor


def _average_rank(x: np.ndarray) -> np.ndarray:
    """
    向量化计算 1D 有限数组的 1-based 平均秩（零 Python 循环，精确处理并列值）。
    无并列值时走快路径直接赋 1..n；存在并列值时用 np.repeat 一步生成平均秩。
    """
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)

    if n <= 1:
        if n == 1:
            ranks[0] = 1.0
        return ranks

    diff = np.empty(n, dtype=np.bool_)
    diff[0] = True
    diff[1:] = sorted_x[1:] != sorted_x[:-1]
    run_starts = np.flatnonzero(diff)

    if run_starts.size == n:
        ranks[order] = np.arange(1.0, n + 1.0, dtype=np.float64)
        return ranks

    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n
    avg_ranks = 0.5 * (run_starts + 1.0 + run_ends)
    ranks[order] = np.repeat(avg_ranks, run_ends - run_starts)
    return ranks


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """计算两 1D 有限向量的 Pearson 相关系数，采用 L2 范数乘积避免平方溢出"""
    if x.size < 2:
        return float("nan")
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if not np.isfinite(denom) or denom <= 0.0:
        return float("nan")
    return float(np.clip(np.dot(dx, dy) / denom, -1.0, 1.0))


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """计算两 1D 有限向量的 Spearman 秩相关系数"""
    if x.size < 2:
        return float("nan")
    return _pearson_corr(_average_rank(x), _average_rank(y))


def _entry_tradable_mask(mask_2d: np.ndarray, entry: Literal["open", "close"]) -> np.ndarray:
    """将可交易掩码对齐至信号 bar t：entry='open' 时对齐 t+1，末步不可入场"""
    if entry == "close":
        return mask_2d
    out = np.zeros_like(mask_2d, dtype=np.bool_)
    if mask_2d.shape[0] > 1:
        out[:-1] = mask_2d[1:]
    return out


def _compute_forward_returns(
    panel: Panel,
    horizon: int,
    entry: Literal["open", "close"],
) -> np.ndarray:
    """
    基于后复权价计算远期收益矩阵 (T, N)：
    - entry='open' : t 步信号以 adj_open[t+1] 入场，adj_open[t+1+h] 离场（与 OPEN 撮合严格同源）。
    - entry='close': t 步信号以 adj_close[t] 入场，adj_close[t+h] 离场（与 CLOSE 撮合严格同源）。
    """
    fwd = np.full(panel.shape, np.nan, dtype=np.float64)
    if entry == "open":
        valid_len = panel.n_steps - 1 - horizon
        if valid_len > 0:
            p_in = panel.adj_open[1 : 1 + valid_len]
            p_out = panel.adj_open[1 + horizon : 1 + horizon + valid_len]
            ok = np.isfinite(p_in) & (p_in > 0.0) & np.isfinite(p_out) & (p_out > 0.0)
            fwd[:valid_len] = np.where(ok, (p_out - p_in) / np.where(ok, p_in, 1.0), np.nan)
    else:
        valid_len = panel.n_steps - horizon
        if valid_len > 0:
            p_in = panel.adj_close[:valid_len]
            p_out = panel.adj_close[horizon : horizon + valid_len]
            ok = np.isfinite(p_in) & (p_in > 0.0) & np.isfinite(p_out) & (p_out > 0.0)
            fwd[:valid_len] = np.where(ok, (p_out - p_in) / np.where(ok, p_in, 1.0), np.nan)
    return fwd


@njit(nogil=True, cache=True)
def _eval_discrete_horizon_jit(
    trig_t: np.ndarray,
    trig_s: np.ndarray,
    trig_dir: np.ndarray,
    fwd: np.ndarray,
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    adj_close: np.ndarray,
    horizon: int,
    is_open_entry: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Numba 单趟计算离散信号在指定持有期内的方向性收益、MAE 与 MFE（零临时数组分配）。
    极值基准同时纳入入场价 p_in、离场价 p_out 与持仓窗口 [t+1, t+h]，
    数学上严格保证 MAE <= min(0, dir_ret) <= max(0, dir_ret) <= MFE。
    """
    n_total = trig_t.size
    rets = np.empty(n_total, dtype=np.float64)
    maes = np.empty(n_total, dtype=np.float64)
    mfes = np.empty(n_total, dtype=np.float64)
    count = 0
    n_long = 0
    n_short = 0

    for k in range(n_total):
        t = trig_t[k]
        s = trig_s[k]
        raw_ret = fwd[t, s]
        if not np.isfinite(raw_ret):
            continue

        d = trig_dir[k]
        dir_ret = d * raw_ret
        if is_open_entry:
            p_in = adj_open[t + 1, s]
            p_out = adj_open[t + 1 + horizon, s]
        else:
            p_in = adj_close[t, s]
            p_out = adj_close[t + horizon, s]

        max_p = p_in if p_in >= p_out else p_out
        min_p = p_in if p_in <= p_out else p_out

        for w in range(t + 1, t + 1 + horizon):
            vh = adj_high[w, s]
            if np.isfinite(vh) and vh > max_p:
                max_p = vh
            vl = adj_low[w, s]
            if np.isfinite(vl) and vl > 0.0 and vl < min_p:
                min_p = vl

        if d > 0.0:
            mfe = (max_p - p_in) / p_in
            mae = (min_p - p_in) / p_in
            n_long += 1
        else:
            mfe = (p_in - min_p) / p_in
            mae = (p_in - max_p) / p_in
            n_short += 1

        rets[count] = dir_ret
        maes[count] = mae
        mfes[count] = mfe
        count += 1

    return rets[:count], maes[:count], mfes[:count], n_long, n_short


class SignalContext(_BaseStepContext):
    """
    循环状态机信号生成上下文（物理 [:step+1] 隔离，杜绝未来函数）

    供 `generate_signal(step_fn, panel)` 在每个时间步传入 `step_fn(ctx)`。
    行情/量额/extra/events/fields 只读视图继承自 `_BaseStepContext`。
    """

    def __init__(self, panel: Panel) -> None:
        super().__init__(panel)
        self._out_row: Optional[np.ndarray] = None
        self._emitted: bool = False

    def _advance(self, step: int, out_row: np.ndarray) -> None:
        self._step = step
        self._out_row = out_row
        self._emitted = False

    def emit(self, symbol: Union[str, int, np.integer], value: float) -> None:
        """为当前步指定标的写入信号值"""
        if self._out_row is None:
            raise RuntimeError("SignalContext 未绑定到有效时间步。")
        idx = self._panel.get_symbol_idx(symbol)
        self._out_row[idx] = float(value)
        self._emitted = True

    def emit_all(self, values: np.ndarray) -> None:
        """为当前步全部标的批量写入 (N,) 信号向量"""
        if self._out_row is None:
            raise RuntimeError("SignalContext 未绑定到有效时间步。")
        vec = np.asarray(values)
        if vec.ndim != 1 or vec.shape[0] != self._panel.n_symbols:
            raise ValueError(
                f"emit_all 向量形状必须为 {(self._panel.n_symbols,)}，实际为 {vec.shape}。"
            )
        if not is_real_numeric_or_bool(vec.dtype):
            raise TypeError(f"emit_all 向量必须为实数或布尔类型，实际 dtype={vec.dtype}。")
        self._out_row[:] = vec.astype(np.float64, copy=False)
        self._emitted = True


def generate_signal(
    step_fn: Callable[[SignalContext], Optional[np.ndarray]],
    panel: Panel,
    *,
    default_value: float = float("nan"),
) -> np.ndarray:
    """
    循环状态机信号生成器（面向带冷却期、跟踪止损、持仓状态依赖的路径相关信号）。

    `step_fn(ctx)` 可通过两种方式输出当前步信号（单步内二选一）：
    1. 返回长度为 N 的 1D 实数/布尔数组；
    2. 调用 `ctx.emit(symbol, value)` / `ctx.emit_all(vec)` 并返回 `None`。

    Args:
        step_fn: 逐 bar 回调函数。
        panel: 完整数据面板。
        default_value: 未写入位置的默认填充值（连续信号建议 NaN，离散信号可传 0.0）。

    Returns:
        (T, N) C-Contiguous float64 信号矩阵，可直接送入 `analyze_signal`。
    """
    out = np.full(panel.shape, float(default_value), dtype=np.float64)
    ctx = SignalContext(panel)

    try:
        for t in range(panel.n_steps):
            ctx._advance(t, out[t])
            ret = step_fn(ctx)
            if ret is not None:
                if ctx._emitted:
                    raise ValueError(
                        f"step={t} 同时调用了 ctx.emit/emit_all 并返回了非空数组，请仅使用其中一种方式。"
                    )
                vec = np.asarray(ret)
                if vec.ndim != 1 or vec.shape[0] != panel.n_symbols:
                    raise ValueError(
                        f"step={t} 返回数组形状必须为 {(panel.n_symbols,)}，实际为 {vec.shape}。"
                    )
                if not is_real_numeric_or_bool(vec.dtype):
                    raise TypeError(
                        f"step={t} 返回数组必须为实数或布尔类型，实际 dtype={vec.dtype}。"
                    )
                out[t] = vec.astype(np.float64, copy=False)
    finally:
        # 退出循环后立即解绑输出行引用，防止外部闭包持有 ctx 后篡改 out[-1]
        ctx._out_row = None

    return out


@dataclass
class SignalResult:
    """信号统计评估结果容器（同时支持 Agent 结构化消费与后续报表渲染）"""

    mode: Literal["continuous", "discrete"]
    entry: Literal["open", "close"]
    respect_tradable: bool
    horizons: Tuple[int, ...]
    n_steps: int
    n_symbols: int
    coverage: float
    coverage_series: np.ndarray
    warnings: List[str] = field(default_factory=list)

    # 连续因子专属指标
    quantiles: Optional[int] = None
    ic_summary: Optional[Dict[int, Dict[str, float]]] = None
    ic_series: Optional[Dict[int, np.ndarray]] = None
    rank_ic_series: Optional[Dict[int, np.ndarray]] = None
    quantile_returns: Optional[Dict[int, np.ndarray]] = None
    quantile_monotonicity: Optional[Dict[int, float]] = None
    long_short_summary: Optional[Dict[int, Dict[str, float]]] = None
    quantile_cum_returns: Optional[np.ndarray] = None
    long_short_cum_returns: Optional[np.ndarray] = None
    rank_autocorr: Optional[float] = None
    top_quantile_turnover: Optional[float] = None

    # 离散触发专属指标
    total_triggers: Optional[int] = None
    total_long: Optional[int] = None
    total_short: Optional[int] = None
    active_days: Optional[int] = None
    trigger_counts_series: Optional[np.ndarray] = None
    horizon_stats: Optional[Dict[int, Dict[str, float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        """导出 JSON 可序列化的紧凑摘要字典（供 Agent 程序化解析）"""
        base: Dict[str, Any] = {
            "mode": self.mode,
            "entry": self.entry,
            "respect_tradable": self.respect_tradable,
            "horizons": list(self.horizons),
            "n_steps": self.n_steps,
            "n_symbols": self.n_symbols,
            "coverage": nan_safe_float(self.coverage),
            "warnings": list(self.warnings),
        }
        if self.mode == "continuous":
            base.update(
                {
                    "quantiles": self.quantiles,
                    "rank_autocorr": nan_safe_float(self.rank_autocorr),
                    "top_quantile_turnover": nan_safe_float(self.top_quantile_turnover),
                    "ic_summary": {
                        str(h): {k: nan_safe_float(v) for k, v in stats.items()}
                        for h, stats in (self.ic_summary or {}).items()
                    },
                    "quantile_returns": {
                        str(h): [nan_safe_float(v) for v in arr]
                        for h, arr in (self.quantile_returns or {}).items()
                    },
                    "quantile_monotonicity": {
                        str(h): nan_safe_float(v)
                        for h, v in (self.quantile_monotonicity or {}).items()
                    },
                    "long_short_summary": {
                        str(h): {k: nan_safe_float(v) for k, v in stats.items()}
                        for h, stats in (self.long_short_summary or {}).items()
                    },
                }
            )
        else:
            base.update(
                {
                    "total_triggers": self.total_triggers,
                    "total_long": self.total_long,
                    "total_short": self.total_short,
                    "active_days": self.active_days,
                    "horizon_stats": {
                        str(h): {k: nan_safe_float(v) for k, v in stats.items()}
                        for h, stats in (self.horizon_stats or {}).items()
                    },
                }
            )
        return base

    def to_markdown(self, *, title: Optional[str] = None) -> str:
        """导出紧凑 Markdown 评估摘要（供 Agent / 终端直接阅读）"""
        def _fmt(val: Optional[float], pct: bool = False, digits: int = 4) -> str:
            if val is None or np.isnan(val):
                return "N/A"
            if np.isinf(val):
                return "inf" if val > 0 else "-inf"
            return f"{val * 100:.2f}%" if pct else f"{val:.{digits}f}"

        heading = title if title else f"Signal Analysis ({self.mode})"
        lines = [
            f"## {heading}",
            f"- **Shape**: T={self.n_steps}, N={self.n_symbols} | "
            f"**Entry**: `{self.entry}` | **Tradable Filter**: `{self.respect_tradable}` | "
            f"**Coverage**: {_fmt(self.coverage, pct=True)}",
        ]

        if self.mode == "continuous":
            lines.append(
                f"- **Rank Autocorr**: {_fmt(self.rank_autocorr)} | "
                f"**Top-Q Daily Turnover**: {_fmt(self.top_quantile_turnover, pct=True)}"
            )
            lines.append("")
            lines.append("| Horizon | Obs | IC Mean | ICIR | RankIC Mean | RankICIR | RankIC Win% | Mono | LS Mean | LS Sharpe |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for h in self.horizons:
                ic = (self.ic_summary or {})[h]
                ls = (self.long_short_summary or {})[h]
                mono = (self.quantile_monotonicity or {})[h]
                lines.append(
                    f"| {h} | {int(ic['n_obs'])} | {_fmt(ic['ic_mean'])} | {_fmt(ic['icir'], digits=2)} | "
                    f"{_fmt(ic['rank_ic_mean'])} | {_fmt(ic['rank_icir'], digits=2)} | "
                    f"{_fmt(ic['rank_ic_win_rate'], pct=True)} | {_fmt(mono, digits=2)} | "
                    f"{_fmt(ls['mean'], pct=True)} | {_fmt(ls['sharpe'], digits=2)} |"
                )
        else:
            lines.append(
                f"- **Triggers**: total={self.total_triggers} "
                f"(long={self.total_long}, short={self.total_short}) | "
                f"**Active Days**: {self.active_days}"
            )
            lines.append("")
            lines.append("| Horizon | Triggers | Mean Ret | Median Ret | Win% | Profit Factor | Avg MAE | Avg MFE |")
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for h in self.horizons:
                st = (self.horizon_stats or {})[h]
                lines.append(
                    f"| {h} | {int(st['n_triggers'])} | {_fmt(st['mean_return'], pct=True)} | "
                    f"{_fmt(st['median_return'], pct=True)} | {_fmt(st['win_rate'], pct=True)} | "
                    f"{_fmt(st['profit_factor'], digits=2)} | {_fmt(st['avg_mae'], pct=True)} | "
                    f"{_fmt(st['avg_mfe'], pct=True)} |"
                )

        if self.warnings:
            lines.append("")
            lines.append("### Diagnostics")
            for w in self.warnings:
                lines.append(f"- {w}")

        return "\n".join(lines)


def _summarize_ic_series(series: np.ndarray) -> Tuple[int, float, float, float, float, float]:
    """汇总 1D IC 序列：(n_obs, mean, std, icir, win_rate, t_stat)"""
    valid = series[np.isfinite(series)]
    n_obs = int(valid.size)
    if n_obs == 0:
        return 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(np.mean(valid))
    win_rate = float(np.mean(valid > 0.0))
    if n_obs < 2:
        return n_obs, mean, float("nan"), float("nan"), win_rate, float("nan")
    std = float(np.std(valid, ddof=1))
    if std <= 0.0 or not np.isfinite(std):
        return n_obs, mean, std, float("nan"), win_rate, float("nan")
    icir = mean / std
    t_stat = mean / (std / float(np.sqrt(n_obs)))
    return n_obs, mean, std, icir, win_rate, t_stat


def _analyze_continuous(
    sig: np.ndarray,
    panel: Panel,
    horizons: Tuple[int, ...],
    quantiles: int,
    entry: Literal["open", "close"],
    respect_tradable: bool,
    annualization_factor: float,
) -> SignalResult:
    n_steps, n_symbols = panel.shape
    warnings: List[str] = []

    # 连续因子在可交易过滤开启时，过滤掉入场时刻不可买入的标的（停牌/一字涨停）
    if respect_tradable:
        buy_ok = _entry_tradable_mask(panel.can_buy, entry)
        sig_eff = np.where(buy_ok, sig, np.nan)
    else:
        sig_eff = sig

    valid_sig_mask = np.isfinite(sig_eff)
    coverage_series = np.mean(valid_sig_mask, axis=1, dtype=np.float64)
    # entry='open' 时最后一步无 t+1 入场价，统计覆盖率时只看可入场窗口避免尾部人为拉低
    cov_slice = coverage_series[:-1] if (entry == "open" and n_steps > 1) else coverage_series
    coverage = float(np.mean(cov_slice)) if cov_slice.size > 0 else 0.0

    # 因子稳定性（相邻步 Rank 自相关）与 Top 分组日均换手率
    autocorr_vals: List[float] = []
    turnover_vals: List[float] = []
    prev_top_mask: Optional[np.ndarray] = None

    for t in range(n_steps):
        if t > 0:
            both = valid_sig_mask[t - 1] & valid_sig_mask[t]
            if int(np.sum(both)) >= 2:
                ac = _spearman_corr(sig_eff[t - 1, both], sig_eff[t, both])
                if np.isfinite(ac):
                    autocorr_vals.append(ac)

        valid_idx = np.flatnonzero(valid_sig_mask[t])
        if valid_idx.size >= quantiles:
            x = sig_eff[t, valid_idx]
            if np.ptp(x) > 0.0:
                ranks = _average_rank(x)
                buckets = np.floor(((ranks - 1.0) * quantiles) / valid_idx.size).astype(np.int64)
                buckets = np.clip(buckets, 0, quantiles - 1)
                curr_top_mask = np.zeros(n_symbols, dtype=np.bool_)
                curr_top_mask[valid_idx[buckets == quantiles - 1]] = True
                curr_cnt = int(np.sum(curr_top_mask))
                if curr_cnt == 0:
                    # 大量最大值并列导致顶层桶为空时跳过换手统计，避免计入虚假 100% 换手
                    prev_top_mask = None
                else:
                    if prev_top_mask is not None:
                        prev_cnt = int(np.sum(prev_top_mask))
                        if prev_cnt > 0:
                            overlap = int(np.sum(prev_top_mask & curr_top_mask))
                            turnover_vals.append(1.0 - overlap / prev_cnt)
                    prev_top_mask = curr_top_mask
            else:
                prev_top_mask = None
        else:
            prev_top_mask = None

    rank_autocorr = float(np.mean(autocorr_vals)) if autocorr_vals else float("nan")
    top_turnover = float(np.mean(turnover_vals)) if turnover_vals else float("nan")

    ic_summary: Dict[int, Dict[str, float]] = {}
    ic_series_map: Dict[int, np.ndarray] = {}
    rank_ic_series_map: Dict[int, np.ndarray] = {}
    quantile_returns_map: Dict[int, np.ndarray] = {}
    quantile_mono_map: Dict[int, float] = {}
    long_short_summary: Dict[int, Dict[str, float]] = {}
    primary_q_cum: Optional[np.ndarray] = None
    primary_ls_cum: Optional[np.ndarray] = None
    primary_empty_bucket_steps = 0
    primary_quantile_steps = 0

    q_index = np.arange(quantiles, dtype=np.float64)

    for idx_h, h in enumerate(horizons):
        fwd = _compute_forward_returns(panel, h, entry)
        ic_arr = np.full(n_steps, np.nan, dtype=np.float64)
        ric_arr = np.full(n_steps, np.nan, dtype=np.float64)
        q_ret_mat = np.full((n_steps, quantiles), np.nan, dtype=np.float64)

        for t in range(n_steps):
            valid = valid_sig_mask[t] & np.isfinite(fwd[t])
            cnt = int(np.sum(valid))
            if cnt < 2:
                continue
            x = sig_eff[t, valid]
            y = fwd[t, valid]
            if np.ptp(x) <= 0.0:
                continue
            ic_arr[t] = _pearson_corr(x, y)
            # 复用同一步的 rx 同时计算 RankIC 与分桶，节省一次排序
            rx = _average_rank(x)
            ric_arr[t] = _pearson_corr(rx, _average_rank(y))

            if cnt >= quantiles:
                if idx_h == 0:
                    primary_quantile_steps += 1
                buckets = np.floor(((rx - 1.0) * quantiles) / cnt).astype(np.int64)
                buckets = np.clip(buckets, 0, quantiles - 1)
                counts = np.bincount(buckets, minlength=quantiles)
                sums = np.bincount(buckets, weights=y, minlength=quantiles)
                non_empty = counts > 0
                q_ret_mat[t, non_empty] = sums[non_empty] / counts[non_empty]
                if idx_h == 0 and not np.all(non_empty):
                    primary_empty_bucket_steps += 1

        n_obs, ic_mean, ic_std, icir, ic_win, ic_t = _summarize_ic_series(ic_arr)
        _, ric_mean, ric_std, ricir, ric_win, ric_t = _summarize_ic_series(ric_arr)

        ic_summary[h] = {
            "n_obs": float(n_obs),
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "icir": icir,
            "ic_win_rate": ic_win,
            "ic_t_stat": ic_t,
            "rank_ic_mean": ric_mean,
            "rank_ic_std": ric_std,
            "rank_icir": ricir,
            "rank_ic_win_rate": ric_win,
            "rank_ic_t_stat": ric_t,
        }
        ic_series_map[h] = ic_arr
        rank_ic_series_map[h] = ric_arr

        q_means = np.full(quantiles, np.nan, dtype=np.float64)
        for q in range(quantiles):
            col = q_ret_mat[:, q]
            fin = col[np.isfinite(col)]
            if fin.size > 0:
                q_means[q] = float(np.mean(fin))
        quantile_returns_map[h] = q_means

        if np.all(np.isfinite(q_means)):
            quantile_mono_map[h] = _spearman_corr(q_index, q_means)
        else:
            quantile_mono_map[h] = float("nan")

        ls_ret = q_ret_mat[:, quantiles - 1] - q_ret_mat[:, 0]
        ls_valid = ls_ret[np.isfinite(ls_ret)]
        if ls_valid.size >= 2:
            ls_mean = float(np.mean(ls_valid))
            ls_std = float(np.std(ls_valid, ddof=1))
            ls_sharpe = (
                ls_mean / ls_std * float(np.sqrt(annualization_factor / h))
                if (ls_std > 0.0 and np.isfinite(ls_std))
                else float("nan")
            )
        elif ls_valid.size == 1:
            ls_mean = float(ls_valid[0])
            ls_std = float("nan")
            ls_sharpe = float("nan")
        else:
            ls_mean = float("nan")
            ls_std = float("nan")
            ls_sharpe = float("nan")

        long_short_summary[h] = {
            "mean": ls_mean,
            "std": ls_std,
            "sharpe": ls_sharpe,
        }

        if idx_h == 0:
            # 对主周期构造等权重叠分批组合的日等效累计净值曲线（h=1 时为精确逐日复利）
            # 对单期乘数做 >= 0 截断，防止极端空头爆仓跌穿 0 后符号反转
            q_daily = np.where(np.isfinite(q_ret_mat), q_ret_mat / float(h), 0.0)
            primary_q_cum = np.cumprod(np.maximum(1.0 + q_daily, 0.0), axis=0)
            ls_daily = np.where(np.isfinite(ls_ret), ls_ret / float(h), 0.0)
            primary_ls_cum = np.cumprod(np.maximum(1.0 + ls_daily, 0.0))

    # 自动诊断告警
    if coverage < 0.1:
        warnings.append(f"有效信号覆盖率偏低 ({coverage * 100:.1f}%)，横截面统计代表性不足。")
    primary_obs = int(ic_summary[horizons[0]]["n_obs"])
    if primary_obs < 20:
        warnings.append(f"主周期 h={horizons[0]} 有效截面样本仅 {primary_obs} 期 (<20)，统计显著性不足。")
    if primary_quantile_steps > 0 and (primary_empty_bucket_steps / primary_quantile_steps) > 0.2:
        warnings.append(
            f"主周期 h={horizons[0]} 有 {primary_empty_bucket_steps}/{primary_quantile_steps} 期存在空分组桶（因子并列值过多），分组与多空收益可能失真。"
        )
    if np.isfinite(top_turnover) and top_turnover > 0.7:
        warnings.append(f"Top 分组日均换手率偏高 ({top_turnover * 100:.1f}%)，实盘交易成本可能显著侵蚀收益。")

    return SignalResult(
        mode="continuous",
        entry=entry,
        respect_tradable=respect_tradable,
        horizons=horizons,
        n_steps=n_steps,
        n_symbols=n_symbols,
        coverage=coverage,
        coverage_series=coverage_series,
        warnings=warnings,
        quantiles=quantiles,
        ic_summary=ic_summary,
        ic_series=ic_series_map,
        rank_ic_series=rank_ic_series_map,
        quantile_returns=quantile_returns_map,
        quantile_monotonicity=quantile_mono_map,
        long_short_summary=long_short_summary,
        quantile_cum_returns=primary_q_cum,
        long_short_cum_returns=primary_ls_cum,
        rank_autocorr=rank_autocorr,
        top_quantile_turnover=top_turnover,
    )


def _analyze_discrete(
    sig: np.ndarray,
    panel: Panel,
    horizons: Tuple[int, ...],
    entry: Literal["open", "close"],
    respect_tradable: bool,
) -> SignalResult:
    n_steps, n_symbols = panel.shape
    warnings: List[str] = []

    finite_vals = sig[np.isfinite(sig)]
    if finite_vals.size > 0 and not np.all(
        (finite_vals == -1.0) | (finite_vals == 0.0) | (finite_vals == 1.0)
    ):
        raise ValueError(
            "discrete 模式下 signal 的有限值必须仅包含 -1、0、1（或布尔值）。"
        )

    long_mask = np.isfinite(sig) & (sig > 0.0)
    short_mask = np.isfinite(sig) & (sig < 0.0)

    if respect_tradable:
        buy_ok = _entry_tradable_mask(panel.can_buy, entry)
        sell_ok = _entry_tradable_mask(panel.can_sell, entry)
        long_mask = long_mask & buy_ok
        short_mask = short_mask & sell_ok
    elif entry == "open":
        # 即使关闭可交易过滤，末步 T-1 在 entry='open' 下仍不存在 t+1 入场价
        long_mask = long_mask.copy()
        short_mask = short_mask.copy()
        long_mask[-1, :] = False
        short_mask[-1, :] = False

    trigger_mask = long_mask | short_mask
    trigger_counts_series = np.sum(trigger_mask, axis=1, dtype=np.int64)
    total_long = int(np.sum(long_mask))
    total_short = int(np.sum(short_mask))
    total_triggers = total_long + total_short
    active_days = int(np.sum(trigger_counts_series > 0))

    coverage_series = trigger_counts_series.astype(np.float64) / float(n_symbols)
    cov_slice = coverage_series[:-1] if (entry == "open" and n_steps > 1) else coverage_series
    coverage = float(np.mean(cov_slice)) if cov_slice.size > 0 else 0.0

    # 预先定位所有触发点，由 Numba 内核单趟计算各 horizon 的收益与 MAE/MFE
    trig_t, trig_s = np.nonzero(trigger_mask)
    trig_t_i64 = np.ascontiguousarray(trig_t, dtype=np.int64)
    trig_s_i64 = np.ascontiguousarray(trig_s, dtype=np.int64)
    trig_dir = np.ascontiguousarray(
        np.where(long_mask[trig_t, trig_s], 1.0, -1.0), dtype=np.float64
    )
    is_open_entry = entry == "open"

    horizon_stats: Dict[int, Dict[str, float]] = {}
    for h in horizons:
        fwd = _compute_forward_returns(panel, h, entry)
        arr, maes, mfes, n_long_h, n_short_h = _eval_discrete_horizon_jit(
            trig_t_i64,
            trig_s_i64,
            trig_dir,
            fwd,
            panel.adj_open,
            panel.adj_high,
            panel.adj_low,
            panel.adj_close,
            h,
            is_open_entry,
        )

        if arr.size > 0:
            wins = arr[arr > 0.0]
            losses = arr[arr < 0.0]
            gross_win = float(np.sum(wins))
            gross_loss = float(np.abs(np.sum(losses)))
            if gross_loss > 0.0:
                pf = gross_win / gross_loss
            elif gross_win > 0.0:
                pf = float("inf")
            else:
                pf = float("nan")

            horizon_stats[h] = {
                "n_triggers": float(arr.size),
                "n_long": float(n_long_h),
                "n_short": float(n_short_h),
                "mean_return": float(np.mean(arr)),
                "median_return": float(np.median(arr)),
                "std_return": float(np.std(arr, ddof=1)) if arr.size >= 2 else float("nan"),
                "win_rate": float(np.mean(arr > 0.0)),
                "profit_factor": pf,
                "avg_mae": float(np.mean(maes)),
                "avg_mfe": float(np.mean(mfes)),
            }
        else:
            horizon_stats[h] = {
                "n_triggers": 0.0,
                "n_long": 0.0,
                "n_short": 0.0,
                "mean_return": float("nan"),
                "median_return": float("nan"),
                "std_return": float("nan"),
                "win_rate": float("nan"),
                "profit_factor": float("nan"),
                "avg_mae": float("nan"),
                "avg_mfe": float("nan"),
            }

    if total_triggers == 0:
        warnings.append("过滤后无有效离散触发信号。")
    elif total_triggers < 30:
        warnings.append(f"离散触发总次数仅 {total_triggers} 次 (<30)，统计结论可能不稳定。")

    return SignalResult(
        mode="discrete",
        entry=entry,
        respect_tradable=respect_tradable,
        horizons=horizons,
        n_steps=n_steps,
        n_symbols=n_symbols,
        coverage=coverage,
        coverage_series=coverage_series,
        warnings=warnings,
        total_triggers=total_triggers,
        total_long=total_long,
        total_short=total_short,
        active_days=active_days,
        trigger_counts_series=trigger_counts_series,
        horizon_stats=horizon_stats,
    )


def analyze_signal(
    signal: np.ndarray,
    panel: Panel,
    *,
    mode: Literal["auto", "continuous", "discrete"] = "auto",
    horizons: Sequence[int] = (1, 5, 10, 20),
    quantiles: int = 5,
    entry: Literal["open", "close"] = "open",
    respect_tradable: bool = True,
    freq: str = "1d",
    annualization_factor: Optional[float] = None,
) -> SignalResult:
    """
    统一信号统计评估入口（无资金约束，专注信号纯度检验）。

    Args:
        signal: (T, N) 实数或布尔信号矩阵。
        panel: 对齐行情面板（默认基于后复权价计算远期收益）。
        mode:
            - "auto": 若所有有限值均属于 {-1, 0, 1} 则自动路由至 "discrete"，否则 "continuous"。
            - "continuous": 连续因子评估（IC/RankIC、分组收益、多空净值、换手率）。
            - "discrete": 离散触发评估（远期收益/胜率/盈亏比、MAE/MFE）。
        horizons: 远期收益持有周期序列（正整数，内部自动去重并按升序排列，最小周期作为主周期）。
        quantiles: 连续因子分组数量（默认 5 组，须 >= 2）。
        entry: 入场时机，默认 "open"（t 步信号在 t+1 开盘入场，严防未来函数）；可选 "close"。
        respect_tradable: 默认 True，自动剔除入场时刻不可买（做多/连续）或不可卖（做空）的虚假信号。
        freq: 数据频率标识（默认 "1d"，支持 "1d"/"1w"/"1M"/"1m"/"5m"/"15m"/"30m"/"60m"/"1h"）。
        annualization_factor: 可选显式年化换算基数（传入时覆盖 freq 映射）。

    Returns:
        SignalResult 结构化评估结果。
    """
    sig_raw = np.asarray(signal)
    if sig_raw.ndim != 2 or sig_raw.shape != panel.shape:
        raise ValueError(
            f"signal 形状必须与 panel.shape={panel.shape} 一致，实际为 {sig_raw.shape}。"
        )
    if not is_real_numeric_or_bool(sig_raw.dtype):
        raise TypeError(f"signal 必须为实数或布尔类型数组，实际 dtype={sig_raw.dtype}。")
    sig = np.ascontiguousarray(sig_raw, dtype=np.float64)

    if mode not in ("auto", "continuous", "discrete"):
        raise ValueError(f"mode 必须为 'auto' / 'continuous' / 'discrete'，实际为: {mode!r}")
    if entry not in ("open", "close"):
        raise ValueError(f"entry 必须为 'open' 或 'close'，实际为: {entry!r}")
    if isinstance(quantiles, bool) or not isinstance(quantiles, int) or quantiles < 2:
        raise ValueError(f"quantiles 必须为 >= 2 的整数，实际为: {quantiles}")
    ann_factor = resolve_annualization_factor(freq, annualization_factor)

    if not horizons:
        raise ValueError("horizons 不能为空。")
    parsed_horizons: List[int] = []
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or int(h) < 1:
            raise ValueError(f"horizons 中每一项都必须为正整数，非法项: {h!r}")
        parsed_horizons.append(int(h))
    unique_horizons = tuple(sorted(set(parsed_horizons)))

    resolved_mode: Literal["continuous", "discrete"]
    if mode == "auto":
        finite_vals = sig[np.isfinite(sig)]
        if finite_vals.size == 0:
            raise ValueError(
                "signal 不包含任何有限值，无法在 mode='auto' 下自动推断信号类型。"
            )
        if np.all((finite_vals == -1.0) | (finite_vals == 0.0) | (finite_vals == 1.0)):
            resolved_mode = "discrete"
        else:
            resolved_mode = "continuous"
    else:
        resolved_mode = mode

    if resolved_mode == "continuous":
        return _analyze_continuous(
            sig,
            panel,
            unique_horizons,
            quantiles,
            entry,
            respect_tradable,
            ann_factor,
        )
    return _analyze_discrete(sig, panel, unique_horizons, entry, respect_tradable)
