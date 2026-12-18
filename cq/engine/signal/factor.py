"""
连续横截面因子评估模块 (cq.engine.signal.factor)

提供：
- `FactorResult`: 强类型连续因子评估结果容器（零 Optional 联合体噪音）与惰性 `series_frame`
- `analyze_factor`: 无资金约束的横截面因子评估（IC/RankIC/ICIR、分层收益与单调性、
  Top 纯多头超额、多空净值与最大回撤、Rank 自相关与 Top 换手率）
"""

from dataclasses import dataclass, field, fields as dataclass_fields
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
import polars as pl

from cq.engine.panel import Panel
from cq.engine.panel_ops import sanitize_json_value
from cq.engine.signal.common import (
    _compute_forward_returns,
    _entry_tradable_mask,
    _validate_common_params,
    _validate_signal_matrix,
)
from cq.engine.time_utils import resolve_annualization_factor, ts_array_to_iso_series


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


def _curve_max_drawdown(curve: np.ndarray) -> float:
    """计算净值曲线最大回撤（<= 0.0，独立轻量实现避免反向依赖 metrics.py）"""
    if curve.size == 0:
        return 0.0
    fin = np.isfinite(curve)
    non_neg = np.where(fin, np.maximum(curve, 0.0), 0.0)
    cummax = np.maximum.accumulate(non_neg)
    pos = (cummax > 0.0) & fin
    if not np.any(pos):
        return 0.0
    dd = np.zeros(curve.size, dtype=np.float64)
    dd[pos] = np.clip((curve[pos] - cummax[pos]) / cummax[pos], -1.0, 0.0)
    return float(np.min(dd))


def _summarize_spread_series(
    series: np.ndarray, h: int, ann_factor: float
) -> Tuple[float, float, float, float]:
    """统计多空/超额收益序列的 (mean, std, annualized_sharpe, win_rate)"""
    valid = series[np.isfinite(series)]
    if valid.size >= 2:
        mean_v = float(np.mean(valid))
        std_v = float(np.std(valid, ddof=1))
        sharpe_v = (
            mean_v / std_v * float(np.sqrt(ann_factor / h))
            if (std_v > 0.0 and np.isfinite(std_v))
            else float("nan")
        )
        return mean_v, std_v, sharpe_v, float(np.mean(valid > 0.0))
    if valid.size == 1:
        return float(valid[0]), float("nan"), float("nan"), float(valid[0] > 0.0)
    return float("nan"), float("nan"), float("nan"), float("nan")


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


_FACTOR_TO_DICT_SKIP = frozenset(
    {
        "coverage_series",
        "ic_series",
        "rank_ic_series",
        "quantile_cum_returns",
        "long_short_cum_returns",
        "top_excess_cum_returns",
        "dates",
        "symbols",
    }
)


def _compute_factor_distribution(valid_vals: np.ndarray) -> Dict[str, float]:
    """计算有效因子值的全样本分布摘要（均值/标准差/偏度/峰度/零值占比与分位数）"""
    if valid_vals.size == 0:
        keys = ("mean", "std", "skew", "kurtosis", "zero_ratio", "p01", "p05", "p25", "p50", "p75", "p95", "p99")
        return {"n_valid": 0.0, **{k: float("nan") for k in keys}}
    f_mean = float(np.mean(valid_vals))
    f_std = float(np.std(valid_vals, ddof=1)) if valid_vals.size >= 2 else float("nan")
    if valid_vals.size >= 3 and np.isfinite(f_std) and f_std > 0.0:
        z = (valid_vals - f_mean) / f_std
        f_skew = float(np.mean(z**3))
        f_kurt = float(np.mean(z**4) - 3.0)
    else:
        f_skew = float("nan")
        f_kurt = float("nan")
    pcts = np.percentile(valid_vals, [1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0])
    return {
        "n_valid": float(valid_vals.size),
        "mean": f_mean,
        "std": f_std,
        "skew": f_skew,
        "kurtosis": f_kurt,
        "zero_ratio": float(np.mean(valid_vals == 0.0)),
        "p01": float(pcts[0]),
        "p05": float(pcts[1]),
        "p25": float(pcts[2]),
        "p50": float(pcts[3]),
        "p75": float(pcts[4]),
        "p95": float(pcts[5]),
        "p99": float(pcts[6]),
    }


def _compute_stability_and_turnover(
    sig_eff: np.ndarray,
    valid_sig_mask: np.ndarray,
    quantiles: int,
) -> Tuple[Dict[int, float], np.ndarray]:
    """统计多阶因子秩自相关 (Lag 1/5/10) 与全分组日均单边换手率"""
    n_steps, n_symbols = sig_eff.shape
    autocorr_lags_list = (1, 5, 10)
    autocorr_by_lag: Dict[int, List[float]] = {lag: [] for lag in autocorr_lags_list}
    q_turnover_vals: List[List[float]] = [[] for _ in range(quantiles)]
    prev_q_masks: List[Optional[np.ndarray]] = [None] * quantiles

    for t in range(n_steps):
        for lag in autocorr_lags_list:
            if t >= lag:
                both = valid_sig_mask[t - lag] & valid_sig_mask[t]
                if int(np.sum(both)) >= 2:
                    ac = _spearman_corr(sig_eff[t - lag, both], sig_eff[t, both])
                    if np.isfinite(ac):
                        autocorr_by_lag[lag].append(ac)

        valid_idx = np.flatnonzero(valid_sig_mask[t])
        if valid_idx.size >= quantiles:
            x = sig_eff[t, valid_idx]
            if np.ptp(x) > 0.0:
                ranks = _average_rank(x)
                buckets = np.clip(
                    np.floor(((ranks - 1.0) * quantiles) / valid_idx.size).astype(np.int64),
                    0,
                    quantiles - 1,
                )
                for q in range(quantiles):
                    curr_q_mask = np.zeros(n_symbols, dtype=np.bool_)
                    curr_q_mask[valid_idx[buckets == q]] = True
                    if not np.any(curr_q_mask):
                        # 大量并列值导致该桶为空时跳过换手统计，避免计入虚假 100% 换手
                        prev_q_masks[q] = None
                    else:
                        prev_m = prev_q_masks[q]
                        if prev_m is not None:
                            prev_cnt = int(np.sum(prev_m))
                            if prev_cnt > 0:
                                overlap = int(np.sum(prev_m & curr_q_mask))
                                q_turnover_vals[q].append(1.0 - overlap / prev_cnt)
                        prev_q_masks[q] = curr_q_mask
            else:
                prev_q_masks = [None] * quantiles
        else:
            prev_q_masks = [None] * quantiles

    rank_autocorr_lags = {
        lag: (float(np.mean(vals)) if vals else float("nan"))
        for lag, vals in autocorr_by_lag.items()
    }
    quantile_turnover = np.array(
        [float(np.mean(vals)) if vals else float("nan") for vals in q_turnover_vals],
        dtype=np.float64,
    )
    return rank_autocorr_lags, quantile_turnover


def _build_factor_warnings(
    coverage: float,
    primary_h: int,
    primary_obs: int,
    primary_empty_bucket_steps: int,
    primary_quantile_steps: int,
    top_turnover: float,
) -> List[str]:
    """根据覆盖率、样本量、空分桶比例与换手率生成因子诊断告警"""
    warnings: List[str] = []
    if coverage < 0.1:
        warnings.append(f"有效信号覆盖率偏低 ({coverage * 100:.1f}%)，横截面统计代表性不足。")
    if primary_obs < 20:
        warnings.append(
            f"主周期 h={primary_h} 有效截面样本仅 {primary_obs} 期 (<20)，统计显著性不足。"
        )
    if primary_quantile_steps > 0 and (primary_empty_bucket_steps / primary_quantile_steps) > 0.2:
        warnings.append(
            f"主周期 h={primary_h} 有 {primary_empty_bucket_steps}/{primary_quantile_steps} 期存在空分组桶（因子并列值过多），分组与多空收益可能失真。"
        )
    if np.isfinite(top_turnover) and top_turnover > 0.7:
        warnings.append(
            f"Top 分组日均换手率偏高 ({top_turnover * 100:.1f}%)，实盘交易成本可能显著侵蚀收益。"
        )
    return warnings


@dataclass
class FactorResult:
    """连续横截面因子评估结果容器（强类型、零离散冗余字段）"""

    entry: Literal["open", "close"]
    respect_tradable: bool
    horizons: Tuple[int, ...]
    quantiles: int
    n_steps: int
    n_symbols: int
    coverage: float
    coverage_series: np.ndarray
    ic_summary: Dict[int, Dict[str, float]]
    ic_series: Dict[int, np.ndarray]
    rank_ic_series: Dict[int, np.ndarray]
    quantile_returns: Dict[int, np.ndarray]
    quantile_monotonicity: Dict[int, float]
    long_short_summary: Dict[int, Dict[str, float]]
    top_excess_summary: Dict[int, Dict[str, float]]
    quantile_cum_returns: np.ndarray
    long_short_cum_returns: np.ndarray
    top_excess_cum_returns: np.ndarray
    rank_autocorr: float
    top_quantile_turnover: float
    warnings: List[str] = field(default_factory=list)
    tz: str = "UTC"
    dates: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    symbols: Tuple[str, ...] = field(default_factory=tuple, repr=False)
    distribution: Dict[str, float] = field(default_factory=dict)
    rank_autocorr_lags: Dict[int, float] = field(default_factory=dict)
    quantile_turnover: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    _series_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)

    @property
    def series_frame(self) -> pl.DataFrame:
        """按需构建并缓存逐 Bar 因子评估时序表（覆盖率、IC/RankIC、多空与 Top 超额净值）"""
        if self._series_df is None:
            n = int(self.n_steps)
            ts = self.dates[:n] if self.dates.size >= n else np.zeros(n, dtype=np.int64)
            cols: Dict[str, Any] = {
                "step": np.arange(n, dtype=np.int64),
                "timestamp": ts,
                "datetime": ts_array_to_iso_series(ts, tz=self.tz),
                "coverage": np.asarray(self.coverage_series, dtype=np.float64),
            }
            for h in self.horizons:
                if h in self.ic_series:
                    cols[f"ic_{h}"] = np.asarray(self.ic_series[h], dtype=np.float64)
                if h in self.rank_ic_series:
                    cols[f"rank_ic_{h}"] = np.asarray(self.rank_ic_series[h], dtype=np.float64)
            cols["ls_cum_return"] = np.asarray(self.long_short_cum_returns, dtype=np.float64)
            cols["top_excess_cum_return"] = np.asarray(
                self.top_excess_cum_returns, dtype=np.float64
            )
            if self.quantile_cum_returns.ndim == 2 and self.quantile_cum_returns.shape[0] == n:
                for q in range(self.quantile_cum_returns.shape[1]):
                    cols[f"q{q + 1}_cum_return"] = np.asarray(
                        self.quantile_cum_returns[:, q], dtype=np.float64
                    )
            self._series_df = pl.DataFrame(cols)
        return self._series_df

    def to_dict(self) -> Dict[str, Any]:
        """导出严格 JSON 安全的紧凑摘要字典（供 Agent 程序化解析）"""
        return {
            f.name: sanitize_json_value(getattr(self, f.name))
            for f in dataclass_fields(self)
            if not f.name.startswith("_") and f.name not in _FACTOR_TO_DICT_SKIP
        }


def analyze_factor(
    factor: np.ndarray,
    panel: Panel,
    *,
    horizons: Sequence[int] = (1, 5, 10, 20),
    quantiles: int = 5,
    entry: Literal["open", "close"] = "open",
    respect_tradable: bool = True,
    freq: str = "1d",
    annualization_factor: Optional[float] = None,
    tz: str = "UTC",
) -> FactorResult:
    """
    连续横截面因子统计评估入口（无资金约束，专注因子预测能力与衰减检验）。

    Args:
        factor: (T, N) 实数或布尔横截面因子打分矩阵。
        panel: 对齐行情面板（基于后复权价计算远期收益）。
        horizons: 远期收益持有周期序列（正整数，内部自动去重并按升序排列，最小周期为主周期）。
        quantiles: 横截面分组数量（默认 5 组，须 >= 2）。
        entry: 入场时机，默认 "open"（t 步因子在 t+1 开盘入场，严防未来函数）；可选 "close"。
        respect_tradable: 默认 True，自动剔除入场时刻不可买入的标的（停牌/一字涨停）。
        freq: 数据频率标识（默认 "1d"，用于多空/超额夏普年化换算）。
        annualization_factor: 可选显式年化换算基数（传入时覆盖 freq 映射）。
        tz: IANA 时区名称（默认 "UTC"），用于明细表 `datetime` 格式化。
    """
    sig = _validate_signal_matrix(factor, panel, "factor")
    unique_horizons = _validate_common_params(horizons, entry, tz)
    if isinstance(quantiles, bool) or not isinstance(quantiles, (int, np.integer)) or int(quantiles) < 2:
        raise ValueError(f"quantiles 必须为 >= 2 的整数，实际为: {quantiles}")
    quantiles = int(quantiles)
    ann_factor = resolve_annualization_factor(freq, annualization_factor)

    n_steps, n_symbols = panel.shape

    if respect_tradable:
        buy_ok = _entry_tradable_mask(panel.can_buy, entry)
        sig_eff = np.where(buy_ok, sig, np.nan)
    else:
        sig_eff = sig

    valid_sig_mask = np.isfinite(sig_eff)
    coverage_series = np.mean(valid_sig_mask, axis=1, dtype=np.float64)
    # entry='open' 时最后一步无 t+1 入场价，统计覆盖率时只看可入场窗口（T=1 时无有效入场窗口，覆盖率为 0.0）
    cov_slice = coverage_series[:-1] if entry == "open" else coverage_series
    coverage = float(np.mean(cov_slice)) if cov_slice.size > 0 else 0.0

    distribution = _compute_factor_distribution(sig_eff[valid_sig_mask])
    rank_autocorr_lags, quantile_turnover = _compute_stability_and_turnover(
        sig_eff, valid_sig_mask, quantiles
    )
    rank_autocorr = rank_autocorr_lags[1]
    top_turnover = float(quantile_turnover[-1]) if quantiles > 0 else float("nan")

    ic_summary: Dict[int, Dict[str, float]] = {}
    ic_series_map: Dict[int, np.ndarray] = {}
    rank_ic_series_map: Dict[int, np.ndarray] = {}
    quantile_returns_map: Dict[int, np.ndarray] = {}
    quantile_mono_map: Dict[int, float] = {}
    long_short_summary: Dict[int, Dict[str, float]] = {}
    top_excess_summary: Dict[int, Dict[str, float]] = {}
    primary_q_cum = np.ones((n_steps, quantiles), dtype=np.float64)
    primary_ls_cum = np.ones(n_steps, dtype=np.float64)
    primary_top_excess_cum = np.ones(n_steps, dtype=np.float64)
    primary_empty_bucket_steps = 0
    primary_quantile_steps = 0

    q_index = np.arange(quantiles, dtype=np.float64)

    for idx_h, h in enumerate(unique_horizons):
        fwd = _compute_forward_returns(panel, h, entry)
        ic_arr = np.full(n_steps, np.nan, dtype=np.float64)
        ric_arr = np.full(n_steps, np.nan, dtype=np.float64)
        q_ret_mat = np.full((n_steps, quantiles), np.nan, dtype=np.float64)
        ew_ret = np.full(n_steps, np.nan, dtype=np.float64)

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
                ew_ret[t] = float(np.mean(y))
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
        ls_mean, ls_std, ls_sharpe, _ = _summarize_spread_series(ls_ret, h, ann_factor)
        ls_daily = np.where(np.isfinite(ls_ret), ls_ret / float(h), 0.0)
        ls_cum = np.cumprod(np.maximum(1.0 + ls_daily, 0.0))
        ls_mdd = (
            _curve_max_drawdown(np.concatenate((np.array([1.0], dtype=np.float64), ls_cum)))
            if np.any(np.isfinite(ls_ret))
            else float("nan")
        )
        long_short_summary[h] = {
            "mean": ls_mean,
            "std": ls_std,
            "sharpe": ls_sharpe,
            "max_drawdown": ls_mdd,
        }

        top_excess = q_ret_mat[:, quantiles - 1] - ew_ret
        te_mean, te_std, te_sharpe, te_win = _summarize_spread_series(top_excess, h, ann_factor)
        top_excess_summary[h] = {
            "mean": te_mean,
            "std": te_std,
            "sharpe": te_sharpe,
            "win_rate": te_win,
        }

        if idx_h == 0:
            # 对主周期构造等权重叠分批组合的日等效累计净值曲线（h=1 时为精确逐日复利）
            q_daily = np.where(np.isfinite(q_ret_mat), q_ret_mat / float(h), 0.0)
            primary_q_cum = np.cumprod(np.maximum(1.0 + q_daily, 0.0), axis=0)
            primary_ls_cum = ls_cum
            te_daily = np.where(np.isfinite(top_excess), top_excess / float(h), 0.0)
            primary_top_excess_cum = np.cumprod(np.maximum(1.0 + te_daily, 0.0))

    warnings = _build_factor_warnings(
        coverage,
        unique_horizons[0],
        int(ic_summary[unique_horizons[0]]["n_obs"]),
        primary_empty_bucket_steps,
        primary_quantile_steps,
        top_turnover,
    )

    return FactorResult(
        entry=entry,
        respect_tradable=respect_tradable,
        horizons=unique_horizons,
        quantiles=quantiles,
        n_steps=n_steps,
        n_symbols=n_symbols,
        coverage=coverage,
        coverage_series=coverage_series,
        ic_summary=ic_summary,
        ic_series=ic_series_map,
        rank_ic_series=rank_ic_series_map,
        quantile_returns=quantile_returns_map,
        quantile_monotonicity=quantile_mono_map,
        long_short_summary=long_short_summary,
        top_excess_summary=top_excess_summary,
        quantile_cum_returns=primary_q_cum,
        long_short_cum_returns=primary_ls_cum,
        top_excess_cum_returns=primary_top_excess_cum,
        rank_autocorr=rank_autocorr,
        top_quantile_turnover=top_turnover,
        warnings=warnings,
        tz=tz,
        dates=panel.dates,
        symbols=tuple(panel.symbols),
        distribution=distribution,
        rank_autocorr_lags=rank_autocorr_lags,
        quantile_turnover=quantile_turnover,
    )
