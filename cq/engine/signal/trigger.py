"""
离散事件触发信号评估模块 (cq.engine.signal.trigger)

提供：
- `TriggerResult`: 强类型离散触发评估结果容器与惰性 `triggers` / `series_frame` 明细表
- `analyze_triggers`: 离散多空事件（-1/0/+1 或 bool）评估（触发统计、全样本/月度时间等权/按步等权聚类三口径、
  自动最优持有期、胜率/盈亏比/分位数/多空拆分、Numba 单趟持仓窗口 MAE/MFE）
"""

from dataclasses import dataclass, field, fields as dataclass_fields
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
from numba import njit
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
from cq.engine.time_utils import ts_array_to_iso_series


@njit(nogil=True, cache=True)
def _eval_trigger_horizon_jit(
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Numba 单趟计算离散信号在指定持有期内的方向性收益、MAE 与 MFE（与 trig_t 等长对齐）。
    尾部越界或无有效远期收益的触发点填充 NaN 且 valid_mask=False，
    极值基准同时纳入入场价 p_in、离场价 p_out 与持仓窗口 [t+1, t+h]，
    数学上严格保证 MAE <= min(0, dir_ret) <= max(0, dir_ret) <= MFE。
    """
    n_total = trig_t.size
    rets = np.full(n_total, np.nan, dtype=np.float64)
    maes = np.full(n_total, np.nan, dtype=np.float64)
    mfes = np.full(n_total, np.nan, dtype=np.float64)
    valid_mask = np.zeros(n_total, dtype=np.bool_)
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

        rets[k] = dir_ret
        maes[k] = mae
        mfes[k] = mfe
        valid_mask[k] = True

    return rets, maes, mfes, valid_mask, n_long, n_short


@njit(nogil=True, cache=True)
def _compute_event_study_jit(
    trig_t: np.ndarray,
    trig_s: np.ndarray,
    trig_dir: np.ndarray,
    adj_close: np.ndarray,
    ew_nav: np.ndarray,
    pre_steps: int,
    post_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Numba 单趟计算事件研究路径（以触发日 T=0 收盘价为锚点 0%，统计 [-pre_steps, +post_steps]
    区间内的平均累计方向性收益、标准误与相对全市场等权平均累计超额收益）。
    """
    n_offsets = pre_steps + post_steps + 1
    n_steps = adj_close.shape[0]
    n_trig = trig_t.size

    cnts = np.zeros(n_offsets, dtype=np.int64)
    sum_r = np.zeros(n_offsets, dtype=np.float64)
    sum_r2 = np.zeros(n_offsets, dtype=np.float64)
    sum_ex = np.zeros(n_offsets, dtype=np.float64)

    for k in range(n_trig):
        t0 = trig_t[k]
        s = trig_s[k]
        d = trig_dir[k]
        p0 = adj_close[t0, s]
        m0 = ew_nav[t0]
        if not (np.isfinite(p0) and p0 > 0.0 and np.isfinite(m0) and m0 > 0.0):
            continue
        for idx in range(n_offsets):
            off = idx - pre_steps
            ti = t0 + off
            if ti < 0 or ti >= n_steps:
                continue
            pi = adj_close[ti, s]
            mi = ew_nav[ti]
            if not (np.isfinite(pi) and pi > 0.0 and np.isfinite(mi) and mi > 0.0):
                continue
            r = d * (pi / p0 - 1.0)
            mr = d * (mi / m0 - 1.0)
            cnts[idx] += 1
            sum_r[idx] += r
            sum_r2[idx] += r * r
            sum_ex[idx] += r - mr

    mean_ret = np.full(n_offsets, np.nan, dtype=np.float64)
    se_ret = np.full(n_offsets, np.nan, dtype=np.float64)
    mean_ex = np.full(n_offsets, np.nan, dtype=np.float64)

    for idx in range(n_offsets):
        c = cnts[idx]
        if c > 0:
            mu = sum_r[idx] / float(c)
            mean_ret[idx] = mu
            mean_ex[idx] = sum_ex[idx] / float(c)
            if c >= 2:
                var = (sum_r2[idx] - float(c) * mu * mu) / float(c - 1)
                if var < 0.0:
                    var = 0.0
                se_ret[idx] = np.sqrt(var / float(c))
            else:
                se_ret[idx] = 0.0

    return mean_ret, se_ret, mean_ex, cnts


def _compute_cluster_stats(trig_t: np.ndarray, trig_s: np.ndarray) -> Dict[str, Any]:
    """统计同标的连续触发聚簇间隔（评估去重/冷却期需求）"""
    if trig_t.size >= 2:
        order_st = np.lexsort((trig_t, trig_s))
        s_sorted = trig_s[order_st]
        t_sorted = trig_t[order_st]
        gaps = (t_sorted[1:] - t_sorted[:-1])[s_sorted[1:] == s_sorted[:-1]]
    else:
        gaps = np.empty(0, dtype=np.int64)
    if gaps.size == 0:
        return {
            "n_gaps": 0,
            "mean_gap": float("nan"),
            "median_gap": float("nan"),
            "p10_gap": float("nan"),
            "p90_gap": float("nan"),
            "next_bar_repeat_rate": float("nan"),
        }
    return {
        "n_gaps": int(gaps.size),
        "mean_gap": float(np.mean(gaps)),
        "median_gap": float(np.median(gaps)),
        "p10_gap": float(np.percentile(gaps, 10.0)),
        "p90_gap": float(np.percentile(gaps, 90.0)),
        "next_bar_repeat_rate": float(np.mean(gaps == 1)),
    }


def _compute_event_study_summary(
    trig_t: np.ndarray,
    trig_s: np.ndarray,
    trig_dir: np.ndarray,
    adj_close: np.ndarray,
    max_horizon: int,
) -> Dict[str, Any]:
    """以 T=0 为锚点统计 [-pre_steps, +post_steps] 均值/标准误/超额路径"""
    n_steps = int(adj_close.shape[0])
    if trig_t.size == 0 or n_steps < 2:
        return {}
    pre_steps = min(5, n_steps - 1)
    post_steps = min(max_horizon, n_steps - 1)
    prev_c = adj_close[:-1]
    curr_c = adj_close[1:]
    ok_p = np.isfinite(prev_c) & (prev_c > 0.0) & np.isfinite(curr_c) & (curr_c > 0.0)
    step_r = np.where(ok_p, (curr_c - prev_c) / np.where(ok_p, prev_c, 1.0), np.nan)
    ew_r = np.zeros(n_steps - 1, dtype=np.float64)
    for ti in range(n_steps - 1):
        fin_r = step_r[ti][np.isfinite(step_r[ti])]
        if fin_r.size > 0:
            ew_r[ti] = float(np.mean(fin_r))
    ew_nav = np.ones(n_steps, dtype=np.float64)
    ew_nav[1:] = np.cumprod(np.maximum(1.0 + ew_r, 1e-6))

    es_mean, es_se, es_ex, es_cnt = _compute_event_study_jit(
        trig_t, trig_s, trig_dir, adj_close, ew_nav, pre_steps, post_steps
    )
    return {
        "offsets": list(range(-pre_steps, post_steps + 1)),
        "mean_return": es_mean.tolist(),
        "se_return": es_se.tolist(),
        "mean_excess": es_ex.tolist(),
        "n_obs": es_cnt.tolist(),
    }


def _compute_step_year_months(dates: np.ndarray, tz: str) -> np.ndarray:
    """按指定 IANA 时区将时间戳数组转为 YYYYMM 整数键（供离散信号月度时间等权聚合）"""
    if dates.size == 0:
        return np.empty(0, dtype=np.int32)
    dt_s = pl.Series("ts", dates, dtype=pl.Int64).cast(pl.Datetime("ms", time_zone="UTC"))
    if tz.upper() != "UTC":
        dt_s = dt_s.dt.convert_time_zone(tz)
    years = dt_s.dt.year().to_numpy().astype(np.int32, copy=False)
    months = dt_s.dt.month().to_numpy().astype(np.int32, copy=False)
    return years * 100 + months


_TRIGGER_TO_DICT_SKIP = frozenset(
    {"coverage_series", "trigger_counts_series", "dates", "symbols"}
)

_EMPTY_HORIZON_NAN_KEYS = (
    "mean_return",
    "median_return",
    "std_return",
    "t_stat",
    "daily_mean_return",
    "daily_t_stat",
    "win_rate",
    "profit_factor",
    "payoff_ratio",
    "p10_return",
    "p90_return",
    "avg_mae",
    "avg_mfe",
    "time_weighted_mean_return",
    "time_weighted_win_rate",
    "long_mean_return",
    "long_win_rate",
    "short_mean_return",
    "short_win_rate",
)


def _summarize_trigger_horizon(
    arr: np.ndarray,
    maes: np.ndarray,
    mfes: np.ndarray,
    dirs_v: np.ndarray,
    steps_v: np.ndarray,
    ym_v: np.ndarray,
    n_long_h: int,
    n_short_h: int,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """汇总单个持有期的全样本、按步（日）聚类与月度时间等权三口径收益及 MAE/MFE 统计"""
    if arr.size == 0:
        return (
            {
                "n_triggers": 0.0,
                "n_long": 0.0,
                "n_short": 0.0,
                "n_active_days": 0.0,
                "n_active_months": 0.0,
                **{k: float("nan") for k in _EMPTY_HORIZON_NAN_KEYS},
            },
            [],
        )

    mean_ret = float(np.mean(arr))
    std_ret = float(np.std(arr, ddof=1)) if arr.size >= 2 else float("nan")
    t_stat = (
        float(mean_ret / (std_ret / np.sqrt(arr.size)))
        if (arr.size >= 2 and np.isfinite(std_ret) and std_ret > 0.0)
        else float("nan")
    )

    # 按时间步（日）横截面等权聚合，消除多标的同日同步触发虚高池化 t-stat 的假显著性
    uniq_steps, step_inv = np.unique(steps_v, return_inverse=True)
    d_means = np.bincount(step_inv, weights=arr) / np.bincount(step_inv)
    daily_mean = float(np.mean(d_means))
    daily_std = float(np.std(d_means, ddof=1)) if uniq_steps.size >= 2 else float("nan")
    daily_t_stat = (
        float(daily_mean / (daily_std / np.sqrt(uniq_steps.size)))
        if (uniq_steps.size >= 2 and np.isfinite(daily_std) and daily_std > 0.0)
        else float("nan")
    )
    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    gross_win = float(np.sum(wins))
    gross_loss = float(np.abs(np.sum(losses)))
    pf = gross_win / gross_loss if gross_loss > 0.0 else (float("inf") if gross_win > 0.0 else float("nan"))
    if losses.size > 0 and wins.size > 0:
        payoff = float(np.mean(wins) / abs(float(np.mean(losses))))
    elif wins.size > 0 and losses.size == 0:
        payoff = float("inf")
    else:
        payoff = float("nan")

    # 按 (year, month) 先算月内均值/胜率再对活跃月等权平均，防止牛市扎堆触发主导评估
    uniq_ym = np.unique(ym_v)
    m_means = np.empty(uniq_ym.size, dtype=np.float64)
    m_wins = np.empty(uniq_ym.size, dtype=np.float64)
    m_rows: List[Dict[str, Any]] = []
    for idx_m, m_val in enumerate(uniq_ym):
        sub = arr[ym_v == m_val]
        m_mean = float(np.mean(sub))
        m_means[idx_m] = m_mean
        m_wins[idx_m] = float(np.mean(sub > 0.0))
        m_rows.append({"year": int(m_val) // 100, "month": int(m_val) % 100, "return": m_mean})

    long_arr = arr[dirs_v > 0.0]
    short_arr = arr[dirs_v < 0.0]
    stats: Dict[str, float] = {
        "n_triggers": float(arr.size),
        "n_long": float(n_long_h),
        "n_short": float(n_short_h),
        "n_active_days": float(uniq_steps.size),
        "mean_return": mean_ret,
        "median_return": float(np.median(arr)),
        "std_return": std_ret,
        "t_stat": t_stat,
        "daily_mean_return": daily_mean,
        "daily_t_stat": daily_t_stat,
        "win_rate": float(np.mean(arr > 0.0)),
        "profit_factor": pf,
        "payoff_ratio": payoff,
        "p10_return": float(np.percentile(arr, 10.0)),
        "p90_return": float(np.percentile(arr, 90.0)),
        "avg_mae": float(np.mean(maes)),
        "avg_mfe": float(np.mean(mfes)),
        "time_weighted_mean_return": float(np.mean(m_means)),
        "time_weighted_win_rate": float(np.mean(m_wins)),
        "n_active_months": float(uniq_ym.size),
        "long_mean_return": float(np.mean(long_arr)) if long_arr.size > 0 else float("nan"),
        "long_win_rate": float(np.mean(long_arr > 0.0)) if long_arr.size > 0 else float("nan"),
        "short_mean_return": float(np.mean(short_arr)) if short_arr.size > 0 else float("nan"),
        "short_win_rate": float(np.mean(short_arr > 0.0)) if short_arr.size > 0 else float("nan"),
    }
    return stats, m_rows


@dataclass
class TriggerResult:
    """离散事件触发信号评估结果容器（强类型、零连续因子冗余字段）"""

    entry: Literal["open", "close"]
    respect_tradable: bool
    horizons: Tuple[int, ...]
    n_steps: int
    n_symbols: int
    coverage: float
    coverage_series: np.ndarray
    total_triggers: int
    total_long: int
    total_short: int
    active_days: int
    peak_horizon: Optional[int]
    trigger_counts_series: np.ndarray
    horizon_stats: Dict[int, Dict[str, float]]
    monthly_returns: List[Dict[str, Any]]
    warnings: List[str] = field(default_factory=list)
    tz: str = "UTC"
    dates: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    symbols: Tuple[str, ...] = field(default_factory=tuple, repr=False)
    event_study: Dict[str, Any] = field(default_factory=dict)
    filter_stats: Dict[str, Any] = field(default_factory=dict)
    cluster_stats: Dict[str, Any] = field(default_factory=dict)

    # 紧凑底层触发数组（供 .triggers 惰性构建）
    _trig_t: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    _trig_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    _trig_dir: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8), repr=False)
    _trig_entry_price: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _trig_rets: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    _trig_maes: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    _trig_mfes: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    _triggers_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)
    _series_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)

    @property
    def triggers(self) -> pl.DataFrame:
        """按需构建并缓存离散信号逐笔触发打点明细表"""
        if self._triggers_df is None:
            if self._trig_t.size == 0:
                schema: Dict[str, Any] = {
                    "step": pl.Int64,
                    "timestamp": pl.Int64,
                    "datetime": pl.String,
                    "symbol": pl.String,
                    "direction": pl.Int8,
                    "entry_price": pl.Float64,
                }
                for h in self.horizons:
                    schema[f"ret_{h}"] = pl.Float64
                    schema[f"mae_{h}"] = pl.Float64
                    schema[f"mfe_{h}"] = pl.Float64
                self._triggers_df = pl.DataFrame(schema=schema)
            else:
                sym_arr = np.array(self.symbols, dtype=object)
                ts = self.dates[self._trig_t]
                cols: Dict[str, Any] = {
                    "step": self._trig_t,
                    "timestamp": ts,
                    "datetime": ts_array_to_iso_series(ts, tz=self.tz),
                    "symbol": sym_arr[self._trig_s].tolist(),
                    "direction": self._trig_dir,
                    "entry_price": self._trig_entry_price,
                }
                for h in self.horizons:
                    cols[f"ret_{h}"] = self._trig_rets[h]
                    cols[f"mae_{h}"] = self._trig_maes[h]
                    cols[f"mfe_{h}"] = self._trig_mfes[h]
                self._triggers_df = pl.DataFrame(cols)
        return self._triggers_df

    @property
    def series_frame(self) -> pl.DataFrame:
        """按需构建并缓存逐 Bar 触发频率与覆盖率时序表"""
        if self._series_df is None:
            n = int(self.n_steps)
            ts = self.dates[:n] if self.dates.size >= n else np.zeros(n, dtype=np.int64)
            long_cnt = np.zeros(n, dtype=np.int64)
            short_cnt = np.zeros(n, dtype=np.int64)
            if self._trig_t.size > 0 and n > 0:
                valid = (self._trig_t >= 0) & (self._trig_t < n)
                np.add.at(long_cnt, self._trig_t[valid & (self._trig_dir > 0)], 1)
                np.add.at(short_cnt, self._trig_t[valid & (self._trig_dir < 0)], 1)
            cols: Dict[str, Any] = {
                "step": np.arange(n, dtype=np.int64),
                "timestamp": ts,
                "datetime": ts_array_to_iso_series(ts, tz=self.tz),
                "coverage": np.asarray(self.coverage_series, dtype=np.float64),
                "trigger_count": np.asarray(self.trigger_counts_series, dtype=np.int64),
                "long_count": long_cnt,
                "short_count": short_cnt,
            }
            self._series_df = pl.DataFrame(cols)
        return self._series_df

    def to_dict(self) -> Dict[str, Any]:
        """导出严格 JSON 安全的紧凑摘要字典（供 Agent 程序化解析）"""
        return {
            f.name: sanitize_json_value(getattr(self, f.name))
            for f in dataclass_fields(self)
            if not f.name.startswith("_") and f.name not in _TRIGGER_TO_DICT_SKIP
        }

    def horizon_samples(
        self, horizon: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """返回指定持有期每笔触发的只读样本元组 (returns, maes, mfes)，无数据时返回 None"""
        if horizon not in self._trig_rets:
            return None
        rets = self._trig_rets[horizon].view()
        maes = self._trig_maes[horizon].view()
        mfes = self._trig_mfes[horizon].view()
        rets.flags.writeable = False
        maes.flags.writeable = False
        mfes.flags.writeable = False
        return rets, maes, mfes


def analyze_triggers(
    triggers: np.ndarray,
    panel: Panel,
    *,
    horizons: Sequence[int] = (1, 5, 10, 20),
    entry: Literal["open", "close"] = "open",
    respect_tradable: bool = True,
    tz: str = "UTC",
) -> TriggerResult:
    """
    离散事件触发信号统计评估入口（无资金约束，专注事件择时纯度与 MAE/MFE 检验）。

    Args:
        triggers: (T, N) 离散触发矩阵，有限值必须仅包含 -1（做空）、0（无触发）、+1（做多）或布尔值。
        panel: 对齐行情面板（基于后复权价计算远期收益与持仓窗口 MAE/MFE）。
        horizons: 远期持有周期序列（正整数，内部自动去重并按升序排列）。
        entry: 入场时机，默认 "open"（t 步触发在 t+1 开盘入场，严防未来函数）；可选 "close"。
        respect_tradable: 默认 True，自动剔除入场时刻不可买（做多）或不可卖（做空）的触发。
        tz: IANA 时区名称（默认 "UTC"），用于月度时间等权分组与明细表 `datetime` 格式化。
    """
    sig = _validate_signal_matrix(triggers, panel, "triggers")
    unique_horizons = _validate_common_params(horizons, entry, tz)

    n_steps, n_symbols = panel.shape
    warnings: List[str] = []

    finite_vals = sig[np.isfinite(sig)]
    if finite_vals.size > 0 and not np.all(
        (finite_vals == -1.0) | (finite_vals == 0.0) | (finite_vals == 1.0)
    ):
        raise ValueError("triggers 的有限值必须仅包含 -1、0、1（或布尔值）。")

    raw_long_mask = np.isfinite(sig) & (sig > 0.0)
    raw_short_mask = np.isfinite(sig) & (sig < 0.0)
    if entry == "open":
        # 末步 T-1 在 entry='open' 下不存在 t+1 入场价，计入原始可入场窗口前先排除
        raw_long_mask = raw_long_mask.copy()
        raw_short_mask = raw_short_mask.copy()
        raw_long_mask[-1, :] = False
        raw_short_mask[-1, :] = False

    raw_triggers = int(np.sum(raw_long_mask | raw_short_mask))

    if respect_tradable:
        buy_ok = _entry_tradable_mask(panel.can_buy, entry)
        sell_ok = _entry_tradable_mask(panel.can_sell, entry)
        long_mask = raw_long_mask & buy_ok
        short_mask = raw_short_mask & sell_ok
    else:
        long_mask = raw_long_mask
        short_mask = raw_short_mask

    trigger_mask = long_mask | short_mask
    trigger_counts_series = np.sum(trigger_mask, axis=1, dtype=np.int64)
    total_long = int(np.sum(long_mask))
    total_short = int(np.sum(short_mask))
    total_triggers = total_long + total_short
    active_days = int(np.sum(trigger_counts_series > 0))

    blocked_triggers = max(raw_triggers - total_triggers, 0)
    block_rate = (blocked_triggers / float(raw_triggers)) if raw_triggers > 0 else 0.0
    filter_stats: Dict[str, Any] = {
        "raw_triggers": raw_triggers,
        "tradable_triggers": total_triggers,
        "blocked_triggers": blocked_triggers,
        "block_rate": block_rate,
    }

    coverage_series = trigger_counts_series.astype(np.float64) / float(n_symbols)
    cov_slice = coverage_series[:-1] if (entry == "open" and n_steps > 1) else coverage_series
    coverage = float(np.mean(cov_slice)) if cov_slice.size > 0 else 0.0

    # 预先定位所有触发点，由 Numba 内核单趟计算各 horizon 的收益与 MAE/MFE
    trig_t, trig_s = np.nonzero(trigger_mask)
    trig_t_i64 = np.ascontiguousarray(trig_t, dtype=np.int64)
    trig_s_i64 = np.ascontiguousarray(trig_s, dtype=np.int64)
    trig_dir_f64 = np.ascontiguousarray(
        np.where(long_mask[trig_t, trig_s], 1.0, -1.0), dtype=np.float64
    )
    trig_dir_i8 = np.ascontiguousarray(
        np.where(long_mask[trig_t, trig_s], 1, -1), dtype=np.int8
    )
    is_open_entry = entry == "open"
    if trig_t_i64.size > 0:
        if is_open_entry:
            trig_entry_price = np.ascontiguousarray(
                panel.adj_open[trig_t_i64 + 1, trig_s_i64], dtype=np.float64
            )
        else:
            trig_entry_price = np.ascontiguousarray(
                panel.adj_close[trig_t_i64, trig_s_i64], dtype=np.float64
            )
    else:
        trig_entry_price = np.empty(0, dtype=np.float64)

    step_ym = _compute_step_year_months(panel.dates, tz)
    trig_ym = step_ym[trig_t_i64] if trig_t_i64.size > 0 else np.empty(0, dtype=np.int32)

    horizon_stats: Dict[int, Dict[str, float]] = {}
    horizon_monthly_map: Dict[int, List[Dict[str, Any]]] = {}
    trig_rets_map: Dict[int, np.ndarray] = {}
    trig_maes_map: Dict[int, np.ndarray] = {}
    trig_mfes_map: Dict[int, np.ndarray] = {}

    for h in unique_horizons:
        fwd = _compute_forward_returns(panel, h, entry)
        rets_full, maes_full, mfes_full, valid_mask, n_long_h, n_short_h = (
            _eval_trigger_horizon_jit(
                trig_t_i64,
                trig_s_i64,
                trig_dir_f64,
                fwd,
                panel.adj_open,
                panel.adj_high,
                panel.adj_low,
                panel.adj_close,
                h,
                is_open_entry,
            )
        )
        trig_rets_map[h] = rets_full
        trig_maes_map[h] = maes_full
        trig_mfes_map[h] = mfes_full

        h_stats, m_rows = _summarize_trigger_horizon(
            rets_full[valid_mask],
            maes_full[valid_mask],
            mfes_full[valid_mask],
            trig_dir_f64[valid_mask],
            trig_t_i64[valid_mask],
            trig_ym[valid_mask],
            int(n_long_h),
            int(n_short_h),
        )
        horizon_stats[h] = h_stats
        if m_rows:
            horizon_monthly_map[h] = m_rows

    # 自动最优持有期：按月度时间等权均值最大选取
    peak_horizon: Optional[int] = None
    best_tw = -float("inf")
    for h in unique_horizons:
        tw_val = horizon_stats[h]["time_weighted_mean_return"]
        if np.isfinite(tw_val) and tw_val > best_tw:
            best_tw = tw_val
            peak_horizon = h

    event_study = _compute_event_study_summary(
        trig_t_i64,
        trig_s_i64,
        trig_dir_f64,
        panel.adj_close,
        max(unique_horizons) if unique_horizons else 20,
    )
    cluster_stats = _compute_cluster_stats(trig_t_i64, trig_s_i64)

    if total_triggers == 0:
        warnings.append("过滤后无有效离散触发信号。")
    elif total_triggers < 30:
        warnings.append(f"离散触发总次数仅 {total_triggers} 次 (<30)，统计结论可能不稳定。")
    if respect_tradable and raw_triggers > 0 and block_rate > 0.1:
        warnings.append(
            f"不可交易拦截率偏高 ({block_rate * 100:.1f}%, {blocked_triggers}/{raw_triggers})，部分触发次日无法实际成交。"
        )

    return TriggerResult(
        entry=entry,
        respect_tradable=respect_tradable,
        horizons=unique_horizons,
        n_steps=n_steps,
        n_symbols=n_symbols,
        coverage=coverage,
        coverage_series=coverage_series,
        total_triggers=total_triggers,
        total_long=total_long,
        total_short=total_short,
        active_days=active_days,
        peak_horizon=peak_horizon,
        trigger_counts_series=trigger_counts_series,
        horizon_stats=horizon_stats,
        monthly_returns=(
            horizon_monthly_map.get(peak_horizon, [])
            if peak_horizon is not None
            else (horizon_monthly_map.get(unique_horizons[0], []) if unique_horizons else [])
        ),
        warnings=warnings,
        tz=tz,
        dates=panel.dates,
        symbols=tuple(panel.symbols),
        event_study=event_study,
        filter_stats=filter_stats,
        cluster_stats=cluster_stats,
        _trig_t=trig_t_i64,
        _trig_s=trig_s_i64,
        _trig_dir=trig_dir_i8,
        _trig_entry_price=trig_entry_price,
        _trig_rets=trig_rets_map,
        _trig_maes=trig_maes_map,
        _trig_mfes=trig_mfes_map,
    )
