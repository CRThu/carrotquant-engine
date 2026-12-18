"""
回撤、滚动夏普、毛净值、分期表、基准归因、IS/OOS 与交易归因计算 (cq.engine.metrics.attribution)
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import polars as pl

from cq.engine.panel_ops import nan_safe_float
from cq.engine.time_utils import parse_date_to_ms, ts_to_iso_str, validate_tz


def _safe_period_returns(curve: np.ndarray) -> np.ndarray:
    """计算相邻步收益率，前值 <= 0 或非有限时置为 0.0 避免除零或符号翻转"""
    if curve.size < 2:
        return np.empty(0, dtype=np.float64)
    prev = curve[:-1]
    curr = curve[1:]
    valid = np.isfinite(prev) & (prev > 0.0) & np.isfinite(curr)
    safe_prev = np.where(valid, prev, 1.0)
    return np.where(valid, (curr - safe_prev) / safe_prev, 0.0)


def compute_drawdown_series(
    equity: np.ndarray,
) -> Tuple[np.ndarray, float, int, int, Optional[int]]:
    """
    计算净值回撤序列与最大回撤元信息（保护破产/非正净值不产生翻转或除零）。

    Returns:
        (drawdown_series, max_drawdown, peak_idx, trough_idx, recovery_steps)
    """
    n = equity.size
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0, 0, 0, 0

    fin = np.isfinite(equity)
    non_neg = np.where(fin, np.maximum(equity, 0.0), 0.0)
    cummax = np.maximum.accumulate(non_neg)
    dd = np.zeros(n, dtype=np.float64)
    pos_peak = (cummax > 0.0) & fin
    dd[pos_peak] = np.clip((equity[pos_peak] - cummax[pos_peak]) / cummax[pos_peak], -1.0, 0.0)

    trough_idx = int(np.argmin(dd))
    max_dd = float(dd[trough_idx])
    if max_dd >= 0.0:
        return dd, 0.0, 0, 0, 0

    peak_val = float(cummax[trough_idx])
    peak_candidates = np.flatnonzero(
        fin[: trough_idx + 1] & (non_neg[: trough_idx + 1] >= peak_val - 1e-12)
    )
    peak_idx = int(peak_candidates[0]) if peak_candidates.size > 0 else 0

    after = np.flatnonzero(fin[trough_idx + 1 :] & (equity[trough_idx + 1 :] >= peak_val - 1e-12))
    recovery_steps = int(after[0] + 1) if after.size > 0 else None
    return dd, max_dd, peak_idx, trough_idx, recovery_steps


def compute_rolling_sharpe(
    equity: np.ndarray,
    window: int,
    ann_factor: float,
    risk_free_rate: float = 0.0,
) -> np.ndarray:
    """计算滚动窗口年化夏普序列（前 window 步为 NaN，标准差为 0 时置 NaN，扣减无风险利率）"""
    n = equity.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out
    rets = _safe_period_returns(equity)
    rf_step = risk_free_rate / ann_factor
    scale = float(np.sqrt(ann_factor))
    for i in range(window - 1, rets.size):
        seg = rets[i - window + 1 : i + 1]
        sd = float(np.std(seg, ddof=1))
        if sd > 1e-12 and np.isfinite(sd):
            out[i + 1] = float(np.mean(seg - rf_step) / sd * scale)
    return out


def compute_gross_nav(
    equity: np.ndarray,
    initial_cash: float,
    trade_steps: np.ndarray,
    trade_fees: np.ndarray,
) -> np.ndarray:
    """基于逐笔累计已付费用还原费前毛净值曲线（零额外回测开销，直观展示费用侵蚀）"""
    n = equity.size
    if n == 0 or initial_cash <= 0.0:
        return np.empty(0, dtype=np.float64)
    bar_fees = np.zeros(n, dtype=np.float64)
    if trade_steps.size > 0:
        valid_t = (trade_steps >= 0) & (trade_steps < n)
        np.add.at(bar_fees, trade_steps[valid_t], trade_fees[valid_t])
    return (equity + np.cumsum(bar_fees)) / float(initial_cash)


def _compute_max_underwater_steps(dd_series: np.ndarray) -> int:
    """计算最长连续处于水下（dd < 0，未创出新高）的步数；单调上涨时为 0"""
    max_uw = 0
    cur_uw = 0
    for val in dd_series:
        if val < 0.0:
            cur_uw += 1
            if cur_uw > max_uw:
                max_uw = cur_uw
        else:
            cur_uw = 0
    return max_uw


def _compute_period_tables(
    dates: np.ndarray,
    equity: np.ndarray,
    initial_cash: float,
    annualization_factor: float,
    risk_free_rate: float,
    tz: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """计算分年收益/回撤/夏普表与分月收益表（单趟分段，无 O(Y*T) 重复扫描）"""
    n = dates.size
    if n == 0:
        return [], []

    validate_tz(tz)
    dt_s = pl.Series("ts", dates, dtype=pl.Int64).cast(pl.Datetime("ms", time_zone="UTC"))
    if tz.upper() != "UTC":
        dt_s = dt_s.dt.convert_time_zone(tz)
    years = dt_s.dt.year().to_numpy().astype(np.int32, copy=False)
    months = dt_s.dt.month().to_numpy().astype(np.int32, copy=False)

    rf_per_step = risk_free_rate / annualization_factor
    yearly_rows: List[Dict[str, Any]] = []
    yr_change = np.flatnonzero(np.concatenate(([True], years[1:] != years[:-1])))
    for k, start_i in enumerate(yr_change):
        start_i = int(start_i)
        end_i = int(yr_change[k + 1] - 1) if k + 1 < yr_change.size else n - 1
        base_eq = float(equity[start_i - 1]) if start_i > 0 else float(initial_cash)
        end_eq = float(equity[end_i])
        yr_ret = (end_eq / base_eq - 1.0) if (np.isfinite(base_eq) and base_eq > 0.0) else 0.0

        seg_eq = np.concatenate((np.array([base_eq], dtype=np.float64), equity[start_i : end_i + 1]))
        _, yr_mdd, _, _, _ = compute_drawdown_series(seg_eq)

        seg_rets = _safe_period_returns(equity[max(0, start_i - 1) : end_i + 1])
        if seg_rets.size >= 2:
            sd = float(np.std(seg_rets, ddof=1))
            yr_sharpe = (
                float(np.mean(seg_rets - rf_per_step) / sd * np.sqrt(annualization_factor))
                if sd > 0.0
                else 0.0
            )
        else:
            yr_sharpe = 0.0

        yearly_rows.append(
            {
                "year": int(years[start_i]),
                "return": float(yr_ret),
                "max_drawdown": float(yr_mdd),
                "sharpe": float(yr_sharpe),
            }
        )

    monthly_rows: List[Dict[str, Any]] = []
    ym = years * 100 + months
    change_idx = np.flatnonzero(np.concatenate(([True], ym[1:] != ym[:-1])))
    for k, start_i in enumerate(change_idx):
        start_i = int(start_i)
        end_i = int(change_idx[k + 1] - 1) if k + 1 < change_idx.size else n - 1
        base_eq = float(equity[start_i - 1]) if start_i > 0 else float(initial_cash)
        end_eq = float(equity[end_i])
        m_ret = (end_eq / base_eq - 1.0) if (np.isfinite(base_eq) and base_eq > 0.0) else 0.0
        monthly_rows.append(
            {
                "year": int(years[start_i]),
                "month": int(months[start_i]),
                "return": float(m_ret),
            }
        )

    return yearly_rows, monthly_rows


def _compute_benchmark_attribution(
    equity: np.ndarray,
    strat_rets: np.ndarray,
    benchmark: np.ndarray,
    annualization_factor: float,
    risk_free_rate: float,
    total_return: float,
    annualized_return: float,
) -> Dict[str, Any]:
    """计算相对基准的超额收益、CAPM Alpha/Beta、年化跟踪误差、信息比率、超额胜率与超额最大回撤"""
    n = benchmark.size
    valid_b = np.flatnonzero(np.isfinite(benchmark) & (benchmark > 0.0))
    if n < 2 or valid_b.size < 2:
        return {
            k: float("nan")
            for k in (
                "benchmark_return",
                "benchmark_annualized_return",
                "excess_return",
                "excess_annualized_return",
                "alpha",
                "beta",
                "tracking_error",
                "information_ratio",
                "excess_win_rate",
                "excess_max_drawdown",
                "upside_capture",
                "downside_capture",
            )
        }

    b_start = float(benchmark[valid_b[0]])
    b_end = float(benchmark[valid_b[-1]])
    bench_total_ret = b_end / b_start - 1.0
    bench_periods = int(valid_b[-1] - valid_b[0])
    bench_ann_ret = (
        -1.0
        if bench_total_ret <= -1.0
        else float((1.0 + bench_total_ret) ** (annualization_factor / bench_periods) - 1.0)
    )

    bench_rets = _safe_period_returns(benchmark)
    both_ok = (
        np.isfinite(benchmark[:-1])
        & (benchmark[:-1] > 0.0)
        & np.isfinite(benchmark[1:])
        & (benchmark[1:] > 0.0)
        & np.isfinite(equity[:-1])
        & (equity[:-1] > 0.0)
        & np.isfinite(equity[1:])
    )
    rs = strat_rets[both_ok]
    rb = bench_rets[both_ok]
    rf_step = risk_free_rate / annualization_factor

    beta = alpha = tracking_error = ir = upside_capture = downside_capture = float("nan")
    excess_win_rate = float(np.mean(rs > rb)) if rs.size >= 1 else float("nan")

    if rs.size >= 2:
        var_b = float(np.var(rb, ddof=1))
        if var_b > 0.0:
            cov_sb = float(np.cov(rs, rb, ddof=1)[0, 1])
            beta = cov_sb / var_b
            alpha = float(
                ((np.mean(rs) - rf_step) - beta * (np.mean(rb) - rf_step)) * annualization_factor
            )
        diff_r = rs - rb
        te_step = float(np.std(diff_r, ddof=1))
        tracking_error = float(te_step * np.sqrt(annualization_factor))
        ir = float(np.mean(diff_r) / te_step * np.sqrt(annualization_factor)) if te_step > 0.0 else 0.0

        for mask, is_up in ((rb > 0.0, True), (rb < 0.0, False)):
            if np.any(mask):
                b_mean = float(np.mean(rb[mask]))
                cap = float(np.mean(rs[mask]) / b_mean) if abs(b_mean) > 1e-12 else float("nan")
                if is_up:
                    upside_capture = cap
                else:
                    downside_capture = cap

    valid_both = np.flatnonzero(
        np.isfinite(benchmark) & (benchmark > 0.0) & np.isfinite(equity) & (equity > 0.0)
    )
    if valid_both.size >= 2:
        rel_nav = (equity[valid_both] / equity[valid_both[0]]) / (
            benchmark[valid_both] / benchmark[valid_both[0]]
        )
        _, excess_mdd, _, _, _ = compute_drawdown_series(rel_nav)
        if valid_both[0] > 0 or valid_both[-1] < n - 1:
            span = int(valid_both[-1] - valid_both[0])
            s_span_ret = float(equity[valid_both[-1]] / equity[valid_both[0]] - 1.0)
            s_span_ann = (
                -1.0
                if s_span_ret <= -1.0
                else float((1.0 + s_span_ret) ** (annualization_factor / span) - 1.0)
            )
            b_span_ret = float(benchmark[valid_both[-1]] / benchmark[valid_both[0]] - 1.0)
            b_span_ann = (
                -1.0
                if b_span_ret <= -1.0
                else float((1.0 + b_span_ret) ** (annualization_factor / span) - 1.0)
            )
            excess_ret = s_span_ret - b_span_ret
            excess_ann = s_span_ann - b_span_ann
        else:
            excess_ret = total_return - bench_total_ret
            excess_ann = annualized_return - bench_ann_ret
    else:
        excess_mdd = 0.0
        excess_ret = total_return - bench_total_ret
        excess_ann = annualized_return - bench_ann_ret

    return {
        "benchmark_return": float(bench_total_ret),
        "benchmark_annualized_return": float(bench_ann_ret),
        "excess_return": float(excess_ret),
        "excess_annualized_return": float(excess_ann),
        "alpha": float(alpha),
        "beta": float(beta),
        "tracking_error": float(tracking_error),
        "information_ratio": float(ir),
        "excess_win_rate": float(excess_win_rate),
        "excess_max_drawdown": float(excess_mdd),
        "upside_capture": float(upside_capture),
        "downside_capture": float(downside_capture),
    }


def _compute_top_drawdowns(
    dates: np.ndarray,
    dd_series: np.ndarray,
    tz: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """基于与全局 max_drawdown 完全一致的 dd_series 提取互不重叠的 Top-K 历史最大回撤区间"""
    n = dd_series.size
    if n == 0 or dates.size != n:
        return []
    episodes: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        if dd_series[i] < -1e-12:
            peak_idx = max(0, i - 1)
            trough_idx = i
            trough_dd = float(dd_series[i])
            j = i + 1
            while j < n and dd_series[j] < -1e-12:
                if float(dd_series[j]) < trough_dd:
                    trough_dd = float(dd_series[j])
                    trough_idx = j
                j += 1
            rec_idx = j if j < n else None
            episodes.append(
                {
                    "start_date": ts_to_iso_str(int(dates[peak_idx]), "%Y-%m-%d", tz=tz),
                    "trough_date": ts_to_iso_str(int(dates[trough_idx]), "%Y-%m-%d", tz=tz),
                    "recovery_date": (
                        ts_to_iso_str(int(dates[rec_idx]), "%Y-%m-%d", tz=tz)
                        if rec_idx is not None
                        else None
                    ),
                    "depth": trough_dd,
                    "duration_steps": int(trough_idx - peak_idx),
                    "recovery_steps": (
                        int(rec_idx - trough_idx) if rec_idx is not None else None
                    ),
                }
            )
            i = j + 1
        else:
            i += 1

    episodes.sort(key=lambda r: float(r["depth"]))
    return [{**ep, "rank": rank} for rank, ep in enumerate(episodes[:top_k], start=1)]


def _summarize_equity_segment(
    dates: np.ndarray,
    equity: np.ndarray,
    ann_factor: float,
    risk_free_rate: float,
    tz: str,
    *,
    prev_equity: Optional[float] = None,
) -> Dict[str, Any]:
    """计算净值子区间的核心绩效摘要（供 IS/OOS 对比，复用 _safe_period_returns）"""
    n = equity.size
    start_s = ts_to_iso_str(int(dates[0]), "%Y-%m-%d", tz=tz) if n > 0 else ""
    end_s = ts_to_iso_str(int(dates[-1]), "%Y-%m-%d", tz=tz) if n > 0 else ""
    base_eq = (
        float(prev_equity)
        if (prev_equity is not None and np.isfinite(prev_equity) and prev_equity > 0.0)
        else (float(equity[0]) if n > 0 else float("nan"))
    )
    if n == 0 or not (np.isfinite(base_eq) and base_eq > 0.0):
        return {
            "n_steps": int(n),
            "start_date": start_s,
            "end_date": end_s,
            "total_return": float("nan"),
            "annualized_return": float("nan"),
            "annualized_volatility": float("nan"),
            "sharpe_ratio": float("nan"),
            "max_drawdown": float("nan"),
            "calmar_ratio": float("nan"),
            "daily_win_rate": float("nan"),
        }

    eq_with_base = (
        np.concatenate((np.array([base_eq], dtype=np.float64), equity))
        if prev_equity is not None
        else equity
    )
    span_steps = eq_with_base.size - 1
    if span_steps < 1:
        return {
            "n_steps": int(n),
            "start_date": start_s,
            "end_date": end_s,
            "total_return": 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "calmar_ratio": 0.0,
            "daily_win_rate": 0.0,
        }

    total_ret = float(eq_with_base[-1] / base_eq - 1.0)
    ann_ret = -1.0 if total_ret <= -1.0 else float((1.0 + total_ret) ** (ann_factor / span_steps) - 1.0)
    rets = _safe_period_returns(eq_with_base)
    sd = float(np.std(rets, ddof=1)) if rets.size >= 2 else 0.0
    ann_vol = float(sd * np.sqrt(ann_factor))
    rf_step = risk_free_rate / ann_factor
    sharpe = float((np.mean(rets) - rf_step) / sd * np.sqrt(ann_factor)) if sd > 1e-12 else 0.0
    _, mdd, _, _, _ = compute_drawdown_series(eq_with_base)
    calmar = float(ann_ret / abs(mdd)) if mdd < -1e-12 else 0.0
    win_rate = float(np.mean(rets > 0.0)) if rets.size > 0 else 0.0
    return {
        "n_steps": int(n),
        "start_date": start_s,
        "end_date": end_s,
        "total_return": total_ret,
        "annualized_return": ann_ret,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(mdd),
        "calmar_ratio": calmar,
        "daily_win_rate": win_rate,
    }


def _compute_is_oos_summary(
    dates: np.ndarray,
    equity: np.ndarray,
    split_date: str,
    ann_factor: float,
    risk_free_rate: float,
    tz: str,
) -> Optional[Dict[str, Any]]:
    """按目标时区自然日将净值曲线切分为样本内 (IS) 与样本外 (OOS) 两段并计算连乘守恒的对比绩效"""
    n = equity.size
    if n < 4:
        return None
    clean_s = split_date.strip()
    if len(clean_s) == 10 and clean_s[4] == "-" and clean_s[7] == "-":
        split_ms = int(
            pl.Series("_d", [clean_s])
            .str.strptime(pl.Datetime("ms"), "%Y-%m-%d")
            .dt.replace_time_zone(tz)
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .item()
        )
    else:
        split_ms = parse_date_to_ms(clean_s)
    split_step = int(np.searchsorted(dates, split_ms, side="left"))
    if split_step < 2 or split_step > n - 2:
        return None
    return {
        "split_date": split_date,
        "split_step": split_step,
        "in_sample": _summarize_equity_segment(
            dates[:split_step], equity[:split_step], ann_factor, risk_free_rate, tz
        ),
        "out_of_sample": _summarize_equity_segment(
            dates[split_step:],
            equity[split_step:],
            ann_factor,
            risk_free_rate,
            tz,
            prev_equity=float(equity[split_step - 1]),
        ),
    }


def _compute_mfe_efficiency(
    adj_high: np.ndarray,
    rt_sym: np.ndarray,
    rt_entry_step: np.ndarray,
    rt_exit_step: np.ndarray,
    rt_entry_price: np.ndarray,
    rt_exit_price: np.ndarray,
    matching_mode: str = "open",
) -> Tuple[Optional[float], Optional[float]]:
    """计算 MFE 捕获效率（均值与中位数，严格按 matching_mode 界定持仓期最高价窗口）"""
    n_rt = rt_sym.size
    if n_rt == 0 or adj_high.ndim != 2 or adj_high.shape[0] == 0:
        return None, None

    t_len, n_sym = adj_high.shape
    effs: List[float] = []
    for i in range(n_rt):
        s_idx = int(rt_sym[i])
        if s_idx < 0 or s_idx >= n_sym:
            continue
        e_st = int(rt_entry_step[i])
        x_st = int(rt_exit_step[i])
        ep = float(rt_entry_price[i])
        xp = float(rt_exit_price[i])
        if not (np.isfinite(ep) and np.isfinite(xp)):
            continue
        max_high = max(ep, xp)
        if e_st < x_st:
            lo, hi = (
                (max(0, e_st), min(t_len, x_st))
                if matching_mode == "open"
                else (max(0, e_st + 1), min(t_len, x_st + 1))
            )
            if lo < hi:
                seg = adj_high[lo:hi, s_idx]
                fin_seg = seg[np.isfinite(seg)]
                if fin_seg.size > 0:
                    max_high = max(max_high, float(np.max(fin_seg)))
        mfe_gain = max_high - ep
        if np.isfinite(mfe_gain) and mfe_gain > 1e-12:
            eff = (xp - ep) / mfe_gain
            if np.isfinite(eff):
                effs.append(float(eff))

    if not effs:
        return None, None
    arr = np.asarray(effs, dtype=np.float64)
    return float(np.mean(arr)), float(np.median(arr))


def _compute_exit_timing(
    adj_close: np.ndarray,
    rt_sym: np.ndarray,
    rt_exit_step: np.ndarray,
    rt_exit_price: np.ndarray,
    max_steps: int,
) -> Optional[Dict[str, Any]]:
    """评估平仓后 1..max_steps 步内标的后续走势，检验是否过早止盈或精准逃顶"""
    n_rt = rt_sym.size
    if n_rt == 0 or adj_close.ndim != 2 or adj_close.shape[0] == 0:
        return None

    t_len, n_sym = adj_close.shape
    base_valid = (
        (rt_sym >= 0)
        & (rt_sym < n_sym)
        & np.isfinite(rt_exit_price)
        & (rt_exit_price > 1e-12)
    )
    if not np.any(base_valid):
        return None

    horizon_steps = list(range(1, max_steps + 1))
    mean_returns: List[Optional[float]] = []
    median_returns: List[Optional[float]] = []
    win_rates: List[Optional[float]] = []
    any_valid_mask = np.zeros(n_rt, dtype=bool)

    for k in horizon_steps:
        tgt = rt_exit_step + k
        idx = np.flatnonzero(base_valid & (tgt >= 0) & (tgt < t_len))
        if idx.size == 0:
            mean_returns.append(None)
            median_returns.append(None)
            win_rates.append(None)
            continue
        fwd_p = adj_close[tgt[idx], rt_sym[idx]]
        fin = np.isfinite(fwd_p)
        if not np.any(fin):
            mean_returns.append(None)
            median_returns.append(None)
            win_rates.append(None)
            continue
        valid_idx = idx[fin]
        any_valid_mask[valid_idx] = True
        fwd_r = (fwd_p[fin] - rt_exit_price[valid_idx]) / rt_exit_price[valid_idx]
        mean_returns.append(nan_safe_float(float(np.mean(fwd_r))))
        median_returns.append(nan_safe_float(float(np.median(fwd_r))))
        win_rates.append(nan_safe_float(float(np.mean(fwd_r > 0.0))))

    n_valid = int(np.sum(any_valid_mask))
    if n_valid == 0:
        return None
    return {
        "horizon_steps": horizon_steps,
        "n_valid_trades": n_valid,
        "mean_returns": mean_returns,
        "median_returns": median_returns,
        "win_rates": win_rates,
    }


def _compute_symbol_attribution(
    symbols: Tuple[str, ...],
    rt_sym: np.ndarray,
    rt_pnl: np.ndarray,
    rt_fee: np.ndarray,
) -> List[Dict[str, Any]]:
    """按标的聚合平仓回合贡献（按 realized_pnl 降序）"""
    if rt_sym.size == 0:
        return []
    rows: List[Dict[str, Any]] = []
    for s_idx in np.unique(rt_sym):
        s_i = int(s_idx)
        if s_i < 0 or s_i >= len(symbols):
            continue
        mask = rt_sym == s_i
        pnls = rt_pnl[mask]
        fees = rt_fee[mask]
        n_t = int(pnls.size)
        rows.append(
            {
                "symbol": symbols[s_i],
                "n_trades": n_t,
                "win_rate": float(np.mean(pnls > 0.0)) if n_t > 0 else 0.0,
                "realized_pnl": float(np.sum(pnls)),
                "total_fees": float(np.sum(fees)),
            }
        )
    rows.sort(key=lambda r: (-r["realized_pnl"], r["symbol"]))
    return rows
