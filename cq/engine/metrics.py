"""
回测绩效指标、基准归因与 Numba FIFO 交易统计 (cq.engine.metrics)

基于 `BacktestResult` 计算：
1. 收益与风险指标（累计/年化收益、年化波动率、夏普、索提诺、最大回撤及修复周期、卡玛比率、换手与费用）；
2. Numba O(M) 单趟 FIFO 成交配对统计（已实现盈亏、胜率、盈亏比、最大连亏，精确分摊开平双边费用）；
3. 基准超额归因（基准收益、超额收益、Alpha、Beta、信息比率 IR、超额最大回撤）；
4. 分年与分月收益明细表，以及面向 Agent 的自动诊断告警。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from numba import njit
import numpy as np
import polars as pl

from cq.engine.kernel import BacktestResult
from cq.engine.panel import nan_safe_float
from cq.engine.time_utils import resolve_annualization_factor, ts_to_iso_str, validate_tz


@njit(nogil=True, cache=True)
def fifo_trade_stats_jit(
    sym_idx: np.ndarray,
    side: np.ndarray,
    shares: np.ndarray,
    price: np.ndarray,
    fee: np.ndarray,
    n_symbols: int,
) -> Tuple[int, int, int, float, float, int, float]:
    """
    O(M) 单趟 Numba FIFO 现货多头成交配对内核（零动态内存分配）。

    每笔开仓记录剩余股数、成交价与每股开仓费用；平仓时按 FIFO 逐笔核销，
    双边扣减开仓与平仓按比例分摊的手续费。

    Returns:
        (n_closed, n_wins, n_losses, gross_profit, gross_loss, max_consec_losses, total_realized_pnl)
    """
    m = sym_idx.size
    if m == 0 or n_symbols <= 0:
        return 0, 0, 0, 0.0, 0.0, 0, 0.0

    # 每标的链式 FIFO 队列：槽位总数上限为总成交笔数 M
    head = np.full(n_symbols, -1, dtype=np.int64)
    tail = np.full(n_symbols, -1, dtype=np.int64)
    next_slot = np.empty(m, dtype=np.int64)
    lot_rem = np.empty(m, dtype=np.float64)
    lot_price = np.empty(m, dtype=np.float64)
    lot_fee_ps = np.empty(m, dtype=np.float64)
    alloc_ptr = 0

    n_closed = 0
    n_wins = 0
    n_losses = 0
    gross_profit = 0.0
    gross_loss = 0.0
    cur_consec_losses = 0
    max_consec_losses = 0
    total_realized_pnl = 0.0

    for k in range(m):
        s = sym_idx[k]
        if s < 0 or s >= n_symbols:
            continue
        sh = shares[k]
        px = price[k]
        fe = fee[k]
        if sh <= 0.0 or not np.isfinite(sh):
            continue

        if side[k] == 1:
            slot = alloc_ptr
            alloc_ptr += 1
            lot_rem[slot] = sh
            lot_price[slot] = px
            lot_fee_ps[slot] = fe / sh
            next_slot[slot] = -1
            if tail[s] == -1:
                head[s] = slot
                tail[s] = slot
            else:
                next_slot[tail[s]] = slot
                tail[s] = slot
        elif side[k] == -1:
            rem_sell = sh
            exit_fee_ps = fe / sh
            leg_pnl = 0.0
            matched_any = False

            while rem_sell > 1e-12 and head[s] != -1:
                h = head[s]
                avail = lot_rem[h]
                matched = rem_sell if rem_sell < avail else avail
                leg_pnl += matched * (px - lot_price[h] - lot_fee_ps[h] - exit_fee_ps)
                matched_any = True
                rem_sell -= matched
                avail -= matched
                if avail <= 1e-12:
                    head[s] = next_slot[h]
                    if head[s] == -1:
                        tail[s] = -1
                else:
                    lot_rem[h] = avail

            if matched_any:
                n_closed += 1
                total_realized_pnl += leg_pnl
                if leg_pnl > 0.0:
                    n_wins += 1
                    gross_profit += leg_pnl
                    cur_consec_losses = 0
                elif leg_pnl < 0.0:
                    n_losses += 1
                    gross_loss += -leg_pnl
                    cur_consec_losses += 1
                    if cur_consec_losses > max_consec_losses:
                        max_consec_losses = cur_consec_losses
                else:
                    cur_consec_losses = 0

    return (
        n_closed,
        n_wins,
        n_losses,
        gross_profit,
        gross_loss,
        max_consec_losses,
        total_realized_pnl,
    )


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
    peak_candidates = np.flatnonzero(fin[: trough_idx + 1] & (non_neg[: trough_idx + 1] >= peak_val - 1e-12))
    peak_idx = int(peak_candidates[0]) if peak_candidates.size > 0 else 0

    after = np.flatnonzero(fin[trough_idx + 1 :] & (equity[trough_idx + 1 :] >= peak_val - 1e-12))
    recovery_steps = int(after[0] + 1) if after.size > 0 else None
    return dd, max_dd, peak_idx, trough_idx, recovery_steps


def _safe_period_returns(curve: np.ndarray) -> np.ndarray:
    """计算相邻步收益率，前值 <= 0 或非有限时置为 0.0 避免除零或符号翻转"""
    if curve.size < 2:
        return np.empty(0, dtype=np.float64)
    prev = curve[:-1]
    curr = curve[1:]
    valid = np.isfinite(prev) & (prev > 0.0) & np.isfinite(curr)
    safe_prev = np.where(valid, prev, 1.0)
    return np.where(valid, (curr - safe_prev) / safe_prev, 0.0)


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

    # 复用 Polars 内置 IANA 时区库，向量化提取年/月，无需额外安装 tzdata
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

        # 前接上年末（或初始）基准净值计算当年最大回撤，避免漏算跨年首日跳空下跌
        seg_eq = np.concatenate((np.array([base_eq], dtype=np.float64), equity[start_i : end_i + 1]))
        _, yr_mdd, _, _, _ = compute_drawdown_series(seg_eq)

        seg_for_ret = equity[max(0, start_i - 1) : end_i + 1]
        seg_rets = _safe_period_returns(seg_for_ret)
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
    """计算相对基准的超额收益、CAPM Alpha、Beta、信息比率与超额最大回撤"""
    n = benchmark.size
    valid_b = np.flatnonzero(np.isfinite(benchmark) & (benchmark > 0.0))
    if n < 2 or valid_b.size < 2:
        return {
            "benchmark_return": float("nan"),
            "benchmark_annualized_return": float("nan"),
            "excess_return": float("nan"),
            "excess_annualized_return": float("nan"),
            "alpha": float("nan"),
            "beta": float("nan"),
            "information_ratio": float("nan"),
            "excess_max_drawdown": float("nan"),
        }

    b_start = float(benchmark[valid_b[0]])
    b_end = float(benchmark[valid_b[-1]])
    bench_total_ret = b_end / b_start - 1.0
    bench_periods = int(valid_b[-1] - valid_b[0])
    if bench_total_ret <= -1.0:
        bench_ann_ret = -1.0
    else:
        bench_ann_ret = float((1.0 + bench_total_ret) ** (annualization_factor / bench_periods) - 1.0)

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

    if rs.size >= 2:
        var_b = float(np.var(rb, ddof=1))
        if var_b > 0.0:
            cov_sb = float(np.cov(rs, rb, ddof=1)[0, 1])
            beta = cov_sb / var_b
            alpha = float(((np.mean(rs) - rf_step) - beta * (np.mean(rb) - rf_step)) * annualization_factor)
        else:
            beta = float("nan")
            alpha = float("nan")

        diff_r = rs - rb
        te = float(np.std(diff_r, ddof=1))
        ir = float(np.mean(diff_r) / te * np.sqrt(annualization_factor)) if te > 0.0 else 0.0
    else:
        beta = float("nan")
        alpha = float("nan")
        ir = float("nan")

    # 直接以有效对齐点的归一化净值比计算相对强弱曲线，避免基准首尾 NaN 造成跨期错配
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
        "information_ratio": float(ir),
        "excess_max_drawdown": float(excess_mdd),
    }


@dataclass
class PerformanceMetrics:
    """结构化回测绩效指标容器"""

    n_steps: int
    start_date: str
    end_date: str
    annualization_factor: float
    initial_cash: float
    final_equity: float
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_start: str
    max_drawdown_end: str
    max_drawdown_recovery_steps: Optional[int]
    calmar_ratio: float
    avg_daily_turnover: float
    total_fees: float
    n_trades: int
    n_closed_trades: int
    win_rate: float
    profit_factor: float
    max_consecutive_losses: int
    total_realized_pnl: float
    drawdown_series: np.ndarray = field(repr=False)
    benchmark_series: Optional[np.ndarray] = field(default=None, repr=False)
    benchmark_metrics: Optional[Dict[str, Any]] = None
    yearly_returns: List[Dict[str, Any]] = field(default_factory=list)
    monthly_returns: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    tz: str = "UTC"

    def to_dict(self) -> Dict[str, Any]:
        """导出严格 JSON 安全的字典（所有 NaN/Inf 转为 None）"""
        out: Dict[str, Any] = {
            "n_steps": self.n_steps,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "tz": self.tz,
            "annualization_factor": nan_safe_float(self.annualization_factor),
            "initial_cash": nan_safe_float(self.initial_cash),
            "final_equity": nan_safe_float(self.final_equity),
            "total_return": nan_safe_float(self.total_return),
            "annualized_return": nan_safe_float(self.annualized_return),
            "annualized_volatility": nan_safe_float(self.annualized_volatility),
            "sharpe_ratio": nan_safe_float(self.sharpe_ratio),
            "sortino_ratio": nan_safe_float(self.sortino_ratio),
            "max_drawdown": nan_safe_float(self.max_drawdown),
            "max_drawdown_start": self.max_drawdown_start,
            "max_drawdown_end": self.max_drawdown_end,
            "max_drawdown_recovery_steps": self.max_drawdown_recovery_steps,
            "calmar_ratio": nan_safe_float(self.calmar_ratio),
            "avg_daily_turnover": nan_safe_float(self.avg_daily_turnover),
            "total_fees": nan_safe_float(self.total_fees),
            "n_trades": self.n_trades,
            "n_closed_trades": self.n_closed_trades,
            "win_rate": nan_safe_float(self.win_rate),
            "profit_factor": nan_safe_float(self.profit_factor),
            "max_consecutive_losses": self.max_consecutive_losses,
            "total_realized_pnl": nan_safe_float(self.total_realized_pnl),
            "benchmark": (
                {k: nan_safe_float(v) for k, v in self.benchmark_metrics.items()}
                if self.benchmark_metrics is not None
                else None
            ),
            "yearly_returns": [
                {
                    "year": r["year"],
                    "return": nan_safe_float(r["return"]),
                    "max_drawdown": nan_safe_float(r["max_drawdown"]),
                    "sharpe": nan_safe_float(r["sharpe"]),
                }
                for r in self.yearly_returns
            ],
            "monthly_returns": [
                {
                    "year": r["year"],
                    "month": r["month"],
                    "return": nan_safe_float(r["return"]),
                }
                for r in self.monthly_returns
            ],
            "warnings": list(self.warnings),
        }
        return out


def analyze_backtest(
    result: BacktestResult,
    *,
    benchmark: Optional[np.ndarray] = None,
    risk_free_rate: float = 0.0,
    freq: Optional[str] = None,
    annualization_factor: Optional[float] = None,
    tz: Optional[str] = None,
) -> PerformanceMetrics:
    """
    计算回测全套绩效指标、FIFO 成交统计、基准归因与分年分月收益表。

    Args:
        result: `backtest_weights` 或 `backtest_strategy` 返回的 `BacktestResult`。
        benchmark: 可选 (T,) 基准价格序列；未传入时自动使用 `result.benchmark`。
        risk_free_rate: 年化无风险利率（默认 0.0）。
        freq: 显式数据频率标识（如 '1d'/'1w'/'1M'/'1m'/'5m'）；默认 None 时读取 `result.config['freq']`（缺省 '1d'）。
        annualization_factor: 可选显式年化因子（传入时覆盖 freq 映射）。
        tz: 分年/分月归属与日期展示时区；默认 None 时读取 `result.config['tz']`（缺省 'UTC'）。
    """
    if not isinstance(result, BacktestResult):
        raise TypeError(f"result 必须为 BacktestResult 实例，实际为 {type(result).__name__}。")
    if not np.isfinite(risk_free_rate):
        raise ValueError(f"risk_free_rate 必须为有限数，实际为 {risk_free_rate}。")

    dates = result.dates
    equity = np.asarray(result.equity_curve, dtype=np.float64)
    n_steps = int(equity.size)

    resolved_freq = freq if freq is not None else str(result.config.get("freq", "1d"))
    ann_factor = resolve_annualization_factor(resolved_freq, annualization_factor)
    resolved_tz = tz if tz is not None else str(result.config.get("tz", "UTC"))

    bench_arr = benchmark if benchmark is not None else result.benchmark
    if bench_arr is not None:
        bench_arr = np.asarray(bench_arr, dtype=np.float64)
        if bench_arr.ndim != 1 or bench_arr.shape[0] != n_steps:
            raise ValueError(
                f"benchmark 必须为长度 {n_steps} 的 1D 数组，实际形状: {bench_arr.shape}。"
            )

    start_date = ts_to_iso_str(int(dates[0]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""
    end_date = ts_to_iso_str(int(dates[-1]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""
    final_equity = float(equity[-1]) if n_steps > 0 else float(result.initial_cash)
    total_return = (
        float(final_equity / result.initial_cash - 1.0) if result.initial_cash > 0.0 else 0.0
    )

    n_periods = max(n_steps - 1, 0)
    if n_periods == 0:
        ann_return = 0.0
    elif total_return <= -1.0:
        ann_return = -1.0
    else:
        ann_return = float((1.0 + total_return) ** (ann_factor / n_periods) - 1.0)

    rets = _safe_period_returns(equity)
    rf_per_step = risk_free_rate / ann_factor
    if rets.size >= 2:
        std_r = float(np.std(rets, ddof=1))
        ann_vol = float(std_r * np.sqrt(ann_factor))
        excess_r = rets - rf_per_step
        sharpe = float(np.mean(excess_r) / std_r * np.sqrt(ann_factor)) if std_r > 0.0 else 0.0

        downside = np.minimum(excess_r, 0.0)
        down_dev = float(np.sqrt(np.mean(downside * downside)))
        if down_dev > 0.0:
            sortino = float(np.mean(excess_r) / down_dev * np.sqrt(ann_factor))
        else:
            sortino = float("inf") if float(np.mean(excess_r)) > 0.0 else 0.0
    else:
        ann_vol = 0.0
        sharpe = 0.0
        sortino = 0.0

    # matching_mode='close' 下第 0 步即可成交扣费，前接 initial_cash 确保首步回撤不遗漏
    if result.matching_mode == "close" and n_steps > 0 and equity[0] < result.initial_cash:
        eq_ext = np.concatenate((np.array([float(result.initial_cash)], dtype=np.float64), equity))
        dd_ext, max_dd, peak_ext, trough_ext, recovery_steps = compute_drawdown_series(eq_ext)
        dd_series = dd_ext[1:]
        peak_i = max(0, peak_ext - 1)
        trough_i = max(0, trough_ext - 1)
    else:
        dd_series, max_dd, peak_i, trough_i, recovery_steps = compute_drawdown_series(equity)
    mdd_start = ts_to_iso_str(int(dates[peak_i]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""
    mdd_end = ts_to_iso_str(int(dates[trough_i]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""
    calmar = float(ann_return / abs(max_dd)) if max_dd < 0.0 else 0.0

    avg_turnover = float(np.mean(result.turnover)) if result.turnover.size > 0 else 0.0

    # 若存在除权除息复权因子，按 adj_shares = shares / f、adj_price = price * f 归一化后再执行 FIFO 配对
    # （精确保持每笔成交额与双边手续费不变，避免跨拆股/分红出现股数错配与虚假盈亏）
    fifo_shares = result._trade_shares
    fifo_price = result._trade_price
    if (
        result._trade_adj_factor.size == result._trade_shares.size
        and result._trade_adj_factor.size > 0
    ):
        valid_f = np.isfinite(result._trade_adj_factor) & (result._trade_adj_factor > 0.0)
        safe_f = np.where(valid_f, result._trade_adj_factor, 1.0)
        fifo_shares = np.ascontiguousarray(result._trade_shares / safe_f, dtype=np.float64)
        fifo_price = np.ascontiguousarray(result._trade_price * safe_f, dtype=np.float64)

    (
        n_closed,
        n_wins,
        _n_losses,
        gross_profit,
        gross_loss,
        max_consec_losses,
        total_realized_pnl,
    ) = fifo_trade_stats_jit(
        result._trade_sym_idx,
        result._trade_side,
        fifo_shares,
        fifo_price,
        result._trade_fee,
        len(result.symbols),
    )

    win_rate = float(n_wins / n_closed) if n_closed > 0 else 0.0
    if gross_loss > 0.0:
        profit_factor = float(gross_profit / gross_loss)
    elif gross_profit > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    bench_metrics = (
        _compute_benchmark_attribution(
            equity, rets, bench_arr, ann_factor, risk_free_rate, total_return, ann_return
        )
        if bench_arr is not None
        else None
    )

    yearly_returns, monthly_returns = _compute_period_tables(
        dates, equity, float(result.initial_cash), ann_factor, risk_free_rate, resolved_tz
    )

    warnings_list: List[str] = []
    if result.n_trades == 0:
        warnings_list.append("回测期间无任何成交记录。")
    if n_steps < 20:
        warnings_list.append(f"样本步数较少（{n_steps} 步），年化与风险指标统计显著性不足。")
    if avg_turnover > 0.5:
        warnings_list.append(f"日均单边换手率偏高（{avg_turnover:.1%}），请核查冲击成本敏感性。")
    if max_dd < -0.05 and recovery_steps is None:
        warnings_list.append("最大回撤截至回测结束尚未修复。")
    if final_equity <= 0.0:
        warnings_list.append("期末权益 <= 0，存在破产或费用超额扣减风险。")

    return PerformanceMetrics(
        n_steps=n_steps,
        start_date=start_date,
        end_date=end_date,
        annualization_factor=ann_factor,
        initial_cash=float(result.initial_cash),
        final_equity=final_equity,
        total_return=total_return,
        annualized_return=ann_return,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        max_drawdown_start=mdd_start,
        max_drawdown_end=mdd_end,
        max_drawdown_recovery_steps=recovery_steps,
        calmar_ratio=calmar,
        avg_daily_turnover=avg_turnover,
        total_fees=float(result.total_fees),
        n_trades=result.n_trades,
        n_closed_trades=int(n_closed),
        win_rate=win_rate,
        profit_factor=profit_factor,
        max_consecutive_losses=int(max_consec_losses),
        total_realized_pnl=float(total_realized_pnl),
        drawdown_series=dd_series,
        benchmark_series=bench_arr,
        benchmark_metrics=bench_metrics,
        yearly_returns=yearly_returns,
        monthly_returns=monthly_returns,
        warnings=warnings_list,
        tz=resolved_tz,
    )
