"""
回测绩效容器与主评估入口 (cq.engine.metrics.core)
"""

from dataclasses import dataclass, field, fields as dataclass_fields
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import polars as pl

from cq.engine.config import ReportConfig
from cq.engine.result import BacktestResult, compute_exposure_curve
from cq.engine.metrics.attribution import (
    _compute_benchmark_attribution,
    _compute_exit_timing,
    _compute_max_underwater_steps,
    _compute_mfe_efficiency,
    _compute_period_tables,
    _compute_symbol_attribution,
    _compute_top_drawdowns,
    _safe_period_returns,
    compute_drawdown_series,
)
from cq.engine.metrics.fifo import fifo_trade_stats_jit
from cq.engine.panel_ops import _readonly_array_view, sanitize_json_value
from cq.engine.time_utils import (
    resolve_annualization_factor,
    ts_array_to_iso_series,
    ts_to_iso_str,
    validate_tz,
)

# to_dict 跳过的非标量序列字段与重命名映射
_TO_DICT_SKIP = frozenset({"drawdown_series", "benchmark_series"})
_TO_DICT_RENAME = {"benchmark_metrics": "benchmark"}


@dataclass
class PerformanceMetrics:
    """结构化回测绩效指标容器（含惰性 round_trips 明细表与公开回合数组视图）"""

    n_steps: int
    start_date: str
    end_date: str
    annualization_factor: float
    initial_cash: float
    final_equity: float
    total_return: float
    annualized_return: float
    annualized_volatility: float
    downside_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    daily_var_95: float
    daily_cvar_95: float
    max_drawdown: float
    max_drawdown_start: str
    max_drawdown_end: str
    max_drawdown_recovery_steps: Optional[int]
    max_underwater_steps: int
    calmar_ratio: float
    daily_win_rate: float
    monthly_win_rate: float
    best_step_return: float
    worst_step_return: float
    avg_exposure: float
    max_exposure: float
    avg_daily_turnover: float
    annualized_turnover: float
    total_fees: float
    fee_to_gross_profit: float
    avg_fee_per_trade: float
    n_trades: int
    n_closed_trades: int
    n_wins: int
    n_losses: int
    n_breakeven: int
    win_rate: float
    profit_factor: float
    payoff_ratio: float
    avg_trade_return: float
    median_trade_return: float
    avg_win_return: float
    avg_loss_return: float
    avg_holding_steps: float
    avg_win_holding_steps: float
    avg_loss_holding_steps: float
    max_consecutive_wins: int
    max_consecutive_losses: int
    total_realized_pnl: float
    unrealized_pnl: float
    avg_trade_efficiency: Optional[float] = None
    median_trade_efficiency: Optional[float] = None
    exit_timing: Optional[Dict[str, Any]] = None
    symbol_attribution: List[Dict[str, Any]] = field(default_factory=list)
    drawdown_series: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    benchmark_series: Optional[np.ndarray] = field(default=None, repr=False)
    benchmark_metrics: Optional[Dict[str, Any]] = None
    yearly_returns: List[Dict[str, Any]] = field(default_factory=list)
    monthly_returns: List[Dict[str, Any]] = field(default_factory=list)
    top_drawdowns: List[Dict[str, Any]] = field(default_factory=list)
    execution_stats: Dict[str, int] = field(default_factory=dict)
    avg_holding_count: float = 0.0
    avg_top5_weight: float = 0.0
    warnings: List[str] = field(default_factory=list)
    tz: str = "UTC"
    config: Dict[str, Any] = field(default_factory=dict)

    # 紧凑平仓回合数组（供 .round_trips / 只读公开属性复用）
    _dates: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    _symbols: Tuple[str, ...] = field(default_factory=tuple, repr=False)
    _rt_sym: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32), repr=False)
    _rt_entry_step: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64), repr=False
    )
    _rt_exit_step: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64), repr=False
    )
    _rt_shares: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_entry_price: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_exit_price: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_fee: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_pnl: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_ret: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_mae: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_mfe: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _rt_mfe_eff: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _round_trips_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)

    @property
    def round_trip_returns(self) -> np.ndarray:
        """每笔平仓回合的收益率 1D 数组（只读视图，供可视化与分析层零私域访问）"""
        return _readonly_array_view(self._rt_ret)

    @property
    def round_trip_holding_steps(self) -> np.ndarray:
        """每笔平仓回合的持仓步数 1D 数组"""
        if self._rt_exit_step.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.maximum(self._rt_exit_step - self._rt_entry_step, 0).astype(np.float64)

    @property
    def round_trip_mae(self) -> np.ndarray:
        """每笔平仓回合的最大不利偏移 (MAE) 1D 只读视图"""
        return _readonly_array_view(self._rt_mae)

    @property
    def round_trip_mfe(self) -> np.ndarray:
        """每笔平仓回合的最大有利偏移 (MFE) 1D 只读视图"""
        return _readonly_array_view(self._rt_mfe)

    @property
    def round_trips(self) -> pl.DataFrame:
        """按需构建并缓存 FIFO 开平仓配对回合明细表（严格满足 height == n_closed_trades）"""
        if self._round_trips_df is None:
            if self._rt_sym.size == 0:
                self._round_trips_df = pl.DataFrame(
                    schema={
                        "symbol": pl.String,
                        "entry_step": pl.Int64,
                        "exit_step": pl.Int64,
                        "entry_timestamp": pl.Int64,
                        "entry_datetime": pl.String,
                        "exit_timestamp": pl.Int64,
                        "exit_datetime": pl.String,
                        "shares": pl.Float64,
                        "entry_price": pl.Float64,
                        "exit_price": pl.Float64,
                        "holding_steps": pl.Int64,
                        "fee": pl.Float64,
                        "pnl": pl.Float64,
                        "return_pct": pl.Float64,
                        "mae": pl.Float64,
                        "mfe": pl.Float64,
                        "mfe_efficiency": pl.Float64,
                    }
                )
            else:
                sym_arr = np.array(self._symbols, dtype=object)
                entry_ts = self._dates[self._rt_entry_step]
                exit_ts = self._dates[self._rt_exit_step]
                holding = np.maximum(self._rt_exit_step - self._rt_entry_step, 0)
                n_rt = int(self._rt_sym.size)
                mae_col = (
                    self._rt_mae if self._rt_mae.size == n_rt else np.full(n_rt, np.nan, dtype=np.float64)
                )
                mfe_col = (
                    self._rt_mfe if self._rt_mfe.size == n_rt else np.full(n_rt, np.nan, dtype=np.float64)
                )
                eff_col = (
                    self._rt_mfe_eff
                    if self._rt_mfe_eff.size == n_rt
                    else np.full(n_rt, np.nan, dtype=np.float64)
                )
                self._round_trips_df = pl.DataFrame(
                    {
                        "symbol": sym_arr[self._rt_sym].tolist(),
                        "entry_step": self._rt_entry_step,
                        "exit_step": self._rt_exit_step,
                        "entry_timestamp": entry_ts,
                        "entry_datetime": ts_array_to_iso_series(
                            entry_ts, tz=self.tz, name="entry_datetime"
                        ),
                        "exit_timestamp": exit_ts,
                        "exit_datetime": ts_array_to_iso_series(
                            exit_ts, tz=self.tz, name="exit_datetime"
                        ),
                        "shares": self._rt_shares,
                        "entry_price": self._rt_entry_price,
                        "exit_price": self._rt_exit_price,
                        "holding_steps": holding,
                        "fee": self._rt_fee,
                        "pnl": self._rt_pnl,
                        "return_pct": self._rt_ret,
                        "mae": mae_col,
                        "mfe": mfe_col,
                        "mfe_efficiency": eff_col,
                    }
                )
        return self._round_trips_df

    def to_dict(self) -> Dict[str, Any]:
        """导出严格 JSON 安全的扁平字典（所有 NaN/Inf 转为 None）"""
        out: Dict[str, Any] = {}
        for f in dataclass_fields(self):
            if f.name.startswith("_") or f.name in _TO_DICT_SKIP:
                continue
            key = _TO_DICT_RENAME.get(f.name, f.name)
            out[key] = sanitize_json_value(getattr(self, f.name))
        return out


def _resolve_metrics_params(
    result: BacktestResult,
    config: Optional[ReportConfig],
    risk_free_rate: Optional[float],
    benchmark: Optional[np.ndarray],
) -> Tuple[float, str, float, str, Optional[np.ndarray]]:
    """统一校验并解析 analyze_backtest 参数（freq / tz 严格以 BacktestResult.config 为 SSOT）"""
    if not isinstance(result, BacktestResult):
        raise TypeError(f"result 必须为 BacktestResult 实例，实际为 {type(result).__name__}。")
    if config is not None and not isinstance(config, ReportConfig):
        raise TypeError(f"config 必须为 ReportConfig 实例或 None，实际为 {type(config).__name__}。")

    eff_rf = (
        float(risk_free_rate)
        if risk_free_rate is not None
        else (float(config.risk_free_rate) if config is not None else 0.0)
    )
    if not np.isfinite(eff_rf):
        raise ValueError(f"risk_free_rate 必须为有限数值，实际为 {eff_rf!r}。")
    resolved_freq = str(result.config.get("freq") or "1d")
    ann_factor = resolve_annualization_factor(resolved_freq)
    resolved_tz = str(result.config.get("tz") or "UTC")
    validate_tz(resolved_tz)

    n_steps = int(result.equity_curve.size)
    bench_arr = benchmark if benchmark is not None else result.benchmark
    if bench_arr is not None:
        bench_arr = np.asarray(bench_arr, dtype=np.float64)
        if bench_arr.ndim != 1 or bench_arr.shape[0] != n_steps:
            raise ValueError(
                f"benchmark 必须为长度 {n_steps} 的 1D 数组，实际形状: {bench_arr.shape}。"
            )
    return eff_rf, resolved_freq, ann_factor, resolved_tz, bench_arr


def _compute_return_and_risk(
    equity: np.ndarray,
    initial_cash: float,
    matching_mode: str,
    ann_factor: float,
    eff_rf: float,
) -> Dict[str, Any]:
    """计算净值收益、波动率、夏普/索提诺、尾部 VaR/CVaR 与回撤元信息"""
    n_steps = int(equity.size)
    final_equity = float(equity[-1]) if n_steps > 0 else float(initial_cash)
    total_return = float(final_equity / initial_cash - 1.0) if initial_cash > 0.0 else 0.0
    n_periods = max(n_steps - 1, 0)
    if n_periods == 0:
        ann_return = 0.0
    elif total_return <= -1.0:
        ann_return = -1.0
    else:
        ann_return = float((1.0 + total_return) ** (ann_factor / n_periods) - 1.0)

    rets = _safe_period_returns(equity)
    rf_per_step = eff_rf / ann_factor
    if rets.size >= 2:
        std_r = float(np.std(rets, ddof=1))
        ann_vol = float(std_r * np.sqrt(ann_factor))
        excess_r = rets - rf_per_step
        sharpe = float(np.mean(excess_r) / std_r * np.sqrt(ann_factor)) if std_r > 0.0 else 0.0
        downside = np.minimum(excess_r, 0.0)
        down_dev = float(np.sqrt(np.mean(downside * downside)))
        downside_vol = float(down_dev * np.sqrt(ann_factor))
        sortino = (
            float(np.mean(excess_r) / down_dev * np.sqrt(ann_factor))
            if down_dev > 0.0
            else (float("inf") if float(np.mean(excess_r)) > 0.0 else 0.0)
        )
        daily_var_95 = float(np.percentile(rets, 5.0))
        tail = rets[rets <= daily_var_95]
        daily_cvar_95 = float(np.mean(tail)) if tail.size > 0 else daily_var_95
    else:
        ann_vol = downside_vol = sharpe = sortino = daily_var_95 = daily_cvar_95 = 0.0

    # matching_mode='close' 下第 0 步即可成交扣费，前接 initial_cash 确保首步回撤不遗漏
    if matching_mode == "close" and n_steps > 0 and equity[0] < initial_cash:
        eq_ext = np.concatenate((np.array([float(initial_cash)], dtype=np.float64), equity))
        dd_ext, max_dd, peak_ext, trough_ext, recovery_steps = compute_drawdown_series(eq_ext)
        dd_series = dd_ext[1:]
        peak_i = max(0, peak_ext - 1)
        trough_i = max(0, trough_ext - 1)
    else:
        dd_series, max_dd, peak_i, trough_i, recovery_steps = compute_drawdown_series(equity)

    return {
        "final_equity": final_equity,
        "total_return": total_return,
        "ann_return": ann_return,
        "rets": rets,
        "ann_vol": ann_vol,
        "downside_vol": downside_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "daily_var_95": daily_var_95,
        "daily_cvar_95": daily_cvar_95,
        "daily_win_rate": float(np.mean(rets > 0.0)) if rets.size > 0 else 0.0,
        "best_step_return": float(np.max(rets)) if rets.size > 0 else 0.0,
        "worst_step_return": float(np.min(rets)) if rets.size > 0 else 0.0,
        "dd_series": dd_series,
        "max_dd": max_dd,
        "peak_i": peak_i,
        "trough_i": trough_i,
        "recovery_steps": recovery_steps,
        "max_underwater_steps": _compute_max_underwater_steps(dd_series),
        "calmar": float(ann_return / abs(max_dd)) if max_dd < 0.0 else 0.0,
    }


def _compute_fifo_and_trade_stats(result: BacktestResult) -> Dict[str, Any]:
    """执行除权归一化后的 Numba FIFO 配对，并聚合平仓回合统计"""
    (
        t_steps,
        t_sym_idx,
        t_side,
        t_shares,
        t_price,
        t_fee,
        t_adj_factor,
    ) = result.trade_arrays()
    fifo_shares = t_shares
    fifo_price = t_price
    if t_adj_factor.size == t_shares.size and t_adj_factor.size > 0:
        valid_f = np.isfinite(t_adj_factor) & (t_adj_factor > 0.0)
        if not np.all(valid_f):
            bad_idx = int(np.flatnonzero(~valid_f)[0])
            raise ValueError(
                f"成交明细 adj_factor 包含非有限或非正值，禁止静默回退为 1.0 "
                f"(首条异常索引={bad_idx}, value={t_adj_factor[bad_idx]!r})。"
            )
        fifo_shares = np.ascontiguousarray(t_shares / t_adj_factor, dtype=np.float64)
        fifo_price = np.ascontiguousarray(t_price * t_adj_factor, dtype=np.float64)

    (
        n_closed,
        n_wins,
        n_losses,
        n_breakeven,
        gross_profit,
        gross_loss,
        max_consec_wins,
        max_consec_losses,
        total_realized_pnl,
        rt_sym,
        rt_entry_step,
        rt_exit_step,
        rt_shares,
        rt_entry_price,
        rt_exit_price,
        rt_fee,
        rt_pnl,
        rt_ret,
    ) = fifo_trade_stats_jit(
        t_steps,
        t_sym_idx,
        t_side,
        fifo_shares,
        fifo_price,
        t_fee,
        len(result.symbols),
    )

    win_rate = float(n_wins / n_closed) if n_closed > 0 else 0.0
    profit_factor = (
        float(gross_profit / gross_loss)
        if gross_loss > 0.0
        else (float("inf") if gross_profit > 0.0 else 0.0)
    )
    if n_closed > 0:
        avg_trade_return = float(np.mean(rt_ret))
        median_trade_return = float(np.median(rt_ret))
        win_mask = rt_pnl > 0.0
        loss_mask = rt_pnl < 0.0
        avg_win_return = float(np.mean(rt_ret[win_mask])) if np.any(win_mask) else 0.0
        avg_loss_return = float(np.mean(rt_ret[loss_mask])) if np.any(loss_mask) else 0.0
        payoff_ratio = (
            float(avg_win_return / abs(avg_loss_return))
            if avg_loss_return < 0.0
            else (float("inf") if avg_win_return > 0.0 else 0.0)
        )
        holding = np.maximum(rt_exit_step - rt_entry_step, 0).astype(np.float64)
        avg_holding_steps = float(np.mean(holding))
        avg_win_holding_steps = float(np.mean(holding[win_mask])) if np.any(win_mask) else 0.0
        avg_loss_holding_steps = float(np.mean(holding[loss_mask])) if np.any(loss_mask) else 0.0
    else:
        avg_trade_return = median_trade_return = avg_win_return = avg_loss_return = 0.0
        payoff_ratio = avg_holding_steps = avg_win_holding_steps = avg_loss_holding_steps = 0.0

    fee_to_gross_profit = (
        float(result.total_fees / gross_profit)
        if gross_profit > 0.0
        else (float("inf") if result.total_fees > 0.0 else 0.0)
    )
    return {
        "n_closed": int(n_closed),
        "n_wins": int(n_wins),
        "n_losses": int(n_losses),
        "n_breakeven": int(n_breakeven),
        "max_consec_wins": int(max_consec_wins),
        "max_consec_losses": int(max_consec_losses),
        "total_realized_pnl": float(total_realized_pnl),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "avg_trade_return": avg_trade_return,
        "median_trade_return": median_trade_return,
        "avg_win_return": avg_win_return,
        "avg_loss_return": avg_loss_return,
        "avg_holding_steps": avg_holding_steps,
        "avg_win_holding_steps": avg_win_holding_steps,
        "avg_loss_holding_steps": avg_loss_holding_steps,
        "fee_to_gross_profit": fee_to_gross_profit,
        "rt_sym": rt_sym,
        "rt_entry_step": rt_entry_step,
        "rt_exit_step": rt_exit_step,
        "rt_shares": rt_shares,
        "rt_entry_price": rt_entry_price,
        "rt_exit_price": rt_exit_price,
        "rt_fee": rt_fee,
        "rt_pnl": rt_pnl,
        "rt_ret": rt_ret,
    }


def _build_backtest_warnings(
    *,
    n_trades: int,
    n_steps: int,
    avg_turnover: float,
    max_dd: float,
    recovery_steps: Optional[int],
    final_equity: float,
    fee_to_gross_profit: float,
    avg_exposure: float,
) -> List[str]:
    """根据回测关键风险与摩擦指标生成自动诊断告警"""
    warnings: List[str] = []
    if n_trades == 0:
        warnings.append("回测期间无任何成交记录。")
    if n_steps < 20:
        warnings.append(f"样本步数较少（{n_steps} 步），年化与风险指标统计显著性不足。")
    if avg_turnover > 0.5:
        warnings.append(f"日均单边换手率偏高（{avg_turnover:.1%}），请核查冲击成本敏感性。")
    if max_dd < -0.05 and recovery_steps is None:
        warnings.append("最大回撤截至回测结束尚未修复。")
    if final_equity <= 0.0:
        warnings.append("期末权益 <= 0，存在破产或费用超额扣减风险。")
    if fee_to_gross_profit > 0.3:
        if np.isfinite(fee_to_gross_profit):
            warnings.append(
                f"交易费用占毛利比重过高（{fee_to_gross_profit:.1%}），摩擦成本严重侵蚀收益。"
            )
        else:
            warnings.append("产生交易费用但无正毛利，摩擦成本完全侵蚀收益。")
    if n_trades > 0 and avg_exposure < 0.2:
        warnings.append(f"平均资金使用率偏低（{avg_exposure:.1%}），存在显著资金闲置。")
    return warnings


def analyze_backtest(
    result: BacktestResult,
    *,
    config: Optional[ReportConfig] = None,
    risk_free_rate: Optional[float] = None,
    benchmark: Optional[np.ndarray] = None,
) -> PerformanceMetrics:
    """
    计算回测全套绩效指标、FIFO 回合统计、MFE/Exit Timing、标的归因、基准归因与分年分月收益表。

    `freq` / `tz` 严格继承 `result.config`；`risk_free_rate` 优先取显式参数，否则取 `config.risk_free_rate`。
    """
    eff_rf, resolved_freq, ann_factor, resolved_tz, bench_arr = _resolve_metrics_params(
        result, config, risk_free_rate, benchmark
    )

    dates = result.dates
    equity = np.asarray(result.equity_curve, dtype=np.float64)
    cash = np.asarray(result.cash_curve, dtype=np.float64)
    n_steps = int(equity.size)

    start_date = ts_to_iso_str(int(dates[0]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""
    end_date = ts_to_iso_str(int(dates[-1]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""

    rr = _compute_return_and_risk(
        equity, float(result.initial_cash), result.matching_mode, ann_factor, eff_rf
    )
    mdd_start = (
        ts_to_iso_str(int(dates[rr["peak_i"]]), "%Y-%m-%d", tz=resolved_tz) if n_steps > 0 else ""
    )
    mdd_end = (
        ts_to_iso_str(int(dates[rr["trough_i"]]), "%Y-%m-%d", tz=resolved_tz)
        if n_steps > 0
        else ""
    )

    if n_steps > 0:
        exp_arr = compute_exposure_curve(equity, cash)
        avg_exposure, max_exposure = float(np.mean(exp_arr)), float(np.max(exp_arr))
    else:
        avg_exposure = max_exposure = 0.0

    avg_turnover = float(np.mean(result.turnover)) if result.turnover.size > 0 else 0.0
    ts_stats = _compute_fifo_and_trade_stats(result)
    n_closed = ts_stats["n_closed"]

    adj_high, adj_low, adj_close = result.adj_price_refs()
    if adj_high is not None and n_closed > 0:
        avg_eff, med_eff, rt_mae, rt_mfe, rt_mfe_eff = _compute_mfe_efficiency(
            adj_high,
            ts_stats["rt_sym"],
            ts_stats["rt_entry_step"],
            ts_stats["rt_exit_step"],
            ts_stats["rt_entry_price"],
            ts_stats["rt_exit_price"],
            matching_mode=result.matching_mode,
            adj_low=adj_low,
        )
    else:
        avg_eff = med_eff = None
        rt_mae = np.full(n_closed, np.nan, dtype=np.float64)
        rt_mfe = np.full(n_closed, np.nan, dtype=np.float64)
        rt_mfe_eff = np.full(n_closed, np.nan, dtype=np.float64)
    exit_timing = (
        _compute_exit_timing(
            adj_close,
            ts_stats["rt_sym"],
            ts_stats["rt_exit_step"],
            ts_stats["rt_exit_price"],
            10,
        )
        if (adj_close is not None and n_closed > 0)
        else None
    )
    symbol_attribution = (
        _compute_symbol_attribution(
            result.symbols, ts_stats["rt_sym"], ts_stats["rt_pnl"], ts_stats["rt_fee"]
        )
        if n_closed > 0
        else []
    )
    bench_metrics = (
        _compute_benchmark_attribution(
            equity, rr["rets"], bench_arr, ann_factor, eff_rf, rr["total_return"], rr["ann_return"]
        )
        if bench_arr is not None
        else None
    )
    yearly_returns, monthly_returns = _compute_period_tables(
        dates, equity, float(result.initial_cash), ann_factor, eff_rf, resolved_tz
    )
    monthly_win_rate = (
        float(np.mean([r["return"] > 0.0 for r in monthly_returns])) if monthly_returns else 0.0
    )

    warnings_list = _build_backtest_warnings(
        n_trades=result.n_trades,
        n_steps=n_steps,
        avg_turnover=avg_turnover,
        max_dd=rr["max_dd"],
        recovery_steps=rr["recovery_steps"],
        final_equity=rr["final_equity"],
        fee_to_gross_profit=ts_stats["fee_to_gross_profit"],
        avg_exposure=avg_exposure,
    )

    merged_config: Dict[str, Any] = {
        **result.config,
        "risk_free_rate": eff_rf,
        "freq": resolved_freq,
        "annualization_factor": ann_factor,
        "tz": resolved_tz,
    }

    return PerformanceMetrics(
        n_steps=n_steps,
        start_date=start_date,
        end_date=end_date,
        annualization_factor=ann_factor,
        initial_cash=float(result.initial_cash),
        final_equity=rr["final_equity"],
        total_return=rr["total_return"],
        annualized_return=rr["ann_return"],
        annualized_volatility=rr["ann_vol"],
        downside_volatility=rr["downside_vol"],
        sharpe_ratio=rr["sharpe"],
        sortino_ratio=rr["sortino"],
        daily_var_95=rr["daily_var_95"],
        daily_cvar_95=rr["daily_cvar_95"],
        max_drawdown=rr["max_dd"],
        max_drawdown_start=mdd_start,
        max_drawdown_end=mdd_end,
        max_drawdown_recovery_steps=rr["recovery_steps"],
        max_underwater_steps=rr["max_underwater_steps"],
        calmar_ratio=rr["calmar"],
        daily_win_rate=rr["daily_win_rate"],
        monthly_win_rate=monthly_win_rate,
        best_step_return=rr["best_step_return"],
        worst_step_return=rr["worst_step_return"],
        avg_exposure=avg_exposure,
        max_exposure=max_exposure,
        avg_daily_turnover=avg_turnover,
        annualized_turnover=float(avg_turnover * ann_factor),
        total_fees=float(result.total_fees),
        fee_to_gross_profit=ts_stats["fee_to_gross_profit"],
        avg_fee_per_trade=float(result.total_fees / result.n_trades) if result.n_trades > 0 else 0.0,
        n_trades=result.n_trades,
        n_closed_trades=n_closed,
        n_wins=ts_stats["n_wins"],
        n_losses=ts_stats["n_losses"],
        n_breakeven=ts_stats["n_breakeven"],
        win_rate=ts_stats["win_rate"],
        profit_factor=ts_stats["profit_factor"],
        payoff_ratio=ts_stats["payoff_ratio"],
        avg_trade_return=ts_stats["avg_trade_return"],
        median_trade_return=ts_stats["median_trade_return"],
        avg_win_return=ts_stats["avg_win_return"],
        avg_loss_return=ts_stats["avg_loss_return"],
        avg_holding_steps=ts_stats["avg_holding_steps"],
        avg_win_holding_steps=ts_stats["avg_win_holding_steps"],
        avg_loss_holding_steps=ts_stats["avg_loss_holding_steps"],
        max_consecutive_wins=ts_stats["max_consec_wins"],
        max_consecutive_losses=ts_stats["max_consec_losses"],
        total_realized_pnl=ts_stats["total_realized_pnl"],
        unrealized_pnl=float(
            (rr["final_equity"] - float(result.initial_cash)) - ts_stats["total_realized_pnl"]
        ),
        avg_trade_efficiency=avg_eff,
        median_trade_efficiency=med_eff,
        exit_timing=exit_timing,
        symbol_attribution=symbol_attribution,
        drawdown_series=rr["dd_series"],
        benchmark_series=bench_arr,
        benchmark_metrics=bench_metrics,
        yearly_returns=yearly_returns,
        monthly_returns=monthly_returns,
        top_drawdowns=_compute_top_drawdowns(dates, rr["dd_series"], resolved_tz, top_k=5),
        execution_stats=dict(result.execution_stats) if result.execution_stats else {},
        avg_holding_count=(
            float(np.mean(result.holding_counts))
            if (n_steps > 0 and result.holding_counts.size == n_steps)
            else 0.0
        ),
        avg_top5_weight=(
            float(np.mean(result.top5_weight))
            if (n_steps > 0 and result.top5_weight.size == n_steps)
            else 0.0
        ),
        warnings=warnings_list,
        tz=resolved_tz,
        config=merged_config,
        _dates=dates,
        _symbols=result.symbols,
        _rt_sym=ts_stats["rt_sym"],
        _rt_entry_step=ts_stats["rt_entry_step"],
        _rt_exit_step=ts_stats["rt_exit_step"],
        _rt_shares=ts_stats["rt_shares"],
        _rt_entry_price=ts_stats["rt_entry_price"],
        _rt_exit_price=ts_stats["rt_exit_price"],
        _rt_fee=ts_stats["rt_fee"],
        _rt_pnl=ts_stats["rt_pnl"],
        _rt_ret=ts_stats["rt_ret"],
        _rt_mae=rt_mae,
        _rt_mfe=rt_mfe,
        _rt_mfe_eff=rt_mfe_eff,
    )
