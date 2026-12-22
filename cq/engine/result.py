"""
回测结果容器 (cq.engine.result)

为 `backtest_weights` 与 `backtest_strategy` 提供统一结果模型，底层以紧凑 NumPy 数组存储成交，
对外暴露惰性 Polars 明细表（`.trades` / `.equity_frame` / `.positions`）与只读数组视图。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple
import numpy as np
import polars as pl

from cq.engine.time_utils import ts_array_to_iso_series


def compute_exposure_curve(equity: np.ndarray, cash: np.ndarray) -> np.ndarray:
    """计算逐 Bar 资金仓位占比（clip 至 [0, 1]，非正净值处为 0.0，全仓 DRY SSOT）"""
    if equity.size == 0:
        return np.empty(0, dtype=np.float64)
    safe_eq = np.where(equity > 0.0, equity, 1.0)
    return np.where(equity > 0.0, np.clip(1.0 - cash / safe_eq, 0.0, 1.0), 0.0)


def compute_cum_fees(
    n_steps: int,
    trade_steps: np.ndarray,
    trade_fees: np.ndarray,
) -> np.ndarray:
    """按步汇总并累加逐笔交易手续费（全仓 DRY SSOT）"""
    bar_fees = np.zeros(n_steps, dtype=np.float64)
    if n_steps > 0 and trade_steps.size > 0:
        valid_t = (trade_steps >= 0) & (trade_steps < n_steps)
        np.add.at(bar_fees, trade_steps[valid_t], trade_fees[valid_t])
    return np.cumsum(bar_fees)


def _readonly_view(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


@dataclass
class BacktestResult:
    """
    回测结果容器（供 `backtest_weights` 与 `backtest_strategy` 统一返回）

    底层交易明细以紧凑 NumPy 数组存储，供绩效与 FIFO 统计零拷贝读取；
    首次访问 `.trades` / `.equity_frame` / `.positions` 时按需构建并缓存 Polars DataFrame。
    """

    dates: np.ndarray
    symbols: Tuple[str, ...]
    equity_curve: np.ndarray
    cash_curve: np.ndarray
    turnover: np.ndarray
    total_fees: float
    initial_cash: float
    matching_mode: Literal["open", "close"]
    positions_history: Optional[np.ndarray] = None
    benchmark: Optional[np.ndarray] = None
    config: Dict[str, Any] = field(default_factory=dict)
    holding_counts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    top5_weight: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    execution_stats: Dict[str, int] = field(default_factory=dict)

    # 紧凑成交明细数组（供内部只读视图与 FIFO 统计零拷贝读取）
    _trade_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    _trade_sym_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32), repr=False)
    _trade_side: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8), repr=False)
    _trade_shares: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), repr=False)
    _trade_price: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), repr=False)
    _trade_fee: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), repr=False)
    _trade_adj_factor: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    # 零拷贝只读后复权与原始前向填充行情引用（供 MFE/MAE/ExitTiming 与 .positions 市值计算）
    _adj_high: Optional[np.ndarray] = field(default=None, repr=False)
    _adj_low: Optional[np.ndarray] = field(default=None, repr=False)
    _adj_close: Optional[np.ndarray] = field(default=None, repr=False)
    _ffill_close: Optional[np.ndarray] = field(default=None, repr=False)
    _trades_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)
    _equity_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)
    _positions_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)

    @property
    def n_trades(self) -> int:
        return int(self._trade_steps.size)

    @property
    def total_return(self) -> float:
        if self.equity_curve.size == 0 or self.initial_cash <= 0.0:
            return 0.0
        return float(self.equity_curve[-1] / self.initial_cash - 1.0)

    @property
    def trade_steps(self) -> np.ndarray:
        """每笔成交对应的步数索引（只读视图）"""
        return _readonly_view(self._trade_steps)

    @property
    def trade_fees(self) -> np.ndarray:
        """每笔成交产生的交易费用（只读视图）"""
        return _readonly_view(self._trade_fee)

    def trade_arrays(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回成交底层紧凑数组只读元组 (steps, sym_idx, side, shares, price, fee, adj_factor)"""
        return (
            _readonly_view(self._trade_steps),
            _readonly_view(self._trade_sym_idx),
            _readonly_view(self._trade_side),
            _readonly_view(self._trade_shares),
            _readonly_view(self._trade_price),
            _readonly_view(self._trade_fee),
            _readonly_view(self._trade_adj_factor),
        )

    def adj_price_refs(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """返回后复权高/低/收盘价矩阵只读引用 (adj_high, adj_low, adj_close)，供 MAE/MFE/ExitTiming 使用"""
        return self._adj_high, self._adj_low, self._adj_close

    @property
    def trades(self) -> pl.DataFrame:
        """按需构建并缓存 Polars 成交明细表（含 UTC 毫秒 timestamp 与时区可读 datetime）"""
        if self._trades_df is None:
            tz = str(self.config.get("tz") or "UTC")
            if self._trade_steps.size == 0:
                self._trades_df = pl.DataFrame(
                    schema={
                        "step": pl.Int64,
                        "timestamp": pl.Int64,
                        "datetime": pl.String,
                        "symbol": pl.String,
                        "side": pl.Int8,
                        "shares": pl.Float64,
                        "price": pl.Float64,
                        "fee": pl.Float64,
                        "value": pl.Float64,
                        "adj_factor": pl.Float64,
                    }
                )
            else:
                sym_arr = np.array(self.symbols, dtype=object)
                ts = self.dates[self._trade_steps]
                n_t = int(self._trade_steps.size)
                adj_col = (
                    self._trade_adj_factor
                    if self._trade_adj_factor.size == n_t
                    else np.ones(n_t, dtype=np.float64)
                )
                self._trades_df = pl.DataFrame(
                    {
                        "step": self._trade_steps,
                        "timestamp": ts,
                        "datetime": ts_array_to_iso_series(ts, tz=tz),
                        "symbol": sym_arr[self._trade_sym_idx].tolist(),
                        "side": self._trade_side,
                        "shares": self._trade_shares,
                        "price": self._trade_price,
                        "fee": self._trade_fee,
                        "value": self._trade_shares * self._trade_price,
                        "adj_factor": adj_col,
                    }
                )
        return self._trades_df

    @property
    def equity_frame(self) -> pl.DataFrame:
        """按需构建并缓存逐 Bar 净值/现金/仓位/换手/基准明细表"""
        if self._equity_df is None:
            tz = str(self.config.get("tz") or "UTC")
            n = int(self.equity_curve.size)
            if n == 0:
                self._equity_df = pl.DataFrame(
                    schema={
                        "step": pl.Int64,
                        "timestamp": pl.Int64,
                        "datetime": pl.String,
                        "equity": pl.Float64,
                        "cash": pl.Float64,
                        "exposure": pl.Float64,
                        "turnover": pl.Float64,
                        "holding_count": pl.Int32,
                        "top5_weight": pl.Float64,
                        "cum_fees": pl.Float64,
                        "gross_nav": pl.Float64,
                        "benchmark": pl.Float64,
                    }
                )
            else:
                eq = np.asarray(self.equity_curve, dtype=np.float64)
                cash = np.asarray(self.cash_curve, dtype=np.float64)
                exposure = compute_exposure_curve(eq, cash)
                cum_fees = compute_cum_fees(n, self._trade_steps, self._trade_fee)
                gross_nav = (
                    (eq + cum_fees) / float(self.initial_cash)
                    if self.initial_cash > 0.0
                    else np.full(n, np.nan, dtype=np.float64)
                )
                if self.benchmark is not None and self.benchmark.size == n:
                    bench_col: Any = np.asarray(self.benchmark, dtype=np.float64)
                else:
                    bench_col = pl.Series("benchmark", [None] * n, dtype=pl.Float64)
                h_cnt = (
                    np.asarray(self.holding_counts, dtype=np.int32)
                    if self.holding_counts.size == n
                    else np.zeros(n, dtype=np.int32)
                )
                t5_w = (
                    np.asarray(self.top5_weight, dtype=np.float64)
                    if self.top5_weight.size == n
                    else np.zeros(n, dtype=np.float64)
                )
                ts = self.dates[:n]
                self._equity_df = pl.DataFrame(
                    {
                        "step": np.arange(n, dtype=np.int64),
                        "timestamp": ts,
                        "datetime": ts_array_to_iso_series(ts, tz=tz),
                        "equity": eq,
                        "cash": cash,
                        "exposure": exposure,
                        "turnover": np.asarray(self.turnover, dtype=np.float64),
                        "holding_count": h_cnt,
                        "top5_weight": t5_w,
                        "cum_fees": cum_fees,
                        "gross_nav": gross_nav,
                        "benchmark": bench_col,
                    }
                )
        return self._equity_df

    @property
    def positions(self) -> pl.DataFrame:
        """
        按需构建并缓存每日非零持仓明细长表。
        列严格对齐 `cq.data` 标准契约：`step, timestamp, datetime, symbol, shares, close, market_value, weight`。
        """
        if self._positions_df is None:
            tz = str(self.config.get("tz") or "UTC")
            empty_schema = {
                "step": pl.Int64,
                "timestamp": pl.Int64,
                "datetime": pl.String,
                "symbol": pl.String,
                "shares": pl.Float64,
                "close": pl.Float64,
                "market_value": pl.Float64,
                "weight": pl.Float64,
            }
            if self.positions_history is None or self.positions_history.size == 0:
                self._positions_df = pl.DataFrame(schema=empty_schema)
            else:
                t_idx, s_idx = np.nonzero(self.positions_history > 0.0)
                if t_idx.size == 0:
                    self._positions_df = pl.DataFrame(schema=empty_schema)
                else:
                    dt_per_step = ts_array_to_iso_series(self.dates, tz=tz).to_numpy()
                    sym_arr = np.asarray(self.symbols, dtype=object)
                    sh = self.positions_history[t_idx, s_idx]
                    if (
                        self._ffill_close is not None
                        and self._ffill_close.shape == self.positions_history.shape
                    ):
                        px = self._ffill_close[t_idx, s_idx]
                    else:
                        px = np.full(t_idx.size, np.nan, dtype=np.float64)
                    mv = sh * px
                    eq_at_t = self.equity_curve[t_idx]
                    valid_eq = np.isfinite(eq_at_t) & (eq_at_t > 0.0) & np.isfinite(mv)
                    wt = np.where(valid_eq, mv / np.where(valid_eq, eq_at_t, 1.0), np.nan)
                    self._positions_df = pl.DataFrame(
                        {
                            "step": t_idx.astype(np.int64, copy=False),
                            "timestamp": self.dates[t_idx],
                            "datetime": dt_per_step[t_idx],
                            "symbol": sym_arr[s_idx].tolist(),
                            "shares": sh,
                            "close": px,
                            "market_value": mv,
                            "weight": wt,
                        }
                    )
        return self._positions_df
