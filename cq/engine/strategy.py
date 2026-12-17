"""
事件循环策略回测与防未来 Bar 上下文 (cq.engine.strategy)

提供逐 Bar 事件驱动回测接口：
1. `BarContext` 严格执行 [:step+1] 只读物理隔离，暴露行情/复权/extra/events/fields
   与实时账户状态，杜绝未来函数与原地篡改。
2. `backtest_strategy` 复用 `cq.engine.kernel` 的单笔与批量撮合内核，与权重回测保持
   100% 一致的撮合与会计口径。
"""

from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
import numpy as np

from cq.engine.context import _BaseStepContext
from cq.engine.kernel import (
    ORDER_DELTA,
    ORDER_TARGET_AMOUNT,
    ORDER_TARGET_PCT,
    ORDER_TARGET_VALUE,
    BacktestConfig,
    BacktestResult,
    apply_corporate_action_jit,
    execute_bar_orders_jit,
    mark_to_market_jit,
    resolve_backtest_config,
)
from cq.engine.panel import Panel, _readonly_array_view, is_real_numeric_or_bool
from cq.engine.time_utils import timestamps_to_day_keys


class BarContext(_BaseStepContext):
    """
    策略回测 Bar 上下文（物理 [:step+1] 只读隔离 + 账户视图 + 挂单提交）

    行情/复权/extra/events/fields 只读视图继承自 `_BaseStepContext`；
    账户持仓数组同样以零拷贝只读视图暴露，严禁策略回调篡改底层缓冲。
    """

    def __init__(
        self,
        panel: Panel,
        positions: np.ndarray,
        available_positions: np.ndarray,
        avg_costs: np.ndarray,
    ) -> None:
        super().__init__(panel)
        self._positions_ro: np.ndarray = _readonly_array_view(positions)
        self._available_positions_ro: np.ndarray = _readonly_array_view(available_positions)
        self._avg_costs_ro: np.ndarray = _readonly_array_view(avg_costs)
        self._cash: float = 0.0
        self._portfolio_value: float = 0.0
        # sym_idx -> (order_type, value)，按同 Bar 合并/覆盖语义暂存
        self._pending: Dict[int, Tuple[int, float]] = {}
        # 宽标的池向量化目标权重暂存（NaN 表示不下单）
        self._batch_weights: Optional[np.ndarray] = None

    def _has_orders(self) -> bool:
        return bool(self._pending) or self._batch_weights is not None

    def _clear_orders(self) -> None:
        self._pending.clear()
        self._batch_weights = None

    def _clear_batch_slot(self, idx: int) -> None:
        if self._batch_weights is not None:
            self._batch_weights[idx] = np.nan

    def _advance(self, step: int, cash: float, portfolio_value: float) -> None:
        self._step = step
        self._cash = cash
        self._portfolio_value = portfolio_value

    # ---- 账户只读视图 ----

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def portfolio_value(self) -> float:
        return self._portfolio_value

    @property
    def positions(self) -> np.ndarray:
        return self._positions_ro

    @property
    def available_positions(self) -> np.ndarray:
        return self._available_positions_ro

    @property
    def avg_costs(self) -> np.ndarray:
        return self._avg_costs_ro

    def position(self, symbol: Union[str, int]) -> float:
        return float(self._positions_ro[self._panel.get_symbol_idx(symbol)])

    def available_position(self, symbol: Union[str, int]) -> float:
        return float(self._available_positions_ro[self._panel.get_symbol_idx(symbol)])

    # ---- 下单接口 ----

    @staticmethod
    def _validate_nonneg_scalar(val: Any, name: str) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name} 必须为有限非负实数，实际为 {val!r}。")
        fval = float(val)
        if not np.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{name} 必须为有限非负数，实际为 {val!r}。")
        return fval

    def buy(self, symbol: Union[str, int], amount: float) -> None:
        """提交买入挂单（amount 必须为有限非负数；0 忽略）"""
        amt = self._validate_nonneg_scalar(amount, "buy amount")
        if amt == 0.0:
            return
        idx = self._panel.get_symbol_idx(symbol)
        self._clear_batch_slot(idx)
        prev = self._pending.get(idx)
        if prev is not None and prev[0] == ORDER_DELTA:
            new_delta = prev[1] + amt
            if new_delta == 0.0:
                self._pending.pop(idx, None)
            else:
                self._pending[idx] = (ORDER_DELTA, new_delta)
        else:
            self._pending[idx] = (ORDER_DELTA, amt)

    def sell(self, symbol: Union[str, int], amount: float) -> None:
        """提交卖出挂单（amount 必须为有限非负数；0 忽略）"""
        amt = self._validate_nonneg_scalar(amount, "sell amount")
        if amt == 0.0:
            return
        idx = self._panel.get_symbol_idx(symbol)
        self._clear_batch_slot(idx)
        prev = self._pending.get(idx)
        if prev is not None and prev[0] == ORDER_DELTA:
            new_delta = prev[1] - amt
            if new_delta == 0.0:
                self._pending.pop(idx, None)
            else:
                self._pending[idx] = (ORDER_DELTA, new_delta)
        else:
            self._pending[idx] = (ORDER_DELTA, -amt)

    def order_target_amount(self, symbol: Union[str, int], target: float) -> None:
        """提交目标股数挂单（target >= 0，同 Bar 覆盖该标的既有挂单）"""
        val = self._validate_nonneg_scalar(target, "order_target_amount target")
        idx = self._panel.get_symbol_idx(symbol)
        self._clear_batch_slot(idx)
        self._pending[idx] = (ORDER_TARGET_AMOUNT, val)

    def order_target_value(self, symbol: Union[str, int], value: float) -> None:
        """提交目标市值挂单（value >= 0，同 Bar 覆盖该标的既有挂单）"""
        val = self._validate_nonneg_scalar(value, "order_target_value value")
        idx = self._panel.get_symbol_idx(symbol)
        self._clear_batch_slot(idx)
        self._pending[idx] = (ORDER_TARGET_VALUE, val)

    def order_target_percent(self, symbol: Union[str, int], pct: float) -> None:
        """提交目标权重挂单（0 <= pct <= 1，按执行时刻总权益计算目标市值，同 Bar 覆盖该标的既有挂单）"""
        val = self._validate_nonneg_scalar(pct, "order_target_percent pct")
        if val > 1.0 + 1e-6:
            raise ValueError(f"order_target_percent pct 不能超过 1.0，实际为 {pct}。")
        idx = self._panel.get_symbol_idx(symbol)
        self._clear_batch_slot(idx)
        self._pending[idx] = (ORDER_TARGET_PCT, val)

    def order_target_weights(self, weights: np.ndarray) -> None:
        """
        向量化批量提交全市场目标权重挂单（面向宽标的池，避免 Python 逐股循环）。

        语义与 `backtest_weights` 保持一致：
        - `NaN` 表示 Hold 不调仓；
        - `0.0` 表示主动清仓；
        - 正数表示目标权重（按执行时刻总权益计算目标市值，权重和不得超过 1.0 + 1e-6）；
        - 拒绝非实数数组、负权重与 ±inf；同 Bar 覆盖非 NaN 标的的既有挂单。
        """
        raw = np.asarray(weights)
        if raw.ndim != 1 or raw.shape[0] != self._panel.n_symbols:
            raise ValueError(
                f"order_target_weights 权重必须为长度 {self._panel.n_symbols} 的 1D 数组，"
                f"实际形状为 {raw.shape}。"
            )
        if not is_real_numeric_or_bool(raw.dtype) or raw.dtype == np.bool_:
            raise TypeError(f"order_target_weights 权重必须为实数数值数组，实际 dtype={raw.dtype}。")
        w = np.asarray(raw, dtype=np.float64)
        if np.any(np.isinf(w)):
            raise ValueError("order_target_weights 权重禁止包含 ±inf。")
        finite_mask = np.isfinite(w)
        if np.any(w[finite_mask] < 0.0):
            raise ValueError("order_target_weights 权重禁止包含负数。")
        if not np.any(finite_mask):
            return
        w_sum = float(np.sum(w[finite_mask]))
        if w_sum > 1.0 + 1e-6:
            raise ValueError(f"order_target_weights 目标权重之和为 {w_sum:.6f} > 1.0。")

        if self._pending:
            for idx in np.flatnonzero(finite_mask):
                self._pending.pop(int(idx), None)
        if self._batch_weights is None:
            self._batch_weights = w.copy()
        else:
            self._batch_weights[finite_mask] = w[finite_mask]


def _pack_pending_orders(
    pending: Dict[int, Tuple[int, float]],
    batch_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将当 Bar 挂单按 sym_idx 升序打包为 Numba 连续数组，确保成交顺序与 backtest_weights 一致"""
    if batch_weights is not None and not pending:
        syms = np.flatnonzero(np.isfinite(batch_weights)).astype(np.int32)
        types = np.full(syms.size, ORDER_TARGET_PCT, dtype=np.int8)
        vals = np.ascontiguousarray(batch_weights[syms], dtype=np.float64)
        pct_sum = float(np.sum(vals))
        if pct_sum > 1.0 + 1e-6:
            raise ValueError(f"同 Bar 目标权重总和为 {pct_sum:.6f} > 1.0。")
        return types, syms, vals

    if batch_weights is None:
        n = len(pending)
        order_syms = np.empty(n, dtype=np.int32)
        order_types = np.empty(n, dtype=np.int8)
        order_vals = np.empty(n, dtype=np.float64)
        pct_sum = 0.0
        for k, sym_idx in enumerate(sorted(pending.keys())):
            otype, val = pending[sym_idx]
            order_syms[k] = sym_idx
            order_types[k] = otype
            order_vals[k] = val
            if otype == ORDER_TARGET_PCT:
                pct_sum += val
        if pct_sum > 1.0 + 1e-6:
            raise ValueError(f"同 Bar 目标权重总和为 {pct_sum:.6f} > 1.0。")
        return order_types, order_syms, order_vals

    # 混合路径：向量化权重 + 零散单合并后按 sym_idx 升序排列
    b_syms = np.flatnonzero(np.isfinite(batch_weights)).astype(np.int32)
    p_n = len(pending)
    p_syms = np.empty(p_n, dtype=np.int32)
    p_types = np.empty(p_n, dtype=np.int8)
    p_vals = np.empty(p_n, dtype=np.float64)
    pct_sum = float(np.sum(batch_weights[b_syms]))
    for k, (sym_idx, (otype, val)) in enumerate(pending.items()):
        p_syms[k] = sym_idx
        p_types[k] = otype
        p_vals[k] = val
        if otype == ORDER_TARGET_PCT:
            pct_sum += val
    if pct_sum > 1.0 + 1e-6:
        raise ValueError(f"同 Bar 目标权重总和为 {pct_sum:.6f} > 1.0。")

    all_syms = np.concatenate((b_syms, p_syms))
    all_types = np.concatenate((np.full(b_syms.size, ORDER_TARGET_PCT, dtype=np.int8), p_types))
    all_vals = np.concatenate((batch_weights[b_syms], p_vals))
    order = np.argsort(all_syms, kind="mergesort")
    return (
        np.ascontiguousarray(all_types[order], dtype=np.int8),
        np.ascontiguousarray(all_syms[order], dtype=np.int32),
        np.ascontiguousarray(all_vals[order], dtype=np.float64),
    )


def backtest_strategy(
    on_bar: Callable[[BarContext], None],
    panel: Panel,
    *,
    config: Optional[BacktestConfig] = None,
    initial_cash: Optional[float] = None,
    matching_mode: Optional[Literal["open", "close"]] = None,
    commission_rate: Optional[float] = None,
    min_commission: Optional[float] = None,
    stamp_duty_rate: Optional[float] = None,
    slippage: Optional[float] = None,
    lot_size: Optional[int] = None,
    max_volume_ratio: Optional[float] = None,
    enable_t1: Optional[bool] = None,
    freq: Optional[str] = None,
    tz: Optional[str] = None,
    record_positions: Optional[bool] = None,
) -> BacktestResult:
    """
    事件循环策略回测（复用统一 Numba 撮合内核与 BacktestConfig）。

    Args:
        on_bar: 逐 Bar 回调函数 `on_bar(ctx: BarContext) -> None`。
        panel: 统一行情数据面板。
        config: 可选 `BacktestConfig` 配置对象（默认值定义于 `BacktestConfig`，
            与 `backtest_weights` 完全一致；同时传入扁平关键字参数时将覆盖对应项）。
    """
    if not callable(on_bar):
        raise TypeError(f"on_bar 必须为可调用对象，实际为 {type(on_bar).__name__}。")

    cfg = resolve_backtest_config(
        panel=panel,
        config=config,
        overrides={
            "initial_cash": initial_cash,
            "matching_mode": matching_mode,
            "commission_rate": commission_rate,
            "min_commission": min_commission,
            "stamp_duty_rate": stamp_duty_rate,
            "slippage": slippage,
            "lot_size": lot_size,
            "max_volume_ratio": max_volume_ratio,
            "enable_t1": enable_t1,
            "freq": freq,
            "tz": tz,
            "record_positions": record_positions,
        },
    )

    n_steps, n_symbols = panel.shape
    cash = float(cfg.initial_cash)
    positions = np.zeros(n_symbols, dtype=np.float64)
    available_positions = np.zeros(n_symbols, dtype=np.float64)
    avg_costs = np.zeros(n_symbols, dtype=np.float64)

    equity_curve = np.empty(n_steps, dtype=np.float64)
    cash_curve = np.empty(n_steps, dtype=np.float64)
    turnover = np.zeros(n_steps, dtype=np.float64)
    pos_history = (
        np.empty((n_steps, n_symbols), dtype=np.float64) if cfg.record_positions else None
    )

    has_vol = panel.volume is not None
    empty_vol_row = np.empty(0, dtype=np.float64)
    adj_factors = panel.adj_factors

    step_chunks: List[np.ndarray] = []
    sym_chunks: List[np.ndarray] = []
    side_chunks: List[np.ndarray] = []
    share_chunks: List[np.ndarray] = []
    price_chunks: List[np.ndarray] = []
    fee_chunks: List[np.ndarray] = []
    total_fees = 0.0

    ctx = BarContext(panel, positions, available_positions, avg_costs)
    is_open_mode = cfg.matching_mode == "open"
    comm_f = float(cfg.commission_rate)
    min_comm_f = float(cfg.min_commission)
    stamp_f = float(cfg.stamp_duty_rate)
    slip_f = float(cfg.slippage)
    lot_i = int(cfg.lot_size)
    max_vol_f = float(cfg.max_volume_ratio)
    day_keys = np.ascontiguousarray(timestamps_to_day_keys(panel.dates, cfg.tz), dtype=np.int64)

    def _flush_orders(t: int, exec_prices: np.ndarray, fallback_prices: np.ndarray) -> None:
        nonlocal cash, total_fees
        o_types, o_syms, o_vals = _pack_pending_orders(ctx._pending, ctx._batch_weights)
        ctx._clear_orders()
        vol_row = panel.volume[t] if has_vol else empty_vol_row
        (
            cash,
            bar_fees,
            bar_to,
            f_syms,
            f_sides,
            f_shares,
            f_prices,
            f_fees,
        ) = execute_bar_orders_jit(
            cash,
            positions,
            available_positions,
            avg_costs,
            o_types,
            o_syms,
            o_vals,
            exec_prices,
            fallback_prices,
            panel.can_buy[t],
            panel.can_sell[t],
            vol_row,
            has_vol,
            comm_f,
            min_comm_f,
            stamp_f,
            slip_f,
            lot_i,
            max_vol_f,
            cfg.enable_t1,
        )
        total_fees += bar_fees
        turnover[t] = bar_to
        if f_syms.size > 0:
            step_chunks.append(np.full(f_syms.size, t, dtype=np.int64))
            sym_chunks.append(f_syms)
            side_chunks.append(f_sides)
            share_chunks.append(f_shares)
            price_chunks.append(f_prices)
            fee_chunks.append(f_fees)

    def _record_bar(t: int) -> float:
        eq = mark_to_market_jit(cash, positions, avg_costs, panel.ffill_close[t])
        equity_curve[t] = eq
        cash_curve[t] = cash
        if pos_history is not None:
            pos_history[t] = positions
        return eq

    for t in range(n_steps):
        # 除权除息开盘前权益调整（确保原始价盯市净值连续）
        if adj_factors is not None and t > 0:
            apply_corporate_action_jit(
                positions, available_positions, avg_costs, adj_factors[t - 1], adj_factors[t]
            )

        # 严格按自然日切换解冻 T+1 可卖持仓，避免日内分钟线同日误解冻
        if cfg.enable_t1 and t > 0 and day_keys[t] != day_keys[t - 1]:
            np.copyto(available_positions, positions)

        if is_open_mode:
            if t > 0 and ctx._has_orders():
                fb_prices = panel.ffill_close[t - 1]
                if adj_factors is not None:
                    prev_f = adj_factors[t - 1]
                    curr_f = adj_factors[t]
                    if np.any(prev_f != curr_f):
                        valid_f = (
                            np.isfinite(prev_f)
                            & np.isfinite(curr_f)
                            & (prev_f > 0.0)
                            & (curr_f > 0.0)
                        )
                        fb_prices = np.where(valid_f, fb_prices * (prev_f / curr_f), fb_prices)
                _flush_orders(t, panel.open[t], fb_prices)
            eq = _record_bar(t)
            ctx._advance(t, cash, eq)
            on_bar(ctx)
        else:
            pre_eq = mark_to_market_jit(cash, positions, avg_costs, panel.ffill_close[t])
            ctx._advance(t, cash, pre_eq)
            on_bar(ctx)
            if ctx._has_orders():
                _flush_orders(t, panel.close[t], panel.ffill_close[t])
            _record_bar(t)

    if step_chunks:
        t_steps = np.concatenate(step_chunks)
        t_syms = np.concatenate(sym_chunks)
        t_sides = np.concatenate(side_chunks)
        t_shares = np.concatenate(share_chunks)
        t_prices = np.concatenate(price_chunks)
        t_fees = np.concatenate(fee_chunks)
    else:
        t_steps = np.empty(0, dtype=np.int64)
        t_syms = np.empty(0, dtype=np.int32)
        t_sides = np.empty(0, dtype=np.int8)
        t_shares = np.empty(0, dtype=np.float64)
        t_prices = np.empty(0, dtype=np.float64)
        t_fees = np.empty(0, dtype=np.float64)

    t_adj_factors = (
        np.ascontiguousarray(adj_factors[t_steps, t_syms], dtype=np.float64)
        if (adj_factors is not None and t_steps.size > 0)
        else np.empty(0, dtype=np.float64)
    )

    return BacktestResult(
        dates=panel.dates,
        symbols=tuple(panel.symbols),
        equity_curve=equity_curve,
        cash_curve=cash_curve,
        turnover=turnover,
        total_fees=float(total_fees),
        initial_cash=float(cfg.initial_cash),
        matching_mode=cfg.matching_mode,
        positions_history=pos_history,
        benchmark=panel.benchmark,
        config=cfg.to_dict(route="strategy"),
        _trade_steps=t_steps,
        _trade_sym_idx=t_syms,
        _trade_side=t_sides,
        _trade_shares=t_shares,
        _trade_price=t_prices,
        _trade_fee=t_fees,
        _trade_adj_factor=t_adj_factors,
    )
