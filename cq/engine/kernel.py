"""
单一 Numba 撮合内核与回测结果容器 (cq.engine.kernel)

核心设计：
1. 两条回测路线（`cq.engine.weights.backtest_weights` 与 `cq.engine.strategy.backtest_strategy`）
   共同单向依赖本模块中的 Numba 单笔撮合内核 `execute_trade_jit`、执行期估值函数与 `BacktestResult`。
2. 交易日志采用按需倍增动态缓冲，避免大内存无条件预分配与日志截断。
"""

from dataclasses import dataclass, field, fields as dataclass_fields, replace
from typing import Any, Dict, Literal, Mapping, Optional, Tuple
from numba import njit
import numpy as np
import polars as pl

from cq.engine.panel import Panel
from cq.engine.time_utils import resolve_annualization_factor, validate_tz

# 挂单类型常量（供 strategy.py 与 kernel.py 共享，零字符串比较开销）
ORDER_DELTA: int = 0
ORDER_TARGET_AMOUNT: int = 1
ORDER_TARGET_VALUE: int = 2
ORDER_TARGET_PCT: int = 3

# 共享空矩阵占位（当 Panel.volume 或 adj_factors 为 None 时传入 Numba，避免 Optional 装箱开销）
_EMPTY_2D = np.empty((0, 0), dtype=np.float64)


@dataclass(frozen=True)
class BacktestConfig:
    """
    回测配置单一事实来源（SSOT，支持直接传参或从 YAML/dict 反序列化）。

    所有交易成本、撮合时机、T+1 时区与持仓记录参数均在此集中定义与校验。
    """

    initial_cash: float = 1_000_000.0
    matching_mode: Literal["open", "close"] = "open"
    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_duty_rate: float = 0.0005
    slippage: float = 0.0002
    lot_size: int = 100
    max_volume_ratio: float = 0.1
    enable_t1: bool = True
    freq: str = "1d"
    tz: str = "UTC"
    record_positions: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.initial_cash, bool)
            or not np.isfinite(self.initial_cash)
            or self.initial_cash <= 0.0
        ):
            raise ValueError(f"initial_cash 必须为有限正数，实际为 {self.initial_cash!r}。")
        if self.matching_mode not in ("open", "close"):
            raise ValueError(
                f"matching_mode 必须为 'open' 或 'close'，实际为 '{self.matching_mode}'。"
            )
        if (
            isinstance(self.commission_rate, bool)
            or not np.isfinite(self.commission_rate)
            or self.commission_rate < 0.0
        ):
            raise ValueError(
                f"commission_rate 必须为非负有限数，实际为 {self.commission_rate!r}。"
            )
        if (
            isinstance(self.min_commission, bool)
            or not np.isfinite(self.min_commission)
            or self.min_commission < 0.0
        ):
            raise ValueError(
                f"min_commission 必须为非负有限数，实际为 {self.min_commission!r}。"
            )
        if (
            isinstance(self.stamp_duty_rate, bool)
            or not np.isfinite(self.stamp_duty_rate)
            or self.stamp_duty_rate < 0.0
        ):
            raise ValueError(
                f"stamp_duty_rate 必须为非负有限数，实际为 {self.stamp_duty_rate!r}。"
            )
        if (
            isinstance(self.slippage, bool)
            or not np.isfinite(self.slippage)
            or self.slippage < 0.0
            or self.slippage >= 1.0
        ):
            raise ValueError(f"slippage 必须满足 0 <= slippage < 1，实际为 {self.slippage!r}。")
        if (
            isinstance(self.lot_size, bool)
            or not isinstance(self.lot_size, (int, np.integer))
            or int(self.lot_size) < 1
        ):
            raise ValueError(f"lot_size 必须为 >= 1 的整数，实际为 {self.lot_size!r}。")
        if (
            isinstance(self.max_volume_ratio, bool)
            or not np.isfinite(self.max_volume_ratio)
            or self.max_volume_ratio < 0.0
        ):
            raise ValueError(
                f"max_volume_ratio 必须为非负有限数，实际为 {self.max_volume_ratio!r}。"
            )
        if not isinstance(self.enable_t1, bool):
            raise TypeError(f"enable_t1 必须为 bool，实际为 {type(self.enable_t1).__name__}。")
        resolve_annualization_factor(self.freq)
        validate_tz(self.tz)
        if not isinstance(self.record_positions, bool):
            raise TypeError(
                f"record_positions 必须为 bool，实际为 {type(self.record_positions).__name__}。"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BacktestConfig":
        """从字典（如 YAML/JSON 配置）强校验构建 BacktestConfig，未知键立即抛错"""
        if not isinstance(data, Mapping):
            raise TypeError(f"config 字典必须为 Mapping，实际为 {type(data).__name__}。")
        valid_keys = {f.name for f in dataclass_fields(cls)}
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"BacktestConfig 包含未知配置键: {sorted(unknown)}")
        return cls(**dict(data))

    def to_dict(self, **extra: Any) -> Dict[str, Any]:
        """序列化为纯字典（供 BacktestResult.config 与报表记录）"""
        d: Dict[str, Any] = {
            "initial_cash": float(self.initial_cash),
            "matching_mode": self.matching_mode,
            "commission_rate": float(self.commission_rate),
            "min_commission": float(self.min_commission),
            "stamp_duty_rate": float(self.stamp_duty_rate),
            "slippage": float(self.slippage),
            "lot_size": int(self.lot_size),
            "max_volume_ratio": float(self.max_volume_ratio),
            "enable_t1": self.enable_t1,
            "freq": self.freq,
            "tz": self.tz,
            "record_positions": self.record_positions,
        }
        d.update(extra)
        return d


def resolve_backtest_config(
    panel: Panel,
    config: Optional[BacktestConfig],
    overrides: Dict[str, Any],
) -> BacktestConfig:
    """统一校验 Panel 并合并 BacktestConfig 与扁平关键字覆盖项"""
    if not isinstance(panel, Panel):
        raise TypeError(f"panel 必须为 Panel 实例，实际为 {type(panel).__name__}。")
    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    if config is None:
        return BacktestConfig(**clean_overrides)
    if not isinstance(config, BacktestConfig):
        raise TypeError(f"config 必须为 BacktestConfig 实例，实际为 {type(config).__name__}。")
    if not clean_overrides:
        return config
    return replace(config, **clean_overrides)


@njit(nogil=True, cache=True, inline="always")
def _calc_commission_jit(
    notional: float,
    commission_rate: float,
    min_commission: float,
) -> float:
    """单点佣金计算原语"""
    comm = notional * commission_rate
    if min_commission > 0.0 and comm < min_commission:
        return min_commission
    return comm


@njit(nogil=True, cache=True)
def apply_corporate_action_jit(
    positions: np.ndarray,
    available_positions: np.ndarray,
    avg_costs: np.ndarray,
    prev_factors: np.ndarray,
    curr_factors: np.ndarray,
) -> None:
    """
    除权除息开盘前权益调整（红利再投资 + 送转拆股等价扩股）：
    当复权因子在 step t 发生跃变 ratio = factor[t] / factor[t-1] != 1 时，
    按比例缩放持仓股数与可卖股数、反向缩放持仓均价，确保原始价盯市净值在除权日连续无假暴跌。
    """
    n = positions.size
    for i in range(n):
        pos = positions[i]
        if pos != 0.0:
            pf = prev_factors[i]
            cf = curr_factors[i]
            if np.isfinite(pf) and pf > 0.0 and np.isfinite(cf) and cf > 0.0:
                ratio = cf / pf
                if abs(ratio - 1.0) > 1e-12:
                    positions[i] = pos * ratio
                    available_positions[i] = available_positions[i] * ratio
                    avg_costs[i] = avg_costs[i] / ratio


@njit(nogil=True, cache=True)
def _grow_trade_buffers(
    t_steps: np.ndarray,
    t_syms: np.ndarray,
    t_sides: np.ndarray,
    t_shares: np.ndarray,
    t_prices: np.ndarray,
    t_fees: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """交易日志缓冲满时倍增扩容"""
    old_cap = t_steps.size
    new_cap = old_cap * 2
    n_steps = np.empty(new_cap, dtype=np.int64)
    n_syms = np.empty(new_cap, dtype=np.int32)
    n_sides = np.empty(new_cap, dtype=np.int8)
    n_shares = np.empty(new_cap, dtype=np.float64)
    n_prices = np.empty(new_cap, dtype=np.float64)
    n_fees = np.empty(new_cap, dtype=np.float64)

    n_steps[:old_cap] = t_steps
    n_syms[:old_cap] = t_syms
    n_sides[:old_cap] = t_sides
    n_shares[:old_cap] = t_shares
    n_prices[:old_cap] = t_prices
    n_fees[:old_cap] = t_fees
    return n_steps, n_syms, n_sides, n_shares, n_prices, n_fees


@njit(nogil=True, cache=True)
def _validate_and_normalize_weights_jit(
    w_mat: np.ndarray,
    normalize: bool,
) -> Tuple[int, int, float, np.ndarray]:
    """
    单趟校验并按需归一化目标权重矩阵（零额外中间掩码分配）。

    Returns:
        (err_code, err_row, err_val, out_mat)
        err_code: 0=正常, 1=含 inf, 2=含负权重, 3=行和超 1.0 且 normalize=False
    """
    n_steps, n_symbols = w_mat.shape
    out = w_mat
    copied = False

    for t in range(n_steps):
        row_sum = 0.0
        for i in range(n_symbols):
            v = w_mat[t, i]
            if np.isinf(v):
                return 1, t, v, out
            if np.isfinite(v):
                if v < 0.0:
                    return 2, t, v, out
                row_sum += v
        if row_sum > 1.0 + 1e-6:
            if not normalize:
                return 3, t, row_sum, out
            if not copied:
                out = w_mat.copy()
                copied = True
            inv_sum = 1.0 / row_sum
            for i in range(n_symbols):
                v = out[t, i]
                if np.isfinite(v):
                    out[t, i] = v * inv_sum

    return 0, -1, 0.0, out


@njit(nogil=True, cache=True)
def compute_exec_equity_jit(
    cash: float,
    positions: np.ndarray,
    avg_costs: np.ndarray,
    exec_prices: np.ndarray,
    fallback_prices: np.ndarray,
) -> float:
    """
    计算执行时刻的账户总权益（严格无未来函数）：
    对每只持仓标的优先取当前执行价 exec_prices[i]；若停牌/缺失则回退至 fallback_prices[i]
    （OPEN 模式为 ffill_close[t-1]，CLOSE 模式为 ffill_close[t]）；若仍缺失则回退至持仓成本 avg_costs[i]，
    杜绝持仓被静默估值为 0 造成假净值暴跌。
    """
    equity = cash
    n = positions.size
    for i in range(n):
        pos = positions[i]
        if pos != 0.0:
            p = exec_prices[i]
            if not (np.isfinite(p) and p > 0.0):
                p = fallback_prices[i]
            if not (np.isfinite(p) and p > 0.0):
                p = avg_costs[i]
            if np.isfinite(p) and p > 0.0:
                equity += pos * p
    return equity


@njit(nogil=True, cache=True)
def mark_to_market_jit(
    cash: float,
    positions: np.ndarray,
    avg_costs: np.ndarray,
    ffill_close_row: np.ndarray,
) -> float:
    """收盘盯市净值计算（仅累加非零持仓；ffill_close 缺失时回退 avg_costs，绝不静默归零）"""
    equity = cash
    n = positions.size
    for i in range(n):
        pos = positions[i]
        if pos != 0.0:
            p = ffill_close_row[i]
            if not (np.isfinite(p) and p > 0.0):
                p = avg_costs[i]
            if np.isfinite(p) and p > 0.0:
                equity += pos * p
    return equity


@njit(nogil=True, cache=True)
def execute_trade_jit(
    cash: float,
    positions: np.ndarray,
    available_positions: np.ndarray,
    avg_costs: np.ndarray,
    sym_idx: int,
    side: int,
    req_shares: float,
    exec_price: float,
    can_buy_flag: bool,
    can_sell_flag: bool,
    bar_volume: float,
    commission_rate: float,
    min_commission: float,
    stamp_duty_rate: float,
    slippage: float,
    lot_size: int,
    max_volume_ratio: float,
    enable_t1: bool,
) -> Tuple[float, float, float, float]:
    """
    单笔撮合共享内核（现货多头，供 backtest_weights 与 backtest_strategy 共同调用）。

    Args:
        side: +1 买入，-1 卖出。
        req_shares: 请求交易股数（必须 > 0）。
        bar_volume: 当 Bar 成交量；若 Panel 未提供 volume 则传入 NaN 跳过量比限制。

    Returns:
        (filled_shares, fill_price, fee, new_cash)
    """
    if req_shares <= 0.0 or not np.isfinite(req_shares):
        return 0.0, 0.0, 0.0, cash
    if not np.isfinite(exec_price) or exec_price <= 0.0:
        return 0.0, 0.0, 0.0, cash

    if side == -1:
        if not can_sell_flag:
            return 0.0, 0.0, 0.0, cash
        avail = available_positions[sym_idx] if enable_t1 else positions[sym_idx]
        if avail <= 0.0:
            return 0.0, 0.0, 0.0, cash

        shares = req_shares if req_shares < avail else avail
        if max_volume_ratio > 0.0 and np.isfinite(bar_volume):
            if bar_volume <= 0.0:
                return 0.0, 0.0, 0.0, cash
            vol_cap = bar_volume * max_volume_ratio
            if shares > vol_cap:
                shares = vol_cap

        if lot_size > 1:
            # A 股零股清仓规则：若卖出全部可用仓位（含不足一手的零股），允许整笔清零
            if shares >= avail - 1e-9:
                shares = avail
            else:
                shares = np.floor(shares / lot_size) * lot_size

        if shares <= 0.0:
            return 0.0, 0.0, 0.0, cash

        fill_price = exec_price * (1.0 - slippage)
        if fill_price <= 0.0:
            return 0.0, 0.0, 0.0, cash

        notional = shares * fill_price
        comm = _calc_commission_jit(notional, commission_rate, min_commission)
        fee = comm + notional * stamp_duty_rate
        # 现货非负现金兜底：极小额碎股卖出费用上限不超过账户可用资金 + 卖出所得
        max_payable = cash + notional
        if fee > max_payable:
            fee = max_payable

        new_cash = cash + notional - fee
        if new_cash < 0.0 and new_cash > -1e-9:
            new_cash = 0.0
        new_pos = positions[sym_idx] - shares
        if new_pos <= 1e-12:
            positions[sym_idx] = 0.0
            avg_costs[sym_idx] = 0.0
        else:
            positions[sym_idx] = new_pos

        new_avail = available_positions[sym_idx] - shares
        available_positions[sym_idx] = 0.0 if new_avail <= 1e-12 else new_avail
        return shares, fill_price, fee, new_cash

    if side == 1:
        if not can_buy_flag or cash <= 0.0:
            return 0.0, 0.0, 0.0, cash

        fill_price = exec_price * (1.0 + slippage)
        if fill_price <= 0.0:
            return 0.0, 0.0, 0.0, cash

        shares = req_shares
        if max_volume_ratio > 0.0 and np.isfinite(bar_volume):
            if bar_volume <= 0.0:
                return 0.0, 0.0, 0.0, cash
            vol_cap = bar_volume * max_volume_ratio
            if shares > vol_cap:
                shares = vol_cap

        max_by_rate = cash / (fill_price * (1.0 + commission_rate))
        if min_commission > 0.0:
            if cash <= min_commission:
                return 0.0, 0.0, 0.0, cash
            max_by_min = (cash - min_commission) / fill_price
            max_affordable = max_by_rate if max_by_rate < max_by_min else max_by_min
        else:
            max_affordable = max_by_rate

        if shares > max_affordable:
            shares = max_affordable

        if lot_size > 1:
            shares = np.floor(shares / lot_size) * lot_size

        if shares <= 0.0:
            return 0.0, 0.0, 0.0, cash

        notional = shares * fill_price
        comm = _calc_commission_jit(notional, commission_rate, min_commission)
        total_cost = notional + comm

        # 浮点舍入保护：防止 total_cost 略微超过 cash 导致微负现金
        if total_cost > cash + 1e-9:
            if lot_size > 1:
                shares -= float(lot_size)
                if shares <= 0.0:
                    return 0.0, 0.0, 0.0, cash
                notional = shares * fill_price
                comm = _calc_commission_jit(notional, commission_rate, min_commission)
                total_cost = notional + comm
            else:
                shares = max_affordable * (1.0 - 1e-12)
                if shares <= 0.0:
                    return 0.0, 0.0, 0.0, cash
                notional = shares * fill_price
                comm = _calc_commission_jit(notional, commission_rate, min_commission)
                total_cost = notional + comm

        new_cash = cash - total_cost
        if new_cash < 0.0 and new_cash > -1e-9:
            new_cash = 0.0

        old_pos = positions[sym_idx]
        new_pos = old_pos + shares
        avg_costs[sym_idx] = (old_pos * avg_costs[sym_idx] + notional) / new_pos
        positions[sym_idx] = new_pos
        if not enable_t1:
            available_positions[sym_idx] += shares
        return shares, fill_price, comm, new_cash

    return 0.0, 0.0, 0.0, cash


@njit(nogil=True, cache=True)
def execute_bar_orders_jit(
    cash: float,
    positions: np.ndarray,
    available_positions: np.ndarray,
    avg_costs: np.ndarray,
    order_types: np.ndarray,
    order_syms: np.ndarray,
    order_vals: np.ndarray,
    exec_prices: np.ndarray,
    fallback_prices: np.ndarray,
    can_buy_row: np.ndarray,
    can_sell_row: np.ndarray,
    vol_row: np.ndarray,
    has_volume: bool,
    commission_rate: float,
    min_commission: float,
    stamp_duty_rate: float,
    slippage: float,
    lot_size: int,
    max_volume_ratio: float,
    enable_t1: bool,
) -> Tuple[
    float,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    批量执行单 Bar 挂单队列（供 strategy.py 调用，单次跨界进入 Numba）：
    严格遵守两趟先卖后买顺序，并以与 backtest_weights 完全一致的执行期权益口径解析目标权重单。

    Returns:
        (new_cash, bar_fees, bar_turnover, filled_syms, filled_sides, filled_shares, filled_prices, filled_fees)
    """
    n_orders = order_types.size
    if n_orders == 0:
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)
        return cash, 0.0, 0.0, empty_i32, empty_i8, empty_f64, empty_f64, empty_f64

    exec_equity = compute_exec_equity_jit(cash, positions, avg_costs, exec_prices, fallback_prices)

    # 将每条订单解析为净股数差 delta（正=买，负=卖）
    deltas = np.zeros(n_orders, dtype=np.float64)
    for k in range(n_orders):
        otype = order_types[k]
        s_idx = order_syms[k]
        val = order_vals[k]
        if otype == ORDER_DELTA:
            deltas[k] = val
        elif otype == ORDER_TARGET_AMOUNT:
            deltas[k] = val - positions[s_idx]
        elif otype == ORDER_TARGET_VALUE:
            if val == 0.0:
                deltas[k] = -positions[s_idx]
            else:
                p = exec_prices[s_idx]
                if np.isfinite(p) and p > 0.0:
                    deltas[k] = (val / p) - positions[s_idx]
        elif otype == ORDER_TARGET_PCT:
            if val == 0.0:
                deltas[k] = -positions[s_idx]
            else:
                p = exec_prices[s_idx]
                if np.isfinite(p) and p > 0.0 and exec_equity > 0.0:
                    deltas[k] = ((val * exec_equity) / p) - positions[s_idx]

    out_syms = np.empty(n_orders, dtype=np.int32)
    out_sides = np.empty(n_orders, dtype=np.int8)
    out_shares = np.empty(n_orders, dtype=np.float64)
    out_prices = np.empty(n_orders, dtype=np.float64)
    out_fees = np.empty(n_orders, dtype=np.float64)
    count = 0
    bar_fees = 0.0
    traded_notional = 0.0

    # Pass 1: 先卖后买（释放现金）
    for k in range(n_orders):
        d = deltas[k]
        if d < 0.0:
            s_idx = order_syms[k]
            b_vol = vol_row[s_idx] if has_volume else np.nan
            filled, fprice, fee, cash = execute_trade_jit(
                cash,
                positions,
                available_positions,
                avg_costs,
                s_idx,
                -1,
                -d,
                exec_prices[s_idx],
                can_buy_row[s_idx],
                can_sell_row[s_idx],
                b_vol,
                commission_rate,
                min_commission,
                stamp_duty_rate,
                slippage,
                lot_size,
                max_volume_ratio,
                enable_t1,
            )
            if filled > 0.0:
                out_syms[count] = s_idx
                out_sides[count] = -1
                out_shares[count] = filled
                out_prices[count] = fprice
                out_fees[count] = fee
                count += 1
                bar_fees += fee
                traded_notional += filled * fprice

    # Pass 2: 再买
    for k in range(n_orders):
        d = deltas[k]
        if d > 0.0:
            s_idx = order_syms[k]
            b_vol = vol_row[s_idx] if has_volume else np.nan
            filled, fprice, fee, cash = execute_trade_jit(
                cash,
                positions,
                available_positions,
                avg_costs,
                s_idx,
                1,
                d,
                exec_prices[s_idx],
                can_buy_row[s_idx],
                can_sell_row[s_idx],
                b_vol,
                commission_rate,
                min_commission,
                stamp_duty_rate,
                slippage,
                lot_size,
                max_volume_ratio,
                enable_t1,
            )
            if filled > 0.0:
                out_syms[count] = s_idx
                out_sides[count] = 1
                out_shares[count] = filled
                out_prices[count] = fprice
                out_fees[count] = fee
                count += 1
                bar_fees += fee
                traded_notional += filled * fprice

    # 单边换手率 = 0.5 * (买入成交额 + 卖出成交额) / 执行期总权益
    bar_turnover = (0.5 * traded_notional / exec_equity) if exec_equity > 0.0 else 0.0
    return (
        cash,
        bar_fees,
        bar_turnover,
        out_syms[:count],
        out_sides[:count],
        out_shares[:count],
        out_prices[:count],
        out_fees[:count],
    )


@njit(nogil=True, cache=True)
def run_weights_jit(
    weights: np.ndarray,
    day_keys: np.ndarray,
    open_mat: np.ndarray,
    close_mat: np.ndarray,
    ffill_close: np.ndarray,
    can_buy: np.ndarray,
    can_sell: np.ndarray,
    volume: np.ndarray,
    has_volume: bool,
    adj_factors: np.ndarray,
    has_adj_factors: bool,
    initial_cash: float,
    is_open_mode: bool,
    commission_rate: float,
    min_commission: float,
    stamp_duty_rate: float,
    slippage: float,
    lot_size: int,
    max_volume_ratio: float,
    enable_t1: bool,
    record_positions: bool,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    全市场目标权重矩阵单趟 Numba 回测内核。

    契约：
    - is_open_mode=True : t >= 1 时执行 weights[t-1]，成交价 open[t]，回退估值价 ffill_close[t-1]。
    - is_open_mode=False: t >= 0 时执行 weights[t]，成交价 close[t]，回退估值价 ffill_close[t]。
    - weights[sig_t, i] 为 NaN 时跳过该标的（Hold）；为 0.0 时主动清仓。
    """
    n_steps, n_symbols = weights.shape
    cash = initial_cash
    positions = np.zeros(n_symbols, dtype=np.float64)
    available_positions = np.zeros(n_symbols, dtype=np.float64)
    avg_costs = np.zeros(n_symbols, dtype=np.float64)

    equity_curve = np.empty(n_steps, dtype=np.float64)
    cash_curve = np.empty(n_steps, dtype=np.float64)
    turnover = np.zeros(n_steps, dtype=np.float64)
    if record_positions:
        pos_history = np.empty((n_steps, n_symbols), dtype=np.float64)
    else:
        pos_history = np.empty((0, 0), dtype=np.float64)

    init_cap = n_steps * 8
    if init_cap < 256:
        init_cap = 256
    elif init_cap > 65536:
        init_cap = 65536

    t_steps = np.empty(init_cap, dtype=np.int64)
    t_syms = np.empty(init_cap, dtype=np.int32)
    t_sides = np.empty(init_cap, dtype=np.int8)
    t_shares = np.empty(init_cap, dtype=np.float64)
    t_prices = np.empty(init_cap, dtype=np.float64)
    t_fees = np.empty(init_cap, dtype=np.float64)
    trade_count = 0
    total_fees = 0.0

    # 复用的每步 delta 与 open 模式除权回退价工作缓冲，避免在时间步循环内分配数组
    deltas = np.zeros(n_symbols, dtype=np.float64)
    open_fallback = np.empty(n_symbols, dtype=np.float64)

    for t in range(n_steps):
        # 除权除息开盘前权益调整（在 T+1 解冻与撮合前执行，确保净值连续）
        if has_adj_factors and t > 0:
            apply_corporate_action_jit(
                positions, available_positions, avg_costs, adj_factors[t - 1], adj_factors[t]
            )

        # 严格按自然日切换解冻 T+1 可卖持仓，避免日内分钟线同日误解冻
        if enable_t1 and t > 0 and day_keys[t] != day_keys[t - 1]:
            for i in range(n_symbols):
                available_positions[i] = positions[i]

        sig_t = t - 1 if is_open_mode else t
        if sig_t >= 0:
            # 快速检查当前信号行是否存在任意非 NaN 目标权重（全 NaN 行直接 Hold）
            has_target = False
            for i in range(n_symbols):
                if np.isfinite(weights[sig_t, i]):
                    has_target = True
                    break

            if has_target:
                exec_prices = open_mat[t] if is_open_mode else close_mat[t]
                if is_open_mode:
                    if has_adj_factors:
                        # 除权日停牌（open 为 NaN）时将前一日收盘价折算至当日除权口径，零前视且市值守恒
                        for i in range(n_symbols):
                            fb = ffill_close[t - 1, i]
                            pf = adj_factors[t - 1, i]
                            cf = adj_factors[t, i]
                            if (
                                np.isfinite(fb)
                                and np.isfinite(pf)
                                and np.isfinite(cf)
                                and pf > 0.0
                                and cf > 0.0
                                and pf != cf
                            ):
                                open_fallback[i] = fb * (pf / cf)
                            else:
                                open_fallback[i] = fb
                        fallback_prices = open_fallback
                    else:
                        fallback_prices = ffill_close[t - 1]
                else:
                    fallback_prices = ffill_close[t]
                exec_equity = compute_exec_equity_jit(
                    cash, positions, avg_costs, exec_prices, fallback_prices
                )

                for i in range(n_symbols):
                    w = weights[sig_t, i]
                    if not np.isfinite(w):
                        deltas[i] = 0.0
                    elif w == 0.0:
                        deltas[i] = -positions[i]
                    else:
                        p = exec_prices[i]
                        if np.isfinite(p) and p > 0.0 and exec_equity > 0.0:
                            deltas[i] = ((w * exec_equity) / p) - positions[i]
                        else:
                            deltas[i] = 0.0

                traded_notional = 0.0

                # Pass 1: 严格先卖后买
                for i in range(n_symbols):
                    d = deltas[i]
                    if d < 0.0:
                        b_vol = volume[t, i] if has_volume else np.nan
                        filled, fprice, fee, cash = execute_trade_jit(
                            cash,
                            positions,
                            available_positions,
                            avg_costs,
                            i,
                            -1,
                            -d,
                            exec_prices[i],
                            can_buy[t, i],
                            can_sell[t, i],
                            b_vol,
                            commission_rate,
                            min_commission,
                            stamp_duty_rate,
                            slippage,
                            lot_size,
                            max_volume_ratio,
                            enable_t1,
                        )
                        if filled > 0.0:
                            if trade_count == t_steps.size:
                                t_steps, t_syms, t_sides, t_shares, t_prices, t_fees = (
                                    _grow_trade_buffers(
                                        t_steps, t_syms, t_sides, t_shares, t_prices, t_fees
                                    )
                                )
                            t_steps[trade_count] = t
                            t_syms[trade_count] = i
                            t_sides[trade_count] = -1
                            t_shares[trade_count] = filled
                            t_prices[trade_count] = fprice
                            t_fees[trade_count] = fee
                            trade_count += 1
                            total_fees += fee
                            traded_notional += filled * fprice

                # Pass 2: 再买
                for i in range(n_symbols):
                    d = deltas[i]
                    if d > 0.0:
                        b_vol = volume[t, i] if has_volume else np.nan
                        filled, fprice, fee, cash = execute_trade_jit(
                            cash,
                            positions,
                            available_positions,
                            avg_costs,
                            i,
                            1,
                            d,
                            exec_prices[i],
                            can_buy[t, i],
                            can_sell[t, i],
                            b_vol,
                            commission_rate,
                            min_commission,
                            stamp_duty_rate,
                            slippage,
                            lot_size,
                            max_volume_ratio,
                            enable_t1,
                        )
                        if filled > 0.0:
                            if trade_count == t_steps.size:
                                t_steps, t_syms, t_sides, t_shares, t_prices, t_fees = (
                                    _grow_trade_buffers(
                                        t_steps, t_syms, t_sides, t_shares, t_prices, t_fees
                                    )
                                )
                            t_steps[trade_count] = t
                            t_syms[trade_count] = i
                            t_sides[trade_count] = 1
                            t_shares[trade_count] = filled
                            t_prices[trade_count] = fprice
                            t_fees[trade_count] = fee
                            trade_count += 1
                            total_fees += fee
                            traded_notional += filled * fprice

                if exec_equity > 0.0 and traded_notional > 0.0:
                    turnover[t] = 0.5 * traded_notional / exec_equity

        # 收盘盯市净值记录
        equity_curve[t] = mark_to_market_jit(cash, positions, avg_costs, ffill_close[t])
        cash_curve[t] = cash
        if record_positions:
            for i in range(n_symbols):
                pos_history[t, i] = positions[i]

    return (
        equity_curve,
        cash_curve,
        turnover,
        pos_history,
        total_fees,
        t_steps[:trade_count],
        t_syms[:trade_count],
        t_sides[:trade_count],
        t_shares[:trade_count],
        t_prices[:trade_count],
        t_fees[:trade_count],
    )


@dataclass
class BacktestResult:
    """
    回测结果容器（供 `backtest_weights` 与 `backtest_strategy` 统一返回）

    底层交易明细以紧凑 NumPy 数组存储，供绩效与 FIFO 统计零拷贝读取；
    首次访问 `.trades` 时按需构建并缓存 Polars DataFrame。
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

    # 紧凑成交明细数组（供 FIFO 统计零拷贝读取）
    _trade_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64), repr=False)
    _trade_sym_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32), repr=False)
    _trade_side: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int8), repr=False)
    _trade_shares: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), repr=False)
    _trade_price: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), repr=False)
    _trade_fee: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64), repr=False)
    _trade_adj_factor: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False
    )
    _trades_df: Optional[pl.DataFrame] = field(default=None, init=False, repr=False)

    @property
    def n_trades(self) -> int:
        return int(self._trade_steps.size)

    @property
    def total_return(self) -> float:
        if self.equity_curve.size == 0 or self.initial_cash <= 0.0:
            return 0.0
        return float(self.equity_curve[-1] / self.initial_cash - 1.0)

    @property
    def trades(self) -> pl.DataFrame:
        """按需构建并缓存 Polars 成交明细表"""
        if self._trades_df is None:
            if self._trade_steps.size == 0:
                self._trades_df = pl.DataFrame(
                    schema={
                        "step": pl.Int64,
                        "timestamp": pl.Int64,
                        "symbol": pl.String,
                        "side": pl.Int8,
                        "shares": pl.Float64,
                        "price": pl.Float64,
                        "fee": pl.Float64,
                        "value": pl.Float64,
                    }
                )
            else:
                sym_arr = np.array(self.symbols, dtype=object)
                self._trades_df = pl.DataFrame(
                    {
                        "step": self._trade_steps,
                        "timestamp": self.dates[self._trade_steps],
                        "symbol": sym_arr[self._trade_sym_idx].tolist(),
                        "side": self._trade_side,
                        "shares": self._trade_shares,
                        "price": self._trade_price,
                        "fee": self._trade_fee,
                        "value": self._trade_shares * self._trade_price,
                    }
                )
        return self._trades_df
