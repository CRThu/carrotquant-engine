"""
信号模块共享原语与状态机信号生成 (cq.engine.signal.common)

单点维护连续因子与离散触发共享的底层契约：
- `SignalContext` / `generate_signal`: 物理 [:step+1] 只读隔离的循环状态机信号生成器
- `_entry_tradable_mask` / `_compute_forward_returns`: 与撮合引擎严格同源的入场过滤与远期收益矩阵
- `_validate_signal_matrix` / `_validate_common_params`: 统一输入强校验
"""

from typing import Callable, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from cq.engine.context import _BaseStepContext
from cq.engine.panel import Panel
from cq.engine.panel_ops import is_real_numeric_or_bool
from cq.engine.time_utils import validate_tz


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


def _validate_signal_matrix(signal: np.ndarray, panel: Panel, name: str) -> np.ndarray:
    """校验输入矩阵形状与数值/布尔类型，返回 C-Contiguous float64 数组"""
    if not isinstance(panel, Panel):
        raise TypeError(f"panel 必须为 Panel 实例，实际为 {type(panel).__name__}。")
    sig_raw = np.asarray(signal)
    if sig_raw.ndim != 2 or sig_raw.shape != panel.shape:
        raise ValueError(
            f"{name} 形状必须与 panel.shape={panel.shape} 一致，实际为 {sig_raw.shape}。"
        )
    if not is_real_numeric_or_bool(sig_raw.dtype):
        raise TypeError(f"{name} 必须为实数或布尔类型数组，实际 dtype={sig_raw.dtype}。")
    return np.ascontiguousarray(sig_raw, dtype=np.float64)


def _validate_common_params(
    horizons: Sequence[int],
    entry: Literal["open", "close"],
    tz: str,
) -> Tuple[int, ...]:
    """统一校验 entry、tz 与正整数 horizons（自动去重升序）"""
    if entry not in ("open", "close"):
        raise ValueError(f"entry 必须为 'open' 或 'close'，实际为: {entry!r}")
    validate_tz(tz)

    if not horizons:
        raise ValueError("horizons 不能为空。")
    parsed: List[int] = []
    for h in horizons:
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or int(h) < 1:
            raise ValueError(f"horizons 中每一项都必须为正整数，非法项: {h!r}")
        parsed.append(int(h))
    return tuple(sorted(set(parsed)))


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
        self._set_step(step)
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
