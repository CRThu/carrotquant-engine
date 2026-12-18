"""
防未来函数截断自检守卫 (cq.engine.guard)

提供面向向量化信号函数与权重函数的通用前缀截断一致性检验：
对全量只读 Panel 产出的输出矩阵与多个截断子面板 `panel.slice(cutoff)` 产出的输出矩阵
进行逐元素比对（含 NaN 位置一致性），一旦发现未来数据泄漏立即抛出 `LookaheadBiasError`。
"""

from typing import Callable
import numpy as np

from cq.engine.panel import Panel
from cq.engine.panel_ops import is_real_numeric_or_bool


class LookaheadBiasError(ValueError):
    """检测到未来函数泄漏时抛出的强类型异常"""

    def __init__(
        self,
        message: str,
        *,
        cutoff: int,
        step: int,
        symbol: str,
        full_value: float,
        truncated_value: float,
    ) -> None:
        super().__init__(message)
        self.cutoff = cutoff
        self.step = step
        self.symbol = symbol
        self.full_value = full_value
        self.truncated_value = truncated_value


def _as_numeric_2d(arr: object, expected_shape: tuple[int, int], label: str) -> np.ndarray:
    """校验函数返回值为实数/布尔型 2D 矩阵，并统一转为 float64 便于精确比对"""
    mat = np.asarray(arr)
    if mat.ndim != 2 or mat.shape != expected_shape:
        raise ValueError(
            f"{label} 返回矩阵形状必须为 {expected_shape}，实际为 {mat.shape}。"
        )
    if not is_real_numeric_or_bool(mat.dtype):
        raise TypeError(
            f"{label} 返回矩阵必须为实数或布尔类型，实际 dtype={mat.dtype}。"
        )
    return np.asarray(mat, dtype=np.float64)


def check_lookahead(
    fn: Callable[[Panel], np.ndarray],
    panel: Panel,
    *,
    sample_steps: int = 5,
    min_step: int = 1,
    atol: float = 1e-10,
    rtol: float = 1e-7,
) -> np.ndarray:
    """
    向量化函数前缀截断防未来检验（适用于信号函数与权重函数）。

    原理：对合法因果函数 fn，在任意截断点 cutoff ∈ [min_step, T-1] 处，
    `fn(panel.slice(cutoff))` 必须与 `fn(panel)[:cutoff]` 逐元素一致（含 NaN 位置）。
    校验全程传入只读视图 `panel.readonly_view()` 并持有独立的 `full_out` 副本，
    杜绝原地篡改型函数绕过检测或污染原面板。

    Args:
        fn: 接受 Panel 并返回 (T, N) 实数/布尔矩阵的函数。
        panel: 完整数据面板。
        sample_steps: 抽样截断检查次数（均布覆盖 [min_step, T-1]，必含 T-1）。
        min_step: 最小截断长度（默认 1，可调大以跳过极短窗口下不支持的算子）。
        atol: 绝对误差容限。
        rtol: 相对误差容限。

    Returns:
        全量 `fn(panel)` 的 (T, N) float64 独立输出矩阵，避免调用方重复计算。

    Raises:
        LookaheadBiasError: 任一截断点存在数值或 NaN 位置偏差时抛出。
        ValueError / TypeError: 参数非法、函数试图原地修改只读面板或返回值不合规时抛出。
    """
    if panel.n_steps < 2:
        raise ValueError(
            f"panel 至少需要 2 个时间步才能执行截断未来函数检验，实际 T={panel.n_steps}。"
        )
    if isinstance(sample_steps, bool) or not isinstance(sample_steps, int) or sample_steps < 1:
        raise ValueError(f"sample_steps 必须为正整数，实际为: {sample_steps}")
    if isinstance(min_step, bool) or not isinstance(min_step, int) or not (1 <= min_step < panel.n_steps):
        raise ValueError(
            f"min_step 必须满足 1 <= min_step < {panel.n_steps}，实际为: {min_step}"
        )
    if not np.isfinite(atol) or atol < 0.0:
        raise ValueError(f"atol 必须为非负有限数，实际为: {atol}")
    if not np.isfinite(rtol) or rtol < 0.0:
        raise ValueError(f"rtol 必须为非负有限数，实际为: {rtol}")

    # 传入零拷贝只读 Panel 并强制 copy full_out，彻底阻断原地篡改绕过与原面板污染
    ro_panel = panel.readonly_view()
    full_out = _as_numeric_2d(fn(ro_panel), panel.shape, "fn(panel)").copy()

    max_cutoffs = panel.n_steps - min_step
    num_points = min(sample_steps, max_cutoffs)
    if num_points == 1:
        # 即使 sample_steps=1 也强制检验 T-1，保证必测末尾截断以捕获 shift(-1) 类泄漏
        cutoffs = [panel.n_steps - 1]
    else:
        base_cutoffs = [
            int(c)
            for c in np.unique(
                np.linspace(min_step, panel.n_steps - 1, num=num_points, dtype=np.int64)
            )
        ]
        # 针对定期调仓/稀疏信号：从活跃非 NaN 输出步中额外选取 step+1 作为截断点，消除等距抽样漏检盲区
        active_steps = np.flatnonzero(np.any(np.isfinite(full_out), axis=1))
        active_cutoffs = active_steps + 1
        active_cutoffs = active_cutoffs[
            (active_cutoffs >= min_step) & (active_cutoffs <= panel.n_steps - 1)
        ]
        cutoff_set = set(base_cutoffs)
        if active_cutoffs.size > 0:
            n_active_pick = min(num_points, int(active_cutoffs.size))
            pick_idx = np.unique(
                np.linspace(0, active_cutoffs.size - 1, num=n_active_pick, dtype=np.int64)
            )
            for c in active_cutoffs[pick_idx]:
                cutoff_set.add(int(c))
        cutoffs = sorted(cutoff_set)

    for cutoff in cutoffs:
        # 始终从原始未暴露给回调的 panel 切片，防止回调重绑 ro_panel 属性或篡改 symbols 列表绕过检验
        sub_panel = panel.slice(cutoff).readonly_view()
        trunc_out = _as_numeric_2d(
            fn(sub_panel),
            (cutoff, panel.n_symbols),
            f"fn(panel.slice({cutoff}))",
        )
        full_prefix = full_out[:cutoff]

        # equal_nan=True 确保 NaN 与有限值不匹配，NaN 与 NaN 视为一致
        close_mask = np.isclose(
            full_prefix, trunc_out, rtol=rtol, atol=atol, equal_nan=True
        )
        if not np.all(close_mask):
            bad_t, bad_s = np.argwhere(~close_mask)[0]
            step_idx = int(bad_t)
            sym_idx = int(bad_s)
            sym = panel.symbols[sym_idx]
            f_val = float(full_prefix[step_idx, sym_idx])
            t_val = float(trunc_out[step_idx, sym_idx])
            raise LookaheadBiasError(
                f"检测到未来函数泄漏：在截断长度 cutoff={cutoff} 处，"
                f"step={step_idx}, symbol='{sym}' 的全量输出 ({f_val}) "
                f"与截断输出 ({t_val}) 不一致。",
                cutoff=cutoff,
                step=step_idx,
                symbol=sym,
                full_value=f_val,
                truncated_value=t_val,
            )
        del trunc_out, close_mask

    return full_out
