"""
目标权重矩阵回测与权重构造工具 (cq.engine.weights)

单向复用 `cq.engine.kernel` 中的 Numba 撮合内核与 `BacktestResult` 容器。

语义契约：
- 0.0 表示主动清仓；
- NaN 表示不调仓（Hold，维持现有持仓不变）；
- 默认 normalize=False，单行权重和 > 1.0 + 1e-6 立即报错，禁止隐式缩仓。
"""

from typing import Literal, Optional
import numpy as np

from cq.engine.kernel import (
    BacktestConfig,
    BacktestResult,
    _EMPTY_2D,
    _validate_and_normalize_weights_jit,
    resolve_backtest_config,
    run_weights_jit,
)
from cq.engine.panel import Panel, is_real_numeric_or_bool
from cq.engine.time_utils import timestamps_to_day_keys


def backtest_weights(
    weights: np.ndarray,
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
    normalize: bool = False,
    record_positions: Optional[bool] = None,
) -> BacktestResult:
    """
    全市场目标权重矩阵向量化回测。

    Args:
        weights: (T, N) 浮点目标仓位权重矩阵。
            - 0.0 表示主动清仓；
            - NaN 表示不调仓（Hold，维持现有持仓不变）；
            - 非负数值表示目标占总权益比例（现货多头，拒绝负权重）。
        panel: 统一行情数据面板。
        config: 可选 `BacktestConfig` 配置对象（所有默认值定义于 `BacktestConfig`）。
            若同时传入扁平关键字参数，将覆盖 `config` 中对应项。
        normalize: 超仓保护策略；False 时单行权重和 > 1.0 + 1e-6 立即报错，True 时按比例缩放至 1.0。
    """
    if not isinstance(normalize, bool):
        raise TypeError(f"normalize 必须为 bool，实际为 {type(normalize).__name__}。")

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

    raw_w = np.asarray(weights)
    if raw_w.ndim != 2 or raw_w.shape != panel.shape:
        raise ValueError(f"weights 形状必须为 {panel.shape}，实际为 {raw_w.shape}。")
    if not (np.issubdtype(raw_w.dtype, np.floating) or np.issubdtype(raw_w.dtype, np.integer)):
        raise TypeError(f"weights 必须为实数数值数组，实际 dtype={raw_w.dtype}。")

    w_mat = np.ascontiguousarray(raw_w, dtype=np.float64)
    err_code, err_row, err_val, w_mat = _validate_and_normalize_weights_jit(w_mat, normalize)
    if err_code == 1:
        raise ValueError("weights 不能包含 inf/-inf，请仅使用有限非负权重或 NaN(Hold)。")
    if err_code == 2:
        raise ValueError("weights 仅支持现货多头非负权重（>= 0.0）或 NaN(Hold)，检测到负权重。")
    if err_code == 3:
        raise ValueError(
            f"weights 在第 {err_row} 步的总权重为 {err_val:.6f} > 1.0。"
            "如需自动按比例缩放，请显式传入 normalize=True。"
        )

    has_vol = panel.volume is not None
    vol_arr = panel.volume if has_vol else _EMPTY_2D
    has_adj = panel.adj_factors is not None
    adj_arr = panel.adj_factors if has_adj else _EMPTY_2D
    day_keys = np.ascontiguousarray(timestamps_to_day_keys(panel.dates, cfg.tz), dtype=np.int64)

    (
        equity_curve,
        cash_curve,
        turnover,
        pos_history,
        total_fees,
        t_steps,
        t_syms,
        t_sides,
        t_shares,
        t_prices,
        t_fees,
    ) = run_weights_jit(
        w_mat,
        day_keys,
        panel.open,
        panel.close,
        panel.ffill_close,
        panel.can_buy,
        panel.can_sell,
        vol_arr,
        has_vol,
        adj_arr,
        has_adj,
        float(cfg.initial_cash),
        cfg.matching_mode == "open",
        float(cfg.commission_rate),
        float(cfg.min_commission),
        float(cfg.stamp_duty_rate),
        float(cfg.slippage),
        int(cfg.lot_size),
        float(cfg.max_volume_ratio),
        cfg.enable_t1,
        cfg.record_positions,
    )

    t_adj_factors = (
        np.ascontiguousarray(panel.adj_factors[t_steps, t_syms], dtype=np.float64)
        if (has_adj and t_steps.size > 0)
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
        positions_history=pos_history if cfg.record_positions else None,
        benchmark=panel.benchmark,
        config=cfg.to_dict(route="weights", normalize=normalize),
        _trade_steps=t_steps,
        _trade_sym_idx=t_syms,
        _trade_side=t_sides,
        _trade_shares=t_shares,
        _trade_price=t_prices,
        _trade_fee=t_fees,
        _trade_adj_factor=t_adj_factors,
    )


def top_k_weights(
    score: np.ndarray,
    k: int,
    *,
    rebalance_every: int = 1,
    ascending: bool = False,
) -> np.ndarray:
    """
    将 (T, N) 因子得分矩阵转为等权 Top-K 目标权重矩阵。

    非调仓日填充 NaN（Hold 维持原仓位）；调仓日对有限值排名前 m=min(k, n_valid) 的标的
    赋予 1/m 权重，其余标的赋予 0.0（主动清仓）。并列得分按标的索引稳定排序。
    """
    raw = np.asarray(score)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"score 必须为非空 2D 数组，实际形状: {raw.shape}。")
    if not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        raise TypeError(f"score 必须为实数数值数组，实际 dtype={raw.dtype}。")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k 必须为 >= 1 的整数，实际为 {k!r}。")
    if (
        isinstance(rebalance_every, bool)
        or not isinstance(rebalance_every, (int, np.integer))
        or int(rebalance_every) < 1
    ):
        raise ValueError(f"rebalance_every 必须为 >= 1 的整数，实际为 {rebalance_every!r}。")

    k_int = int(k)
    step_int = int(rebalance_every)
    s_mat = np.asarray(raw, dtype=np.float64)
    if np.any(np.isinf(s_mat)):
        raise ValueError("score 不能包含 inf/-inf，缺失值请使用 NaN。")
    n_steps, n_symbols = s_mat.shape
    out = np.full((n_steps, n_symbols), np.nan, dtype=np.float64)

    for t in range(0, n_steps, step_int):
        row = s_mat[t]
        out[t, :] = 0.0
        valid_idx = np.flatnonzero(np.isfinite(row))
        if valid_idx.size == 0:
            continue
        valid_vals = row[valid_idx]
        order = np.argsort(valid_vals if ascending else -valid_vals, kind="mergesort")
        m = k_int if k_int < valid_idx.size else valid_idx.size
        selected = valid_idx[order[:m]]
        out[t, selected] = 1.0 / float(m)

    return out


def signals_to_weights(
    signals: np.ndarray,
    *,
    max_positions: Optional[int] = None,
) -> np.ndarray:
    """
    将 (T, N) 离散/布尔信号矩阵转为等权多头目标权重矩阵。

    语义映射：
    - 整行全 NaN -> 全 NaN（Hold，不调仓）；
    - 元素 > 0（或 True）-> 入选等权多头（若指定 max_positions，按信号值降序、索引稳定截断）；
    - 元素 <= 0（或 False）-> 0.0（主动清仓）；
    - 非全 NaN 行中的局部 NaN -> 保留 NaN（该标的 Hold）。
    """
    raw = np.asarray(signals)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"signals 必须为非空 2D 数组，实际形状: {raw.shape}。")
    if not is_real_numeric_or_bool(raw.dtype):
        raise TypeError(f"signals 必须为实数数值或布尔数组，实际 dtype={raw.dtype}。")
    if max_positions is not None and (
        isinstance(max_positions, bool)
        or not isinstance(max_positions, (int, np.integer))
        or int(max_positions) < 1
    ):
        raise ValueError(f"max_positions 必须为 >= 1 的整数或 None，实际为 {max_positions!r}。")

    sig_mat = np.asarray(raw, dtype=np.float64)
    if np.any(np.isinf(sig_mat)):
        raise ValueError("signals 不能包含 inf/-inf，缺失/不调仓请使用 NaN。")
    n_steps, n_symbols = sig_mat.shape
    out = np.full((n_steps, n_symbols), np.nan, dtype=np.float64)

    if max_positions is None:
        # 向量化快路径：无持仓数上限时零 Python 逐行循环
        finite_mask = np.isfinite(sig_mat)
        pos_mask = finite_mask & (sig_mat > 0.0)
        pos_counts = np.sum(pos_mask, axis=1)
        out[finite_mask] = 0.0
        has_pos = pos_counts > 0
        if np.any(has_pos):
            weights_per_row = np.where(has_pos, 1.0 / np.where(has_pos, pos_counts, 1), 0.0)
            out = np.where(pos_mask, weights_per_row[:, None], out)
        return out

    cap = int(max_positions)
    for t in range(n_steps):
        row = sig_mat[t]
        finite_mask = np.isfinite(row)
        if not np.any(finite_mask):
            continue
        out[t, finite_mask] = 0.0
        pos_idx = np.flatnonzero(finite_mask & (row > 0.0))
        if pos_idx.size == 0:
            continue
        if pos_idx.size > cap:
            order = np.argsort(-row[pos_idx], kind="mergesort")
            pos_idx = pos_idx[order[:cap]]
        out[t, pos_idx] = 1.0 / float(pos_idx.size)

    return out
