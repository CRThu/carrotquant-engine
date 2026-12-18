"""
CarrotQuant Engine 核心热路径性能基准 (examples/benchmark.py)

聚焦 4 个热路径场景 × 2 条执行路线（向量化 vs 循环），在全市场 5000 标的 × 250 根 Bar 下
实测吞吐率（M cells/s，1 cell = 1 条 (bar, symbol) 行情节点，已预热 Numba JIT）。

运行方式：
    uv run python examples/benchmark.py
"""

import statistics
import time
from typing import Callable
import numpy as np

import cq.engine as cqe


def _build_panel(n_steps: int, n_symbols: int, seed: int = 42) -> cqe.Panel:
    rng = np.random.default_rng(seed)
    dates = 1_704_067_200_000 + np.arange(n_steps, dtype=np.int64) * 86_400_000
    symbols = [f"sh.{600000 + i:06d}" for i in range(n_symbols)]
    rets = rng.normal(0.0005, 0.02, size=(n_steps, n_symbols))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(n_steps, n_symbols)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = rng.uniform(500_000.0, 5_000_000.0, size=(n_steps, n_symbols))
    return cqe.Panel(
        dates=dates,
        symbols=symbols,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )


def _cells_per_sec(total_cells: int, fn: Callable[[], object], repeats: int = 5) -> str:
    fn()  # 单项预热
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    sec = statistics.median(samples)
    m_cells_s = (total_cells / sec) / 1e6 if sec > 0.0 else 0.0
    return f"{m_cells_s:,.1f}M cells/s"


def _warmup() -> None:
    p = _build_panel(30, 10, seed=1)
    w = cqe.backtest.top_k_weights(p.adj_close, k=3, rebalance_every=5)
    cqe.backtest.weights(w, p)
    cqe.backtest.strategy(lambda ctx: ctx.order_target_weights(w[ctx.step]), p)


def main() -> None:
    _warmup()
    n_steps, n_symbols = 250, 5000
    total_cells = n_steps * n_symbols
    panel = _build_panel(n_steps, n_symbols)

    zero_vec = np.zeros(n_symbols, dtype=np.float64)
    nan_weights = np.full(panel.shape, np.nan, dtype=np.float64)

    def mom_vec(p: cqe.Panel) -> np.ndarray:
        out = np.full(p.shape, np.nan, dtype=np.float64)
        if p.n_steps > 20:
            out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
        return out

    score = mom_vec(panel)
    weights = cqe.backtest.top_k_weights(score, k=20, rebalance_every=5)

    sig_empty_vec = _cells_per_sec(total_cells, lambda: np.zeros(panel.shape, dtype=np.float64))
    sig_empty_loop = _cells_per_sec(total_cells, lambda: cqe.generate_signal(lambda ctx: zero_vec, panel))

    sig_mom_vec = _cells_per_sec(total_cells, lambda: mom_vec(panel))
    sig_mom_loop = _cells_per_sec(
        total_cells,
        lambda: cqe.generate_signal(
            lambda ctx: ctx.adj_close[-1] / ctx.adj_close[-21] - 1.0 if ctx.step >= 20 else zero_vec,
            panel,
        ),
    )

    bt_empty_vec = _cells_per_sec(total_cells, lambda: cqe.backtest.weights(nan_weights, panel))
    bt_empty_loop = _cells_per_sec(total_cells, lambda: cqe.backtest.strategy(lambda ctx: None, panel))

    bt_mom_vec = _cells_per_sec(total_cells, lambda: cqe.backtest.weights(weights, panel))
    bt_mom_loop = _cells_per_sec(
        total_cells,
        lambda: cqe.backtest.strategy(lambda ctx: ctx.order_target_weights(weights[ctx.step]), panel),
    )

    print(f"\n### 热路径性能基准 (T={n_steps} × N={n_symbols} = {total_cells:,} cells)\n")
    print("| 场景 | 向量化路线 | 循环路线 |")
    print("| :--- | ---: | ---: |")
    print(f"| 信号 — 空载 | {sig_empty_vec} | {sig_empty_loop} |")
    print(f"| 信号 — 简单（20D 动量） | {sig_mom_vec} | {sig_mom_loop} |")
    print(f"| 回测 — 空载 | {bt_empty_vec} | {bt_empty_loop} |")
    print(f"| 回测 — 简单（5D Top-20） | {bt_mom_vec} | {bt_mom_loop} |")


if __name__ == "__main__":
    main()
