"""
回测绩效评估包 (cq.engine.metrics)

- `fifo.py`: Numba O(M) 单趟 FIFO 成交配对内核
- `attribution.py`: 回撤、滚动夏普、费前毛净值、分期表、基准归因、IS/OOS、MFE/ExitTiming 与标的归因
- `core.py`: `PerformanceMetrics` 容器与 `analyze_backtest` 主入口
"""

from cq.engine.metrics.attribution import (
    compute_drawdown_series,
    compute_gross_nav,
    compute_rolling_sharpe,
)
from cq.engine.metrics.core import PerformanceMetrics, analyze_backtest
from cq.engine.metrics.fifo import fifo_trade_stats_jit

__all__ = [
    "PerformanceMetrics",
    "analyze_backtest",
    "compute_drawdown_series",
    "compute_gross_nav",
    "compute_rolling_sharpe",
    "fifo_trade_stats_jit",
]
