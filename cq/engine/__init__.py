"""
CarrotQuant Engine (cq.engine)

面向 Agent 信号发掘与轻量策略研究的防未来回测引擎。
"""

__version__ = "2.0.0"

from cq.engine.guard import LookaheadBiasError, check_lookahead
from cq.engine.kernel import BacktestConfig, BacktestResult
from cq.engine.metrics import PerformanceMetrics, analyze_backtest
from cq.engine.panel import Panel, infer_limit_masks
from cq.engine.report import (
    backtest_to_html,
    backtest_to_markdown,
    signal_to_html,
    signal_to_markdown,
)
from cq.engine.signal import (
    SignalContext,
    SignalResult,
    analyze_signal,
    generate_signal,
)
from cq.engine.strategy import BarContext, backtest_strategy
from cq.engine.tables import EventTable, FieldTable
from cq.engine.weights import backtest_weights, signals_to_weights, top_k_weights

__all__ = [
    "Panel",
    "EventTable",
    "FieldTable",
    "infer_limit_masks",
    "LookaheadBiasError",
    "check_lookahead",
    "SignalContext",
    "SignalResult",
    "generate_signal",
    "analyze_signal",
    "BacktestConfig",
    "BacktestResult",
    "backtest_weights",
    "top_k_weights",
    "signals_to_weights",
    "BarContext",
    "backtest_strategy",
    "PerformanceMetrics",
    "analyze_backtest",
    "backtest_to_markdown",
    "backtest_to_html",
    "signal_to_markdown",
    "signal_to_html",
    "__version__",
]
