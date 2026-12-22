"""
CarrotQuant Engine (cq.engine)

面向 Agent 信号发掘与轻量策略研究的防未来回测引擎。
"""

from cq.engine.version import __version__

from cq.engine.api import (
    BacktestRun,
    FactorRun,
    TriggerRun,
    backtest,
    factor,
    trigger,
)
from cq.engine.config import (
    ENGINE_CONFIG_ENV,
    BacktestConfig,
    BenchmarkConfig,
    DataConfig,
    EngineConfig,
    ReportConfig,
    load_config,
)
from cq.engine.guard import LookaheadBiasError, check_lookahead
from cq.engine.io import load_panel
from cq.engine.matrix import Matrix
from cq.engine.metrics import PerformanceMetrics
from cq.engine.panel import Panel
from cq.engine.panel_ops import infer_limit_masks
from cq.engine.result import BacktestResult
from cq.engine.signal import (
    FactorResult,
    SignalContext,
    TriggerResult,
    generate_signal,
)
from cq.engine.strategy import BarContext
from cq.engine.tables import EventTable, FieldTable

__all__ = [
    # 数据底座
    "Panel",
    "Matrix",
    "EventTable",
    "FieldTable",
    "infer_limit_masks",
    # 防未来与信号编写
    "LookaheadBiasError",
    "check_lookahead",
    "SignalContext",
    "generate_signal",
    "BarContext",
    # 统一配置中心与可选数据加载
    "ENGINE_CONFIG_ENV",
    "EngineConfig",
    "DataConfig",
    "BenchmarkConfig",
    "BacktestConfig",
    "ReportConfig",
    "load_config",
    "load_panel",
    # 三条研究路线统一入口
    "factor",
    "trigger",
    "backtest",
    # 句柄与结果类型
    "FactorRun",
    "TriggerRun",
    "BacktestRun",
    "FactorResult",
    "TriggerResult",
    "BacktestResult",
    "PerformanceMetrics",
    "__version__",
]
