"""
信号生成与无资金统计评估包 (cq.engine.signal)

纯净统一导出接口（零业务逻辑）：
- 状态机信号生成：`SignalContext`、`generate_signal`
- 连续横截面因子评估：`FactorResult`、`analyze_factor`
- 离散事件触发评估：`TriggerResult`、`analyze_triggers`
"""

from cq.engine.signal.common import SignalContext, generate_signal
from cq.engine.signal.factor import FactorResult, analyze_factor
from cq.engine.signal.trigger import TriggerResult, analyze_triggers

__all__ = [
    "SignalContext",
    "generate_signal",
    "FactorResult",
    "analyze_factor",
    "TriggerResult",
    "analyze_triggers",
]
