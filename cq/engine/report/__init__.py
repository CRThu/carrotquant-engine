"""
双受众回测、因子与触发信号报表生成器包 (cq.engine.report)

纯净统一导出接口（零业务逻辑）。
"""

from cq.engine.report.backtest import (
    backtest_to_html,
    backtest_to_json,
    backtest_to_markdown,
    export_backtest_bundle,
)
from cq.engine.report.common import ReportConfig
from cq.engine.report.factor import (
    export_factor_bundle,
    factor_to_html,
    factor_to_json,
    factor_to_markdown,
)
from cq.engine.report.trigger import (
    export_trigger_bundle,
    trigger_to_html,
    trigger_to_json,
    trigger_to_markdown,
)

__all__ = [
    "ReportConfig",
    "backtest_to_markdown",
    "backtest_to_json",
    "backtest_to_html",
    "export_backtest_bundle",
    "factor_to_markdown",
    "factor_to_json",
    "factor_to_html",
    "export_factor_bundle",
    "trigger_to_markdown",
    "trigger_to_json",
    "trigger_to_html",
    "export_trigger_bundle",
]
