"""
顶层领域门面与统一运行句柄 (cq.engine.api)

位于依赖 DAG 最顶层，单向聚合 `signal/`、`weights`、`strategy`、`metrics/` 与 `report/`，
为三条研究路线提供统一单入口命名空间与结果句柄：
- `factor`: 连续横截面因子研究 (`cqe.factor.run(...) -> FactorRun`)
- `trigger`: 离散事件触发研究 (`cqe.trigger.run(...) -> TriggerRun`)
- `backtest`: 策略回测研究 (`cqe.backtest.weights(...) / strategy(...) -> BacktestRun`)
"""

from pathlib import Path
from typing import Callable, Dict, Literal, Optional, Sequence, Union
import numpy as np

from cq.engine.config import BacktestConfig, MetricsConfig, ReportConfig
from cq.engine.metrics import PerformanceMetrics, analyze_backtest
from cq.engine.panel import Panel
from cq.engine.report import (
    backtest_to_html,
    backtest_to_json,
    backtest_to_markdown,
    export_backtest_bundle,
    export_factor_bundle,
    export_trigger_bundle,
    factor_to_html,
    factor_to_json,
    factor_to_markdown,
    trigger_to_html,
    trigger_to_json,
    trigger_to_markdown,
)
from cq.engine.result import BacktestResult
from cq.engine.signal import (
    FactorResult,
    TriggerResult,
    analyze_factor,
    analyze_triggers,
)
from cq.engine.strategy import BarContext, backtest_strategy
from cq.engine.weights import backtest_weights, signals_to_weights, top_k_weights


class FactorRun:
    """连续因子研究运行句柄（封装 FactorResult 与统一渲染/归档能力）"""

    __slots__ = ("_result",)

    def __init__(self, result: FactorResult) -> None:
        self._result = result

    @property
    def result(self) -> FactorResult:
        """底层强类型因子评估结果 (`FactorResult`)"""
        return self._result

    def to_markdown(
        self,
        *,
        config: Optional[ReportConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: str = "Factor Analysis Report",
    ) -> str:
        """生成面向 Agent / 终端的 Markdown 因子研究报告"""
        return factor_to_markdown(self._result, config=config, path=path, title=title)

    def to_json(
        self,
        *,
        path: Optional[Union[str, Path]] = None,
        indent: int = 2,
    ) -> str:
        """生成带 schema_version 信封的结构化 JSON 因子摘要"""
        return factor_to_json(self._result, path=path, indent=indent)

    def to_html(
        self,
        *,
        config: Optional[ReportConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: str = "Factor Analysis Report",
    ) -> str:
        """生成单文件离线交互式 HTML 因子研究报告"""
        return factor_to_html(self._result, config=config, path=path, title=title)

    def export(
        self,
        directory: Union[str, Path],
        *,
        config: Optional[ReportConfig] = None,
        data_format: Literal["csv", "json", "parquet"] = "csv",
        raw_factor: Optional[np.ndarray] = None,
        raw_dtype: Literal["float32", "float64"] = "float32",
        title: str = "Factor Analysis Report",
    ) -> Dict[str, Path]:
        """一键归档因子摘要三件套（MD/JSON/HTML）+ 逐日序列明细 + 可选原始因子矩阵"""
        return export_factor_bundle(
            self._result,
            directory,
            config=config,
            data_format=data_format,
            raw_factor=raw_factor,
            raw_dtype=raw_dtype,
            title=title,
        )

    def __repr__(self) -> str:
        return (
            f"FactorRun(n_steps={self._result.n_steps}, "
            f"n_symbols={self._result.n_symbols}, "
            f"horizons={self._result.horizons})"
        )


class TriggerRun:
    """离散触发研究运行句柄（封装 TriggerResult 与统一渲染/归档能力）"""

    __slots__ = ("_result",)

    def __init__(self, result: TriggerResult) -> None:
        self._result = result

    @property
    def result(self) -> TriggerResult:
        """底层强类型离散触发评估结果 (`TriggerResult`)"""
        return self._result

    def to_markdown(
        self,
        *,
        config: Optional[ReportConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: str = "Trigger Signal Report",
    ) -> str:
        """生成面向 Agent / 终端的 Markdown 触发信号报告"""
        return trigger_to_markdown(self._result, config=config, path=path, title=title)

    def to_json(
        self,
        *,
        path: Optional[Union[str, Path]] = None,
        indent: int = 2,
    ) -> str:
        """生成带 schema_version 信封的结构化 JSON 触发信号摘要"""
        return trigger_to_json(self._result, path=path, indent=indent)

    def to_html(
        self,
        *,
        config: Optional[ReportConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: str = "Trigger Signal Report",
    ) -> str:
        """生成单文件离线交互式 HTML 触发信号报告"""
        return trigger_to_html(self._result, config=config, path=path, title=title)

    def export(
        self,
        directory: Union[str, Path],
        *,
        config: Optional[ReportConfig] = None,
        data_format: Literal["csv", "json", "parquet"] = "csv",
        title: str = "Trigger Signal Report",
    ) -> Dict[str, Path]:
        """一键归档触发信号摘要三件套（MD/JSON/HTML）+ 逐笔事件/频次明细"""
        return export_trigger_bundle(
            self._result,
            directory,
            config=config,
            data_format=data_format,
            title=title,
        )

    def __repr__(self) -> str:
        return (
            f"TriggerRun(total_triggers={self._result.total_triggers}, "
            f"horizons={self._result.horizons})"
        )


class BacktestRun:
    """策略回测运行句柄（封装 BacktestResult、按需绩效归因与统一渲染/归档能力）"""

    __slots__ = ("_result", "_metrics")

    def __init__(self, result: BacktestResult) -> None:
        self._result = result
        self._metrics: Optional[PerformanceMetrics] = None

    @property
    def result(self) -> BacktestResult:
        """底层回测原始结果 (`BacktestResult`)"""
        return self._result

    @property
    def metrics(self) -> PerformanceMetrics:
        """回测绩效指标（首次访问时按默认 `MetricsConfig()` 惰性计算并缓存）"""
        if self._metrics is None:
            self._metrics = analyze_backtest(self._result)
        return self._metrics

    def analyze(
        self,
        *,
        config: Optional[MetricsConfig] = None,
        benchmark: Optional[np.ndarray] = None,
    ) -> PerformanceMetrics:
        """使用自定义 `MetricsConfig` 或外部基准序列重新计算并缓存绩效指标"""
        self._metrics = analyze_backtest(self._result, config=config, benchmark=benchmark)
        return self._metrics

    def to_markdown(
        self,
        *,
        config: Optional[ReportConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: str = "Backtest Report",
    ) -> str:
        """生成面向 Agent / 终端的 Markdown 回测报告"""
        return backtest_to_markdown(
            self._result, self.metrics, config=config, path=path, title=title
        )

    def to_json(
        self,
        *,
        path: Optional[Union[str, Path]] = None,
        indent: int = 2,
    ) -> str:
        """生成带 schema_version 信封的结构化 JSON 回测摘要"""
        return backtest_to_json(self._result, self.metrics, path=path, indent=indent)

    def to_html(
        self,
        *,
        config: Optional[ReportConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: str = "Backtest Report",
    ) -> str:
        """生成单文件离线交互式 HTML 回测报告"""
        return backtest_to_html(
            self._result, self.metrics, config=config, path=path, title=title
        )

    def export(
        self,
        directory: Union[str, Path],
        *,
        config: Optional[ReportConfig] = None,
        data_format: Literal["csv", "json", "parquet"] = "csv",
        title: str = "Backtest Report",
    ) -> Dict[str, Path]:
        """一键归档回测摘要三件套（MD/JSON/HTML）+ 净值/成交/回合/持仓明细"""
        return export_backtest_bundle(
            self._result,
            directory,
            self.metrics,
            config=config,
            data_format=data_format,
            title=title,
        )

    def __repr__(self) -> str:
        final_eq = (
            float(self._result.equity_curve[-1])
            if self._result.equity_curve.size > 0
            else float(self._result.initial_cash)
        )
        return (
            f"BacktestRun(n_steps={len(self._result.dates)}, "
            f"n_symbols={len(self._result.symbols)}, "
            f"final_equity={final_eq:,.2f})"
        )


class _FactorNamespace:
    """连续因子研究路线统一入口 (`cqe.factor`)"""

    @staticmethod
    def run(
        factor: np.ndarray,
        panel: Panel,
        *,
        horizons: Sequence[int] = (1, 5, 10, 20),
        quantiles: int = 5,
        entry: Literal["open", "close"] = "open",
        respect_tradable: bool = True,
        freq: str = "1d",
        annualization_factor: Optional[float] = None,
        tz: str = "UTC",
    ) -> FactorRun:
        """评估连续横截面因子并返回 `FactorRun` 句柄"""
        return FactorRun(
            analyze_factor(
                factor,
                panel,
                horizons=horizons,
                quantiles=quantiles,
                entry=entry,
                respect_tradable=respect_tradable,
                freq=freq,
                annualization_factor=annualization_factor,
                tz=tz,
            )
        )


class _TriggerNamespace:
    """离散事件触发研究路线统一入口 (`cqe.trigger`)"""

    @staticmethod
    def run(
        triggers: np.ndarray,
        panel: Panel,
        *,
        horizons: Sequence[int] = (1, 5, 10, 20),
        entry: Literal["open", "close"] = "open",
        respect_tradable: bool = True,
        tz: str = "UTC",
    ) -> TriggerRun:
        """评估离散触发信号（-1/0/+1 或 bool）并返回 `TriggerRun` 句柄"""
        return TriggerRun(
            analyze_triggers(
                triggers,
                panel,
                horizons=horizons,
                entry=entry,
                respect_tradable=respect_tradable,
                tz=tz,
            )
        )


class _BacktestNamespace:
    """策略回测研究路线统一入口 (`cqe.backtest`)"""

    @staticmethod
    def weights(
        weights: np.ndarray,
        panel: Panel,
        *,
        config: Optional[BacktestConfig] = None,
        normalize: bool = False,
    ) -> BacktestRun:
        """向量化目标权重矩阵回测，返回 `BacktestRun` 句柄"""
        return BacktestRun(
            backtest_weights(weights, panel, config=config, normalize=normalize)
        )

    @staticmethod
    def strategy(
        on_bar: Callable[[BarContext], None],
        panel: Panel,
        *,
        config: Optional[BacktestConfig] = None,
    ) -> BacktestRun:
        """逐 Bar 事件循环策略回测，返回 `BacktestRun` 句柄"""
        return BacktestRun(backtest_strategy(on_bar, panel, config=config))

    @staticmethod
    def top_k_weights(
        score: np.ndarray,
        k: int,
        *,
        rebalance_every: int = 1,
        ascending: bool = False,
    ) -> np.ndarray:
        """从连续打分矩阵构造 Top-K 等权目标权重矩阵"""
        return top_k_weights(score, k, rebalance_every=rebalance_every, ascending=ascending)

    @staticmethod
    def signals_to_weights(
        signals: np.ndarray,
        *,
        max_positions: Optional[int] = None,
    ) -> np.ndarray:
        """将离散多头触发信号（> 0）转换为等权目标权重矩阵"""
        return signals_to_weights(signals, max_positions=max_positions)


factor = _FactorNamespace()
trigger = _TriggerNamespace()
backtest = _BacktestNamespace()
