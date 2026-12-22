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

from cq.engine.config import (
    BacktestConfig,
    EngineConfig,
    ReportConfig,
    _validate_engine_config,
    _validate_optional_str,
)
from cq.engine.guard import check_lookahead as _check_lookahead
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
from cq.engine.report.common import resolve_export_options
from cq.engine.result import BacktestResult
from cq.engine.signal import (
    FactorResult,
    TriggerResult,
    analyze_factor,
    analyze_triggers,
)
from cq.engine.strategy import BarContext, backtest_strategy
from cq.engine.weights import backtest_weights, signals_to_weights, top_k_weights


def _resolve_title(title: Optional[str], name: Optional[str], base_title: str) -> str:
    if title is not None:
        return title
    return f"{name} - {base_title}" if name else base_title


def _extract_backtest_config(config: Optional[EngineConfig]) -> Optional[BacktestConfig]:
    cfg = _validate_engine_config(config)
    return cfg.backtest if cfg is not None else None


def _extract_report_config(config: Optional[EngineConfig]) -> Optional[ReportConfig]:
    cfg = _validate_engine_config(config)
    return cfg.report if cfg is not None else None


def _resolve_signal_cfg(
    config: Optional[EngineConfig],
    panel: Panel,
) -> tuple[BacktestConfig, str]:
    """校验 EngineConfig 并解析信号路由共享的 BacktestConfig 与时区（未指定时沿用 panel.tz）。"""
    bt_cfg = _extract_backtest_config(config) or BacktestConfig()
    eff_tz = (
        bt_cfg.tz
        if bt_cfg.tz is not None
        else (panel.tz if isinstance(panel, Panel) and panel.tz else "UTC")
    )
    return bt_cfg, eff_tz


def _resolve_signal_matrix(
    signal: Union[np.ndarray, Callable[[Panel], np.ndarray]],
    panel: Panel,
    *,
    check_lookahead: bool,
    sample_steps: int,
) -> np.ndarray:
    """将向量化信号函数 fn(panel) 或既有 (T, N) 矩阵统一解析为待评估矩阵"""
    if callable(signal):
        if not isinstance(panel, Panel):
            raise TypeError(f"panel 必须为 Panel 实例，实际为 {type(panel).__name__}。")
        if check_lookahead:
            return _check_lookahead(signal, panel, sample_steps=sample_steps)
        return np.asarray(signal(panel.readonly_view()))
    return signal


class FactorRun:
    """连续因子研究运行句柄（封装 FactorResult 与统一渲染/归档能力）"""

    __slots__ = ("_result", "_name", "_raw_factor")

    def __init__(
        self,
        result: FactorResult,
        *,
        name: Optional[str] = None,
        raw_factor: Optional[np.ndarray] = None,
    ) -> None:
        self._result = result
        self._name = _validate_optional_str(name, "name")
        self._raw_factor = raw_factor

    @property
    def name(self) -> Optional[str]:
        """可选运行/策略命名（供 report.json metadata.name 与默认报告标题使用）"""
        return self._name

    @property
    def result(self) -> FactorResult:
        """底层强类型因子评估结果 (`FactorResult`)"""
        return self._result

    def to_markdown(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> str:
        """生成面向 Agent / 终端的 Markdown 因子研究报告"""
        return factor_to_markdown(
            self._result,
            config=_extract_report_config(config),
            path=path,
            title=_resolve_title(title, self._name, "Factor Analysis Report"),
        )

    def to_json(
        self,
        *,
        path: Optional[Union[str, Path]] = None,
        indent: int = 2,
    ) -> str:
        """生成统一 4 段信封 (metadata/metrics/tables/warnings) 的 JSON 因子摘要"""
        return factor_to_json(self._result, name=self._name, path=path, indent=indent)

    def to_html(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> str:
        """生成单文件离线交互式 HTML 因子研究报告"""
        return factor_to_html(
            self._result,
            config=_extract_report_config(config),
            path=path,
            title=_resolve_title(title, self._name, "Factor Analysis Report"),
        )

    def export(
        self,
        directory: Optional[Union[str, Path]] = None,
        *,
        config: Optional[EngineConfig] = None,
        name: Optional[str] = None,
        raw_factor: Optional[np.ndarray] = None,
        raw_dtype: Literal["float32", "float64"] = "float32",
        save_raw: bool = True,
        title: Optional[str] = None,
    ) -> Dict[str, Path]:
        """按显式目录或 `EngineConfig` 归档完整因子摘要与明细产物（默认自动附带原始 factor.parquet）"""
        out_dir, report_cfg, fmt, eff_name = resolve_export_options(
            directory,
            _extract_report_config(config),
            name=name,
            run_name=self._name,
            report_type="factor",
            base_dir=config._base_dir if config is not None else None,
        )
        eff_raw = raw_factor if raw_factor is not None else (self._raw_factor if save_raw else None)
        return export_factor_bundle(
            self._result,
            out_dir,
            config=report_cfg,
            data_format=fmt,
            raw_factor=eff_raw,
            raw_dtype=raw_dtype,
            name=eff_name,
            title=_resolve_title(title, eff_name, "Factor Analysis Report"),
        )

    def __repr__(self) -> str:
        return (
            f"FactorRun(n_steps={self._result.n_steps}, "
            f"n_symbols={self._result.n_symbols}, "
            f"horizons={self._result.horizons})"
        )


class TriggerRun:
    """离散触发研究运行句柄（封装 TriggerResult 与统一渲染/归档能力）"""

    __slots__ = ("_result", "_name")

    def __init__(self, result: TriggerResult, *, name: Optional[str] = None) -> None:
        self._result = result
        self._name = _validate_optional_str(name, "name")

    @property
    def name(self) -> Optional[str]:
        """可选运行/策略命名（供 report.json metadata.name 与默认报告标题使用）"""
        return self._name

    @property
    def result(self) -> TriggerResult:
        """底层强类型离散触发评估结果 (`TriggerResult`)"""
        return self._result

    def to_markdown(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> str:
        """生成面向 Agent / 终端的 Markdown 触发信号报告"""
        return trigger_to_markdown(
            self._result,
            config=_extract_report_config(config),
            path=path,
            title=_resolve_title(title, self._name, "Trigger Signal Report"),
        )

    def to_json(
        self,
        *,
        path: Optional[Union[str, Path]] = None,
        indent: int = 2,
    ) -> str:
        """生成统一 4 段信封 (metadata/metrics/tables/warnings) 的 JSON 触发信号摘要"""
        return trigger_to_json(self._result, name=self._name, path=path, indent=indent)

    def to_html(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> str:
        """生成单文件离线交互式 HTML 触发信号报告"""
        return trigger_to_html(
            self._result,
            config=_extract_report_config(config),
            path=path,
            title=_resolve_title(title, self._name, "Trigger Signal Report"),
        )

    def export(
        self,
        directory: Optional[Union[str, Path]] = None,
        *,
        config: Optional[EngineConfig] = None,
        name: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Path]:
        """按显式目录或 `EngineConfig` 归档完整触发信号摘要与明细产物"""
        out_dir, report_cfg, fmt, eff_name = resolve_export_options(
            directory,
            _extract_report_config(config),
            name=name,
            run_name=self._name,
            report_type="trigger",
            base_dir=config._base_dir if config is not None else None,
        )
        return export_trigger_bundle(
            self._result,
            out_dir,
            config=report_cfg,
            data_format=fmt,
            name=eff_name,
            title=_resolve_title(title, eff_name, "Trigger Signal Report"),
        )

    def __repr__(self) -> str:
        return (
            f"TriggerRun(total_triggers={self._result.total_triggers}, "
            f"horizons={self._result.horizons})"
        )


class BacktestRun:
    """策略回测运行句柄（封装 BacktestResult、按需绩效归因与统一渲染/归档能力）"""

    __slots__ = ("_result", "_metrics", "_metrics_explicit", "_metrics_rf", "_name")

    def __init__(self, result: BacktestResult, *, name: Optional[str] = None) -> None:
        self._result = result
        self._metrics: Optional[PerformanceMetrics] = None
        self._metrics_explicit: bool = False
        self._metrics_rf: Optional[float] = None
        self._name = _validate_optional_str(name, "name")

    @property
    def name(self) -> Optional[str]:
        """可选运行/策略命名（供 report.json metadata.name 与默认报告标题使用）"""
        return self._name

    @property
    def result(self) -> BacktestResult:
        """底层回测原始结果 (`BacktestResult`)"""
        return self._result

    def _ensure_metrics(self, report_cfg: Optional[ReportConfig] = None) -> PerformanceMetrics:
        """惰性计算并缓存绩效指标；仅按实际参与计算的 risk_free_rate 判重，避免无关渲染字段变更触发重算。"""
        if self._metrics is None:
            self._metrics = analyze_backtest(self._result, config=report_cfg)
            self._metrics_rf = float(report_cfg.risk_free_rate) if report_cfg is not None else 0.0
        elif not self._metrics_explicit and report_cfg is not None:
            eff_rf = float(report_cfg.risk_free_rate)
            if eff_rf != self._metrics_rf:
                self._metrics = analyze_backtest(self._result, config=report_cfg)
                self._metrics_rf = eff_rf
        return self._metrics

    @property
    def metrics(self) -> PerformanceMetrics:
        """回测绩效指标（首次访问时按默认 `ReportConfig()` 计算；或沿用此前传入的 `config.report` / 显式 `analyze()` 结果）"""
        return self._ensure_metrics(None)

    def analyze(
        self,
        *,
        config: Optional[EngineConfig] = None,
        benchmark: Optional[np.ndarray] = None,
    ) -> PerformanceMetrics:
        """使用自定义 `EngineConfig` 或外部基准序列重新计算并缓存绩效指标"""
        report_cfg = _extract_report_config(config)
        self._metrics = analyze_backtest(
            self._result,
            config=report_cfg,
            benchmark=benchmark,
        )
        self._metrics_explicit = True
        self._metrics_rf = float(report_cfg.risk_free_rate) if report_cfg is not None else 0.0
        return self._metrics

    def to_markdown(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> str:
        """生成面向 Agent / 终端的 Markdown 回测报告"""
        report_cfg = _extract_report_config(config)
        return backtest_to_markdown(
            self._result,
            self._ensure_metrics(report_cfg),
            config=report_cfg,
            path=path,
            title=_resolve_title(title, self._name, "Backtest Report"),
        )

    def to_json(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        indent: int = 2,
    ) -> str:
        """生成统一 4 段信封 (metadata/metrics/tables/warnings) 的 JSON 回测摘要"""
        report_cfg = _extract_report_config(config)
        return backtest_to_json(
            self._result,
            self._ensure_metrics(report_cfg),
            name=self._name,
            path=path,
            indent=indent,
        )

    def to_html(
        self,
        *,
        config: Optional[EngineConfig] = None,
        path: Optional[Union[str, Path]] = None,
        title: Optional[str] = None,
    ) -> str:
        """生成单文件离线交互式 HTML 回测报告"""
        report_cfg = _extract_report_config(config)
        return backtest_to_html(
            self._result,
            self._ensure_metrics(report_cfg),
            config=report_cfg,
            path=path,
            title=_resolve_title(title, self._name, "Backtest Report"),
        )

    def export(
        self,
        directory: Optional[Union[str, Path]] = None,
        *,
        config: Optional[EngineConfig] = None,
        name: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Path]:
        """按显式目录或 `EngineConfig` 归档完整回测摘要与明细产物"""
        report_in = _extract_report_config(config)
        out_dir, report_cfg, fmt, eff_name = resolve_export_options(
            directory,
            report_in,
            name=name,
            run_name=self._name,
            report_type="backtest",
            base_dir=config._base_dir if config is not None else None,
        )
        return export_backtest_bundle(
            self._result,
            out_dir,
            self._ensure_metrics(report_in),
            config=report_cfg,
            data_format=fmt,
            name=eff_name,
            title=_resolve_title(title, eff_name, "Backtest Report"),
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
        factor: Union[np.ndarray, Callable[[Panel], np.ndarray]],
        panel: Panel,
        *,
        config: Optional[EngineConfig] = None,
        horizons: Sequence[int] = (1, 5, 10, 20),
        quantiles: int = 5,
        respect_tradable: bool = True,
        name: Optional[str] = None,
        check_lookahead: bool = True,
        sample_steps: int = 5,
    ) -> FactorRun:
        """评估连续横截面因子（freq/matching_mode/tz 统一取自 config，未传 tz 时沿用 panel.tz；支持矩阵或函数 fn(panel)）"""
        bt_cfg, eff_tz = _resolve_signal_cfg(config, panel)
        factor_mat = _resolve_signal_matrix(
            factor, panel, check_lookahead=check_lookahead, sample_steps=sample_steps
        )
        return FactorRun(
            analyze_factor(
                factor_mat,
                panel,
                horizons=horizons,
                quantiles=quantiles,
                entry=bt_cfg.matching_mode,
                respect_tradable=respect_tradable,
                freq=bt_cfg.freq,
                tz=eff_tz,
            ),
            name=name,
            raw_factor=factor_mat,
        )


class _TriggerNamespace:
    """离散事件触发研究路线统一入口 (`cqe.trigger`)"""

    @staticmethod
    def run(
        triggers: Union[np.ndarray, Callable[[Panel], np.ndarray]],
        panel: Panel,
        *,
        config: Optional[EngineConfig] = None,
        horizons: Sequence[int] = (1, 5, 10, 20),
        respect_tradable: bool = True,
        name: Optional[str] = None,
        check_lookahead: bool = True,
        sample_steps: int = 5,
    ) -> TriggerRun:
        """评估离散触发信号（-1/0/+1 或 bool；matching_mode/tz 统一取自 config，未传 tz 时沿用 panel.tz）"""
        bt_cfg, eff_tz = _resolve_signal_cfg(config, panel)
        triggers_mat = _resolve_signal_matrix(
            triggers, panel, check_lookahead=check_lookahead, sample_steps=sample_steps
        )
        return TriggerRun(
            analyze_triggers(
                triggers_mat,
                panel,
                horizons=horizons,
                entry=bt_cfg.matching_mode,
                respect_tradable=respect_tradable,
                tz=eff_tz,
            ),
            name=name,
        )


class _BacktestNamespace:
    """策略回测研究路线统一入口 (`cqe.backtest`)"""

    @staticmethod
    def weights(
        weights: Union[np.ndarray, Callable[[Panel], np.ndarray]],
        panel: Panel,
        *,
        config: Optional[EngineConfig] = None,
        normalize: bool = False,
        name: Optional[str] = None,
        check_lookahead: bool = True,
        sample_steps: int = 5,
    ) -> BacktestRun:
        """向量化目标权重回测（支持权重矩阵或函数 fn(panel)，函数默认执行防未来校验），返回 `BacktestRun` 句柄"""
        # 先校验 config，避免非法入参时白跑 check_lookahead 与全量信号计算
        bt_cfg = _extract_backtest_config(config)
        weights_mat = _resolve_signal_matrix(
            weights, panel, check_lookahead=check_lookahead, sample_steps=sample_steps
        )
        return BacktestRun(
            backtest_weights(
                weights_mat,
                panel,
                config=bt_cfg,
                normalize=normalize,
            ),
            name=name,
        )

    @staticmethod
    def strategy(
        on_bar: Callable[[BarContext], None],
        panel: Panel,
        *,
        config: Optional[EngineConfig] = None,
        name: Optional[str] = None,
    ) -> BacktestRun:
        """逐 Bar 事件循环策略回测，返回 `BacktestRun` 句柄"""
        return BacktestRun(
            backtest_strategy(on_bar, panel, config=_extract_backtest_config(config)),
            name=name,
        )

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
