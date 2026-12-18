"""
统一强类型配置中心 (cq.engine.config)

单点权威定义（SSOT）全引擎 4 个不可变配置模型：
1. `BacktestConfig`: 撮合模式、交易成本、滑点、T+1 时区与持仓记录；
2. `MetricsConfig`: 绩效无风险利率、频率/时区覆盖、MFE/ExitTiming/标的归因/分期表开关；
3. `ReportConfig`: 主题、滚动窗口、图表降采样与大类（Tab 级）报表开关（默认全开，提供 `compact()` 预设）；
4. `EngineConfig`: 顶层聚合根，组合 `backtest` / `metrics` / `report`，支持单文件 JSON/YAML 复现整条研究流水线。
"""

from dataclasses import dataclass, field, fields as dataclass_fields
import json
from pathlib import Path
from typing import Any, ClassVar, Dict, Literal, Mapping, Optional, Type, TypeVar, Union
import numpy as np
import yaml

from cq.engine.time_utils import resolve_annualization_factor, validate_tz

_T = TypeVar("_T", bound="_SerializableConfig")


def _write_config_text(text: str, path: Optional[Union[str, Path]]) -> str:
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def _normalize_value(val: Any) -> Any:
    """将嵌套配置与 NumPy 标量递归归一化为原生 Python 类型，确保 JSON/YAML 序列化零异常"""
    if isinstance(val, _SerializableConfig):
        return val.to_dict()
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    return val


def _validate_finite_float(
    val: Any,
    name: str,
    *,
    min_val: Optional[float] = None,
    strict_min: bool = False,
    max_val: Optional[float] = None,
    strict_max: bool = False,
) -> None:
    """强类型校验有限浮点字段，拒绝 bool、字符串、None 与 NaN/Inf"""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} 必须为有限数值，实际为 {val!r}。")
    fval = float(val)
    if not np.isfinite(fval):
        raise ValueError(f"{name} 必须为有限数值，实际为 {val!r}。")
    if min_val is not None:
        if (strict_min and fval <= min_val) or (not strict_min and fval < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} 必须满足 {op} {min_val}，实际为 {val!r}。")
    if max_val is not None:
        if (strict_max and fval >= max_val) or (not strict_max and fval > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} 必须满足 {op} {max_val}，实际为 {val!r}。")


def _validate_int(val: Any, name: str, *, min_val: int = 1) -> None:
    """强类型校验整数下界，拒绝 bool 与非整数类型"""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < min_val:
        raise ValueError(f"{name} 必须为 >= {min_val} 的整数，实际为 {val!r}。")


def _validate_bool(val: Any, name: str) -> None:
    if not isinstance(val, bool):
        raise TypeError(f"{name} 必须为 bool，实际为 {type(val).__name__}。")


class _SerializableConfig:
    """配置模型共享序列化基类（DRY SSOT：统一 dict / JSON / YAML 读写与 Fail-Fast 键校验）"""

    _IGNORED_META_KEYS: ClassVar[frozenset[str]] = frozenset()

    def to_dict(self, **extra: Any) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            f.name: _normalize_value(getattr(self, f.name))
            for f in dataclass_fields(self)  # type: ignore[arg-type]
        }
        d.update(extra)
        return d

    @classmethod
    def from_dict(cls: Type[_T], data: Mapping[str, Any]) -> _T:
        if not isinstance(data, Mapping):
            raise TypeError(f"config 字典必须为 Mapping，实际为 {type(data).__name__}。")
        valid_keys = {f.name for f in dataclass_fields(cls)}  # type: ignore[arg-type]
        filtered = {k: v for k, v in data.items() if k not in cls._IGNORED_META_KEYS}
        unknown = set(filtered.keys()) - valid_keys
        if unknown:
            raise ValueError(f"{cls.__name__} 包含未知配置键: {sorted(unknown)}")
        return cls(**filtered)  # type: ignore[return-value]

    def to_json(self, path: Optional[Union[str, Path]] = None, *, indent: int = 2) -> str:
        """序列化为 JSON 字符串，可选写入文件"""
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)
        return _write_config_text(text, path)

    @classmethod
    def from_json(cls: Type[_T], text: str) -> _T:
        """从 JSON 文本反序列化构建配置（读取文件请使用 `from_file`）"""
        if not isinstance(text, str):
            raise TypeError(f"text 必须为 JSON 字符串，实际为 {type(text).__name__}。")
        return cls.from_dict(json.loads(text))

    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> str:
        """序列化为 YAML 字符串，可选写入文件"""
        text = yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)
        return _write_config_text(text, path)

    @classmethod
    def from_yaml(cls: Type[_T], text: str) -> _T:
        """从 YAML 文本反序列化构建配置（读取文件请使用 `from_file`）"""
        if not isinstance(text, str):
            raise TypeError(f"text 必须为 YAML 字符串，实际为 {type(text).__name__}。")
        parsed = yaml.safe_load(text)
        return cls.from_dict({} if parsed is None else parsed)

    @classmethod
    def from_file(cls: Type[_T], path: Union[str, Path]) -> _T:
        """按文件扩展名（.json / .yaml / .yml）加载配置文件"""
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix == ".json":
            return cls.from_json(p.read_text(encoding="utf-8"))
        if suffix in (".yaml", ".yml"):
            return cls.from_yaml(p.read_text(encoding="utf-8"))
        raise ValueError(
            f"不支持的配置文件扩展名 {p.suffix!r}，仅支持 '.json'、'.yaml'、'.yml'。"
        )


@dataclass(frozen=True)
class BacktestConfig(_SerializableConfig):
    """回测配置单一事实来源（SSOT，支持直接传参或从 JSON/YAML/dict 反序列化）"""

    # BacktestResult.config 附带的执行元字段，反序列化为 BacktestConfig 时安全忽略
    _IGNORED_META_KEYS: ClassVar[frozenset[str]] = frozenset({"route", "normalize"})

    initial_cash: float = 1_000_000.0
    matching_mode: Literal["open", "close"] = "open"
    commission_rate: float = 0.0003
    min_commission: float = 5.0
    stamp_duty_rate: float = 0.0005
    slippage: float = 0.0002
    lot_size: int = 100
    max_volume_ratio: float = 0.1
    enable_t1: bool = True
    freq: str = "1d"
    tz: str = "UTC"
    record_positions: bool = True

    def __post_init__(self) -> None:
        _validate_finite_float(self.initial_cash, "initial_cash", min_val=0.0, strict_min=True)
        if self.matching_mode not in ("open", "close"):
            raise ValueError(
                f"matching_mode 必须为 'open' 或 'close'，实际为 '{self.matching_mode}'。"
            )
        _validate_finite_float(self.commission_rate, "commission_rate", min_val=0.0)
        _validate_finite_float(self.min_commission, "min_commission", min_val=0.0)
        _validate_finite_float(self.stamp_duty_rate, "stamp_duty_rate", min_val=0.0)
        _validate_finite_float(
            self.slippage, "slippage", min_val=0.0, max_val=1.0, strict_max=True
        )
        _validate_int(self.lot_size, "lot_size", min_val=1)
        _validate_finite_float(self.max_volume_ratio, "max_volume_ratio", min_val=0.0)
        _validate_bool(self.enable_t1, "enable_t1")
        resolve_annualization_factor(self.freq)
        validate_tz(self.tz)
        _validate_bool(self.record_positions, "record_positions")


@dataclass(frozen=True)
class MetricsConfig(_SerializableConfig):
    """绩效评估配置（默认全开，支持代码构造与 JSON/YAML 文件复用）"""

    risk_free_rate: float = 0.0
    freq: Optional[str] = None
    annualization_factor: Optional[float] = None
    tz: Optional[str] = None
    enable_mfe: bool = True
    enable_exit_timing: bool = True
    exit_timing_steps: int = 10
    enable_symbol_attribution: bool = True
    enable_period_tables: bool = True
    split_date: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_finite_float(self.risk_free_rate, "risk_free_rate")
        if self.freq is not None:
            resolve_annualization_factor(self.freq)
        if self.annualization_factor is not None:
            resolve_annualization_factor("1d", self.annualization_factor)
        if self.tz is not None:
            validate_tz(self.tz)
        if self.split_date is not None and (
            not isinstance(self.split_date, str) or not self.split_date.strip()
        ):
            raise ValueError(
                f"split_date 必须为非空日期字符串或 None，实际为 {self.split_date!r}。"
            )
        for flag_name in (
            "enable_mfe",
            "enable_exit_timing",
            "enable_symbol_attribution",
            "enable_period_tables",
        ):
            _validate_bool(getattr(self, flag_name), flag_name)
        _validate_int(self.exit_timing_steps, "exit_timing_steps", min_val=1)


_REPORT_SECTION_FIELDS = (
    "overview",
    "bt_curves",
    "bt_trades",
    "bt_positions",
    "bt_periods",
    "factor_ic",
    "factor_quantiles",
    "factor_quality",
    "trigger_event",
    "trigger_quality",
    "trigger_periods",
)


@dataclass(frozen=True)
class ReportConfig(_SerializableConfig):
    """报表渲染配置（按大类 / Tab 级 bool 开关，支持 JSON/YAML 复用与 `compact()` 极简预设）"""

    theme: Literal["light", "dark"] = "light"
    rolling_window: int = 60
    top_n_symbols: int = 10
    max_chart_points: int = 500

    # 通用与三类报告大类（Tab 级）开关
    overview: bool = True
    bt_curves: bool = True
    bt_trades: bool = True
    bt_positions: bool = True
    bt_periods: bool = True
    factor_ic: bool = True
    factor_quantiles: bool = True
    factor_quality: bool = True
    trigger_event: bool = True
    trigger_quality: bool = True
    trigger_periods: bool = True

    def __post_init__(self) -> None:
        if self.theme not in ("light", "dark"):
            raise ValueError(f"theme 必须为 'light' 或 'dark'，实际为 {self.theme!r}。")
        _validate_int(self.rolling_window, "rolling_window", min_val=2)
        _validate_int(self.top_n_symbols, "top_n_symbols", min_val=1)
        _validate_int(self.max_chart_points, "max_chart_points", min_val=10)
        for sec_name in _REPORT_SECTION_FIELDS:
            _validate_bool(getattr(self, sec_name), f"ReportConfig.{sec_name}")

    @classmethod
    def compact(cls, *, theme: Literal["light", "dark"] = "light") -> "ReportConfig":
        """极简核心视图预设：保留概览与核心主 Tab，关闭次级钻取 Tab"""
        return cls(
            theme=theme,
            overview=True,
            bt_curves=True,
            bt_trades=False,
            bt_positions=False,
            bt_periods=False,
            factor_ic=True,
            factor_quantiles=True,
            factor_quality=False,
            trigger_event=True,
            trigger_quality=False,
            trigger_periods=False,
        )


@dataclass(frozen=True)
class EngineConfig(_SerializableConfig):
    """顶层研究流水线配置聚合根（SSOT），单份 JSON/YAML 复现整条研究流水线"""

    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.backtest, BacktestConfig):
            raise TypeError(
                f"backtest 必须为 BacktestConfig 实例，实际为 {type(self.backtest).__name__}。"
            )
        if not isinstance(self.metrics, MetricsConfig):
            raise TypeError(
                f"metrics 必须为 MetricsConfig 实例，实际为 {type(self.metrics).__name__}。"
            )
        if not isinstance(self.report, ReportConfig):
            raise TypeError(
                f"report 必须为 ReportConfig 实例，实际为 {type(self.report).__name__}。"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EngineConfig":
        if not isinstance(data, Mapping):
            raise TypeError(f"config 字典必须为 Mapping，实际为 {type(data).__name__}。")
        sub_types: Dict[str, Type[_SerializableConfig]] = {
            "backtest": BacktestConfig,
            "metrics": MetricsConfig,
            "report": ReportConfig,
        }
        unknown = set(data.keys()) - set(sub_types.keys())
        if unknown:
            raise ValueError(f"EngineConfig 包含未知顶层配置键: {sorted(unknown)}")
        kwargs: Dict[str, Any] = {}
        for key, sub_cls in sub_types.items():
            raw = data.get(key)
            if raw is None:
                kwargs[key] = sub_cls()
            elif isinstance(raw, sub_cls):
                kwargs[key] = raw
            else:
                kwargs[key] = sub_cls.from_dict(raw)
        return cls(**kwargs)
