"""
统一强类型配置中心 (cq.engine.config)

单点权威定义（SSOT）全引擎 3 段极简不可变配置模型与顶层聚合根：
1. `DataConfig`（含可选 `BenchmarkConfig`）：`cqdata_config`、全局默认源或精确表名映射 `source`
   与可选基准参考线 `benchmark`（主表与复权表由策略显式传入 `load_panel()`，零重复表名）；
2. `BacktestConfig`：撮合模式、双边等率手续费、滑点、T+1、频率/时区与研究起止日期；
3. `ReportConfig`：导出目录、明细格式、主题、无风险利率与展示密度参数；
4. `EngineConfig`：顶层聚合根，仅包含 `data` / `backtest` / `report` 三段，支持单文件
   JSON/YAML 加载（`load_config()`），无冗余 `tables` 字典与隐式默认市场。
"""

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import date as dt_date, datetime as dt_datetime
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Dict, Literal, Mapping, Optional, Tuple, Type, TypeVar, Union
import numpy as np
import yaml

from cq.engine.time_utils import resolve_annualization_factor, validate_tz

ENGINE_CONFIG_ENV: str = "CQENGINE_CONFIG"
EXPORT_SUMMARY_FORMATS: Tuple[Literal["markdown", "json", "html"], ...] = (
    "markdown",
    "json",
    "html",
)
ExportSummaryFormat = Literal["markdown", "json", "html"]
ExportDataFormat = Literal["csv", "json", "parquet"]
_VALID_EXPORT_DATA_FORMATS: Tuple[ExportDataFormat, ...] = ("csv", "json", "parquet")

_T = TypeVar("_T", bound="_SerializableConfig")


def resolve_config_path(
    raw_path: Union[str, Path],
    base_dir: Optional[Path] = None,
) -> Path:
    """将配置中的路径解析为绝对路径：绝对路径原样返回，相对路径以配置文件所在目录（或 CWD）为锚点"""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    anchor = base_dir if base_dir is not None else Path.cwd()
    return (anchor / p).resolve()


def _write_config_text(text: str, path: Optional[Union[str, Path]]) -> str:
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def _normalize_value(val: Any) -> Any:
    """将嵌套配置、不可变映射、元组与 NumPy 标量递归归一化为原生 Python 类型"""
    if isinstance(val, _SerializableConfig):
        return val.to_dict()
    if isinstance(val, AbcMapping):
        return {str(k): _normalize_value(v) for k, v in val.items()}
    if isinstance(val, tuple):
        return [_normalize_value(v) for v in val]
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
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < min_val:
        raise ValueError(f"{name} 必须为 >= {min_val} 的整数，实际为 {val!r}。")


def _validate_bool(val: Any, name: str) -> None:
    if not isinstance(val, bool):
        raise TypeError(f"{name} 必须为 bool，实际为 {type(val).__name__}。")


def _validate_non_empty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} 必须为非空字符串，实际为 {val!r}。")
    return val.strip()


def _validate_optional_str(val: Any, name: str) -> Optional[str]:
    if val is None:
        return None
    return _validate_non_empty_str(val, name)


def _normalize_source_cfg(val: Any) -> Optional[Union[str, Mapping[str, str]]]:
    """将 data.source 归一化为单源字符串、精确表全名映射（只读）或 None（无默认兜底/前缀推导）"""
    if val is None:
        return None
    if isinstance(val, str):
        return _validate_non_empty_str(val, "data.source")
    if isinstance(val, AbcMapping):
        out: Dict[str, str] = {}
        for k, v in val.items():
            clean_k = _validate_non_empty_str(k, "data.source 键名").lower()
            out[clean_k] = _validate_non_empty_str(v, f"data.source[{clean_k!r}]")
        return MappingProxyType(out)
    raise TypeError(
        f"data.source 必须为字符串、映射或 None，实际为 {type(val).__name__}。"
    )


def _validate_optional_date_str(val: Any, name: str) -> Optional[str]:
    """兼容 YAML 未加引号的 YYYY-MM-DD（yaml.safe_load 解析为 datetime.date）归一化为 ISO 字符串。"""
    if val is None:
        return None
    if isinstance(val, dt_datetime):
        return val.isoformat()
    if isinstance(val, dt_date):
        return val.isoformat()
    return _validate_non_empty_str(val, name)


class _SerializableConfig:
    """配置模型共享序列化基类（DRY SSOT：统一 dict / JSON / YAML 读写与 Fail-Fast 键校验）"""

    _IGNORED_META_KEYS: ClassVar[frozenset[str]] = frozenset()

    def to_dict(self, **extra: Any) -> Dict[str, Any]:
        # 仅序列化对外配置字段，排除 _base_dir 等非 init 内部运行时元数据
        d: Dict[str, Any] = {
            f.name: _normalize_value(getattr(self, f.name))
            for f in dataclass_fields(self)  # type: ignore[arg-type]
            if f.init
        }
        d.update(extra)
        return d

    @classmethod
    def from_dict(cls: Type[_T], data: Mapping[str, Any]) -> _T:
        if not isinstance(data, Mapping):
            raise TypeError(f"config 字典必须为 Mapping，实际为 {type(data).__name__}。")
        valid_keys = {f.name for f in dataclass_fields(cls) if f.init}  # type: ignore[arg-type]
        filtered = {k: v for k, v in data.items() if k not in cls._IGNORED_META_KEYS}
        unknown = set(filtered.keys()) - valid_keys
        if unknown:
            raise ValueError(f"{cls.__name__} 包含未知配置键: {sorted(unknown)}")
        return cls(**filtered)  # type: ignore[return-value]

    def to_json(self, path: Optional[Union[str, Path]] = None, *, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)
        return _write_config_text(text, path)

    @classmethod
    def from_json(cls: Type[_T], text: str) -> _T:
        if not isinstance(text, str):
            raise TypeError(f"text 必须为 JSON 字符串，实际为 {type(text).__name__}。")
        return cls.from_dict(json.loads(text))

    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> str:
        text = yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)
        return _write_config_text(text, path)

    @classmethod
    def from_yaml(cls: Type[_T], text: str) -> _T:
        if not isinstance(text, str):
            raise TypeError(f"text 必须为 YAML 字符串，实际为 {type(text).__name__}。")
        parsed = yaml.safe_load(text)
        return cls.from_dict({} if parsed is None else parsed)

    @classmethod
    def from_file(cls: Type[_T], path: Union[str, Path]) -> _T:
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
class BenchmarkConfig(_SerializableConfig):
    """可选 1D 基准参考线配置（不混入主表股票池）"""

    table: str
    symbol: str
    source: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "table", _validate_non_empty_str(self.table, "data.benchmark.table")
        )
        object.__setattr__(
            self, "symbol", _validate_non_empty_str(self.symbol, "data.benchmark.symbol")
        )
        object.__setattr__(
            self, "source", _validate_optional_str(self.source, "data.benchmark.source")
        )


@dataclass(frozen=True)
class DataConfig(_SerializableConfig):
    """数据源与可选基准配置（表与复权由策略显式传入 load_panel，零重复表名）"""

    cqdata_config: Optional[str] = None
    source: Optional[Union[str, Mapping[str, str]]] = None
    benchmark: Optional[BenchmarkConfig] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "cqdata_config",
            _validate_optional_str(self.cqdata_config, "data.cqdata_config"),
        )
        object.__setattr__(self, "source", _normalize_source_cfg(self.source))
        if self.benchmark is not None and not isinstance(self.benchmark, BenchmarkConfig):
            raise TypeError(
                f"data.benchmark 必须为 BenchmarkConfig 实例或 None，实际为 {type(self.benchmark).__name__}。"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DataConfig":
        if not isinstance(data, Mapping):
            raise TypeError(f"config 字典必须为 Mapping，实际为 {type(data).__name__}。")
        valid_keys = {f.name for f in dataclass_fields(cls) if f.init}  # type: ignore[arg-type]
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"DataConfig 包含未知配置键: {sorted(unknown)}")
        raw_bench = data.get("benchmark")
        bench_obj: Optional[BenchmarkConfig]
        if raw_bench is None:
            bench_obj = None
        elif isinstance(raw_bench, BenchmarkConfig):
            bench_obj = raw_bench
        else:
            bench_obj = BenchmarkConfig.from_dict(raw_bench)
        kwargs: Dict[str, Any] = {k: v for k, v in data.items() if k != "benchmark"}
        kwargs["benchmark"] = bench_obj
        return cls(**kwargs)


@dataclass(frozen=True)
class BacktestConfig(_SerializableConfig):
    """回测撮合与交易成本配置（同时作为 freq / tz / 起止日期唯一事实来源）"""

    _IGNORED_META_KEYS: ClassVar[frozenset[str]] = frozenset({"route", "normalize"})

    initial_cash: float = 1_000_000.0
    matching_mode: Literal["open", "close"] = "open"
    commission_rate: float = 0.0003
    slippage: float = 0.0002
    max_volume_ratio: float = 0.1
    enable_t1: bool = True
    freq: str = "1d"
    tz: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    def __post_init__(self) -> None:
        _validate_finite_float(self.initial_cash, "initial_cash", min_val=0.0, strict_min=True)
        if self.matching_mode not in ("open", "close"):
            raise ValueError(
                f"matching_mode 必须为 'open' 或 'close'，实际为 '{self.matching_mode}'。"
            )
        _validate_finite_float(
            self.commission_rate, "commission_rate", min_val=0.0, max_val=1.0, strict_max=True
        )
        _validate_finite_float(
            self.slippage, "slippage", min_val=0.0, max_val=1.0, strict_max=True
        )
        _validate_finite_float(self.max_volume_ratio, "max_volume_ratio", min_val=0.0)
        _validate_bool(self.enable_t1, "enable_t1")
        resolve_annualization_factor(self.freq)
        if self.tz is not None:
            tz_clean = _validate_non_empty_str(self.tz, "tz")
            validate_tz(tz_clean)
            object.__setattr__(self, "tz", tz_clean)
        object.__setattr__(
            self, "start_date", _validate_optional_date_str(self.start_date, "start_date")
        )
        object.__setattr__(
            self, "end_date", _validate_optional_date_str(self.end_date, "end_date")
        )


@dataclass(frozen=True)
class ReportConfig(_SerializableConfig):
    """统一评估、报表渲染与导出配置（合并原 metrics / report / export）"""

    dir: Optional[str] = None
    data_format: ExportDataFormat = "parquet"
    theme: Literal["light", "dark"] = "light"
    risk_free_rate: float = 0.0
    rolling_window: int = 60
    top_n_symbols: int = 10
    max_chart_points: int = 500

    def __post_init__(self) -> None:
        object.__setattr__(self, "dir", _validate_optional_str(self.dir, "report.dir"))
        if self.data_format not in _VALID_EXPORT_DATA_FORMATS:
            raise ValueError(
                f"report.data_format 必须为 {list(_VALID_EXPORT_DATA_FORMATS)} 之一，"
                f"实际为 {self.data_format!r}。"
            )
        if self.theme not in ("light", "dark"):
            raise ValueError(f"theme 必须为 'light' 或 'dark'，实际为 {self.theme!r}。")
        _validate_finite_float(self.risk_free_rate, "risk_free_rate")
        _validate_int(self.rolling_window, "rolling_window", min_val=2)
        _validate_int(self.top_n_symbols, "top_n_symbols", min_val=1)
        _validate_int(self.max_chart_points, "max_chart_points", min_val=10)


@dataclass(frozen=True)
class EngineConfig(_SerializableConfig):
    """顶层研究流水线配置聚合根（SSOT，仅 data / backtest / report 三段）"""

    data: DataConfig = field(default_factory=DataConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    # 仅由 from_file 注入的配置文件目录锚点；不参与序列化、repr 与等价比较
    _base_dir: Optional[Path] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        for name, expected in (
            ("data", DataConfig),
            ("backtest", BacktestConfig),
            ("report", ReportConfig),
        ):
            val = getattr(self, name)
            if not isinstance(val, expected):
                raise TypeError(
                    f"{name} 必须为 {expected.__name__} 实例，实际为 {type(val).__name__}。"
                )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EngineConfig":
        if not isinstance(data, Mapping):
            raise TypeError(f"config 字典必须为 Mapping，实际为 {type(data).__name__}。")
        sub_types: Dict[str, Type[_SerializableConfig]] = {
            "data": DataConfig,
            "backtest": BacktestConfig,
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

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "EngineConfig":
        # 解析配置文件绝对父目录作为内部 _base_dir，确保跨 CWD 调用行为一致
        resolved = Path(path).resolve()
        cfg = super().from_file(resolved)
        object.__setattr__(cfg, "_base_dir", resolved.parent)
        return cfg


def _validate_engine_config(config: Optional["EngineConfig"]) -> Optional["EngineConfig"]:
    """顶层入口统一校验 EngineConfig（SSOT：None 透传，非 EngineConfig 立即抛 TypeError）"""
    if config is not None and not isinstance(config, EngineConfig):
        raise TypeError(
            f"config 必须为 EngineConfig 实例或 None，实际为 {type(config).__name__}。"
        )
    return config


def load_config(
    path: Optional[Union[str, Path]] = None,
    *,
    env_var: str = ENGINE_CONFIG_ENV,
) -> EngineConfig:
    """加载统一研究配置 YAML/JSON（显式 path 优先；未传时读取环境变量 `CQENGINE_CONFIG`）"""
    if path is not None:
        return EngineConfig.from_file(path)
    env_path = os.environ.get(env_var, "").strip()
    if not env_path:
        raise ValueError(f"未指定配置文件路径，且环境变量 {env_var} 未设置。")
    return EngineConfig.from_file(env_path)
