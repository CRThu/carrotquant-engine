"""
可选 cq.data 数据源加载适配层 (cq.engine.io)

仅在调用 `load_panel()` 时按需延迟导入 `cq.data`，保持 `cq.engine` 核心对
`carrotquant-data` 零硬依赖。参数名与 `research.yaml` 一一对应：
- `load_panel(cfg, table=..., adj_factor=...)` 由策略显式声明所需主表与复权表；
- `source` 精确按表全称查 `cfg.data.source`（支持单源字符串或 `{表全称: 数据源}` 映射，无前缀回退/default）；
- `benchmark` / `start_date` / `end_date` / `tz` 自动读取 YAML（`load_benchmark=False` 可显式关闭）；
- 通过 `MetadataReader.get_timezone()` 自动读取目标表时区并写入 `Panel.tz`。
"""

import importlib
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union
import numpy as np

from cq.engine.config import EngineConfig, _validate_non_empty_str
from cq.engine.panel import Panel

DEFAULT_SOURCE_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
)


def _align_benchmark_to_dates(raw_dates: np.ndarray, bench_mat: object) -> np.ndarray:
    """将单标的基准 MatrixData 按精确时间戳对齐到主面板 dates，未匹配日期保留 NaN"""
    b_dates_in = np.asarray(getattr(bench_mat, "dates"))
    if not np.issubdtype(b_dates_in.dtype, np.integer):
        raise TypeError(f"benchmark.dates 必须为整型时间戳数组，实际 dtype={b_dates_in.dtype}")
    b_dates = np.asarray(b_dates_in, dtype=np.int64)
    if b_dates.ndim != 1 or (b_dates.size > 1 and not np.all(np.diff(b_dates) > 0)):
        raise ValueError("benchmark.dates 必须为严格升序唯一的一维时间戳数组。")

    arrays = getattr(bench_mat, "arrays")
    if "close" not in arrays:
        raise ValueError("benchmark MatrixData 缺失 'close' 字段。")
    b_close = np.asarray(arrays["close"], dtype=np.float64)
    if b_close.ndim != 2 or b_close.shape[1] != 1:
        raise ValueError(
            f"benchmark MatrixData 必须仅包含 1 个标的，实际形状: {b_close.shape}。"
        )
    if np.array_equal(raw_dates, b_dates):
        return np.ascontiguousarray(b_close[:, 0], dtype=np.float64)

    out = np.full(raw_dates.size, np.nan, dtype=np.float64)
    if b_dates.size == 0 or raw_dates.size == 0:
        return out
    idx = np.searchsorted(b_dates, raw_dates)
    in_bounds = idx < b_dates.size
    matched = np.zeros(raw_dates.size, dtype=bool)
    matched[in_bounds] = b_dates[idx[in_bounds]] == raw_dates[in_bounds]
    out[matched] = b_close[idx[matched], 0]
    return out


def _resolve_cqdata_modules() -> tuple[object, object]:
    """按需导入 cq.data 与其语义表解析函数（零硬依赖）"""
    try:
        cq_data = importlib.import_module("cq.data")
        query_mod = importlib.import_module("cq.data.service.query")
    except ImportError as exc:
        raise ImportError(
            "load_panel 需要安装可选依赖 carrotquant-data (cq.data)。"
            "请执行: uv add 'carrotquant-engine[data]'"
        ) from exc
    return cq_data, query_mod


def _resolve_table_ref(
    query_mod: object,
    category: str,
    ref: str,
    *,
    source: Optional[str],
    format: str,
) -> tuple[object, str, str]:
    """按表引用解析物理表：含 '.' 视作语义简写 market.domain[.freq]，否则视作物理 table_id。"""
    clean_ref = _validate_non_empty_str(ref, "table")
    resolve_fn = getattr(query_mod, "resolve_modality_table")
    if "." not in clean_ref:
        return resolve_fn(category, table_id=clean_ref, format=format)

    parts = [p.strip().lower() for p in clean_ref.split(".")]
    if any(not p for p in parts) or len(parts) not in (2, 3):
        raise ValueError(
            f"语义表引用格式无效: {ref!r}，请使用 'market.domain'、'market.domain.freq' 或物理 table_id。"
        )
    if len(parts) == 2:
        mkt, dom = parts
        return resolve_fn(
            category,
            market=mkt,
            domain=dom,
            source=source,
            format=format,
        )
    mkt, dom, freq = parts
    adj = "raw" if (category == "timeseries" and dom == "kline") else None
    return resolve_fn(
        category,
        market=mkt,
        domain=dom,
        freq=freq,
        adj=adj,
        source=source,
        format=format,
    )


def _lookup_source(
    cfg_source: Optional[Union[str, Mapping[str, str]]],
    ref: str,
) -> Optional[str]:
    """精确按表全称查 data.source（支持单源字符串或 {表全称: 数据源} 映射，无前缀回退/default）。"""
    if cfg_source is None:
        return None
    if isinstance(cfg_source, str):
        return cfg_source
    return cfg_source.get(ref.strip().lower())


def load_panel(
    config: Optional[EngineConfig] = None,
    *,
    table: Optional[str] = None,
    source: Optional[str] = None,
    adj_factor: Optional[str] = None,
    adj_factor_col: str = "back_adj_factor",
    benchmark: Optional[str] = None,
    benchmark_symbol: Optional[str] = None,
    benchmark_source: Optional[str] = None,
    load_benchmark: bool = True,
    fields: Sequence[str] = DEFAULT_SOURCE_FIELDS,
    tz: Optional[str] = None,
    format: str = "auto",
    cqdata_config: Optional[Union[str, Path]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    symbols: Optional[Sequence[str]] = None,
) -> Panel:
    """
    依据显式 `table` / `adj_factor` 与可选 `EngineConfig` 从本地 `cq.data` 数据库加载 `Panel`。

    - `table` 必传（语义简写 `market.domain[.freq]` 或物理 `table_id`）；
    - `adj_factor` 可选（未传则不加载复权因子，返回原始价面板）；
    - `source` 精确按表全称查 `config.data.source`（单源字符串共用，映射无前缀回退/default）；
    - `benchmark` / `start_date` / `end_date` / `tz` 默认从 `config` 读取（`load_benchmark=False` 可关闭）。
    """
    if config is not None and not isinstance(config, EngineConfig):
        raise TypeError(
            f"config 必须为 EngineConfig 实例或 None，实际为 {type(config).__name__}。"
        )
    if table is None:
        raise ValueError("load_panel 必须显式指定 table（语义引用或物理 table_id）。")
    eff_table_ref = _validate_non_empty_str(table, "table")

    cq_data, query_mod = _resolve_cqdata_modules()

    eff_cqdata_cfg = (
        cqdata_config
        if cqdata_config is not None
        else (config.data.cqdata_config if config is not None else None)
    )
    if eff_cqdata_cfg is not None:
        cfg_path = str(eff_cqdata_cfg).strip()
        if not cfg_path:
            raise ValueError("cqdata_config 必须为非空路径或 None。")
        cq_data.configure(cfg_path)

    cfg_source = config.data.source if config is not None else None
    explicit_source = (
        _validate_non_empty_str(source, "source") if source is not None else None
    )
    eff_source = (
        explicit_source
        if explicit_source is not None
        else _lookup_source(cfg_source, eff_table_ref)
    )
    eff_start = (
        start_date
        if start_date is not None
        else (config.backtest.start_date if config is not None else None)
    )
    eff_end = (
        end_date
        if end_date is not None
        else (config.backtest.end_date if config is not None else None)
    )

    mr, resolved_kline_tid, resolved_kline_fmt = _resolve_table_ref(
        query_mod, "timeseries", eff_table_ref, source=eff_source, format=format
    )

    eff_tz = (
        _validate_non_empty_str(tz, "tz")
        if tz is not None
        else (config.backtest.tz if config is not None else None)
    )
    if eff_tz is None:
        eff_tz = mr.get_timezone(resolved_kline_tid, format=resolved_kline_fmt)

    sym_list = list(symbols) if symbols is not None else None
    raw_mat = cq_data.timeseries.matrix(
        fields=list(fields),
        table_id=resolved_kline_tid,
        symbols=sym_list,
        start_date=eff_start,
        end_date=eff_end,
        format=resolved_kline_fmt,
    )

    raw_dates = np.asarray(raw_mat.dates, dtype=np.int64)
    adj_factors = None
    eff_adj_col = _validate_non_empty_str(adj_factor_col, "adj_factor_col")
    eff_adj_ref = (
        _validate_non_empty_str(adj_factor, "adj_factor")
        if adj_factor is not None
        else None
    )
    if eff_adj_ref is not None:
        adj_source = (
            explicit_source
            if explicit_source is not None
            else _lookup_source(cfg_source, eff_adj_ref)
        )
        _, factor_tid, factor_fmt = _resolve_table_ref(
            query_mod, "events", eff_adj_ref, source=adj_source, format=format
        )
        adj_factors = cq_data.DataAdjuster.load_factors(
            dates=raw_dates,
            symbols=list(raw_mat.symbols),
            factor_table_id=factor_tid,
            field=eff_adj_col,
            tz=eff_tz,
            format=factor_fmt,
        )

    bench_arr: Optional[np.ndarray] = None
    cfg_bench = config.data.benchmark if config is not None else None
    eff_bench_ref = (
        _validate_non_empty_str(benchmark, "benchmark")
        if benchmark is not None
        else (cfg_bench.table if (load_benchmark and cfg_bench is not None) else None)
    )
    if load_benchmark and eff_bench_ref is not None:
        eff_bench_sym = (
            _validate_non_empty_str(benchmark_symbol, "benchmark_symbol")
            if benchmark_symbol is not None
            else (cfg_bench.symbol if cfg_bench is not None else None)
        )
        if eff_bench_sym is None:
            raise ValueError(
                "加载 benchmark 必须指定 symbol（在 data.benchmark.symbol 或 benchmark_symbol 参数中设置）。"
            )
        explicit_bench_source = (
            _validate_non_empty_str(benchmark_source, "benchmark_source")
            if benchmark_source is not None
            else None
        )
        b_source = (
            explicit_bench_source
            if explicit_bench_source is not None
            else (
                cfg_bench.source
                if (cfg_bench is not None and cfg_bench.source is not None)
                else (
                    explicit_source
                    if explicit_source is not None
                    else _lookup_source(cfg_source, eff_bench_ref)
                )
            )
        )
        _, b_tid, b_fmt = _resolve_table_ref(
            query_mod, "timeseries", eff_bench_ref, source=b_source, format=format
        )
        bench_mat = cq_data.timeseries.matrix(
            fields=["close"],
            table_id=b_tid,
            symbols=[eff_bench_sym],
            start_date=eff_start,
            end_date=eff_end,
            format=b_fmt,
        )
        bench_arr = _align_benchmark_to_dates(raw_dates, bench_mat)
    elif load_benchmark and benchmark_symbol is not None:
        raise ValueError("指定 benchmark_symbol 时必须同时指定 benchmark 表。")

    return Panel.from_matrix(
        raw_mat,
        adj_factors=adj_factors,
        adj_factor_col=eff_adj_col,
        tz=eff_tz,
        benchmark=bench_arr,
    )
