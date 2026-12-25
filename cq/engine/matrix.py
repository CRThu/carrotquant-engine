"""
平行二维对齐矩阵容器与数据源归一化 (cq.engine.matrix)

作为与 EventTable / FieldTable 平级的二维数值容器（严守 (T, M) 形状不变量），
统一承载跨市场、宏观与异频外部矩阵，并提供 Polars 长表透视与多源 asof 对齐归一化。
"""

from datetime import timedelta
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import polars as pl

from cq.engine.panel_ops import (
    _align_asof,
    _dispatch_getitem,
    _has_duplicate_flat_idx,
    _readonly_array_view,
    _resolve_symbol_idx,
    is_real_numeric_or_bool,
)
from cq.engine.tables import _collect_polars_df
from cq.engine.time_utils import extract_timestamps_series, parse_offset_ms, resolve_offset_ms


def _is_matrix_data_like(obj: Any) -> bool:
    """鸭子类型识别 cq.data.MatrixData（零硬依赖 cq.data）"""
    return (
        hasattr(obj, "dates")
        and hasattr(obj, "symbols")
        and hasattr(obj, "arrays")
        and isinstance(getattr(obj, "arrays"), dict)
    )


def _validate_matrix_alignment(
    base_dates: np.ndarray,
    base_symbols: List[str],
    other: Any,
    label: str,
) -> None:
    """严格校验副 MatrixData 与主矩阵的时间轴、标的列表完全一致"""
    other_dates_raw = np.asarray(other.dates)
    if not np.issubdtype(other_dates_raw.dtype, np.integer):
        raise TypeError(f"'{label}' 的 dates 必须为整型数组，实际 dtype={other_dates_raw.dtype}")
    other_dates = np.asarray(other_dates_raw, dtype=np.int64)
    if not np.array_equal(base_dates, other_dates):
        raise ValueError(f"'{label}' 与主矩阵的 dates 时间轴不一致，禁止静默错位。")
    other_symbols = [str(s) for s in other.symbols]
    if base_symbols != other_symbols:
        raise ValueError(
            f"'{label}' 与主矩阵的 symbols 标的列表不一致，禁止静默错位；"
            "异池或跨市场数据请使用 panel.add_matrix(...)。"
        )


def _validate_slot_name(name: str, kind: str) -> str:
    """校验平行槽位名称必须为非空字符串"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} 名称必须为非空字符串，实际为: {name!r}")
    return name


def _validate_dates_1d_strict(dates: Any, label: str = "dates") -> np.ndarray:
    """校验 dates 为非空、严格升序且无重复的 1D 整型时间戳数组并转为 int64 连续数组"""
    raw_dates = np.asarray(dates)
    if raw_dates.ndim != 1 or raw_dates.size == 0:
        raise ValueError(f"{label} 必须为非空 1D 数组，实际形状: {raw_dates.shape}")
    if not np.issubdtype(raw_dates.dtype, np.integer):
        raise TypeError(f"{label} 必须为整型时间戳数组，实际 dtype={raw_dates.dtype}")
    dates_arr = np.ascontiguousarray(raw_dates, dtype=np.int64)
    if dates_arr.size > 1 and not np.all(dates_arr[1:] > dates_arr[:-1]):
        raise ValueError(f"{label} 必须严格升序且无重复时间戳。")
    return dates_arr


def _validate_symbols_unique(symbols: Sequence[str], label: str = "symbols") -> List[str]:
    """校验标的列表非空且无重复（禁止直接传入单个 str 被按字符拆分）"""
    if isinstance(symbols, (str, bytes)):
        raise TypeError(f"{label} 必须为字符串序列（list/tuple），不能直接传入单个 str。")
    sym_list = [str(s) for s in symbols]
    if len(sym_list) == 0:
        raise ValueError(f"{label} 不能为空。")
    if len(set(sym_list)) != len(sym_list):
        raise ValueError(f"{label} 包含重复标的代码。")
    return sym_list


def _select_fields(
    available: Mapping[str, Any],
    fields: Optional[Sequence[str]],
    label: str,
) -> List[str]:
    """按可选 fields 参数筛选字段列表并执行严格校验"""
    if not available:
        raise ValueError(f"{label} 不包含任何字段。")
    if fields is None:
        return [str(k) for k in available.keys()]
    if isinstance(fields, (str, bytes)):
        raise TypeError("fields 必须为字段名序列（list/tuple），不能直接传入单个 str。")
    chosen = [str(f) for f in fields]
    if not chosen:
        raise ValueError(f"{label} 的 fields 不能为空。")
    missing = [f for f in chosen if f not in available]
    if missing:
        raise KeyError(f"{label} 中不存在字段 {missing}。可用字段: {list(available.keys())}")
    return chosen


def _pivot_long_df(
    df_in: pl.DataFrame,
    label: str,
) -> Tuple[np.ndarray, List[str], pl.DataFrame, Callable[[str], np.ndarray]]:
    """
    将含 'symbol' 与时间列的 Polars 长表一次性准备为透视坐标与填充闭包（SSOT，供 Panel.from_df 与 Matrix 共用）。
    返回 `(dates, symbols, df_std, fill_col)`，严禁重复 (timestamp, symbol) 与 null 坐标。
    """
    if "symbol" not in df_in.columns:
        raise ValueError(f"{label} 缺失必需列: 'symbol'")
    if df_in["symbol"].null_count() > 0:
        raise ValueError(f"{label} 的 'symbol' 列包含 null 值。")
    ts_series = extract_timestamps_series(df_in)
    if ts_series.null_count() > 0:
        raise ValueError(f"{label} 的时间列包含 null 值。")

    df_std = df_in.with_columns(
        pl.col("symbol").cast(pl.String),
        ts_series.alias("_std_ts"),
    )
    dates = (
        df_std.select("_std_ts").unique().sort("_std_ts")["_std_ts"].to_numpy().astype(np.int64)
    )
    symbols = df_std.select("symbol").unique().sort("symbol")["symbol"].to_list()
    n_steps, n_symbols = len(dates), len(symbols)

    sym_map = pl.DataFrame(
        {"symbol": symbols, "_s_idx": np.arange(n_symbols, dtype=np.int32)}
    )
    # 显式 maintain_order="left" 保证与 df_std 行序严格一致，防止多线程 hash join 重排错位
    mapped = df_std.select(["symbol", "_std_ts"]).join(
        sym_map, on="symbol", how="left", maintain_order="left"
    )
    s_idx = mapped["_s_idx"].to_numpy().astype(np.int64)
    t_idx = np.searchsorted(dates, mapped["_std_ts"].to_numpy().astype(np.int64))
    flat_idx = t_idx * n_symbols + s_idx

    if _has_duplicate_flat_idx(flat_idx, n_steps * n_symbols):
        raise ValueError(f"{label} 存在重复的 (timestamp, symbol) 记录，禁止静默覆盖。")

    def _fill(col_name: str) -> np.ndarray:
        mat = np.full((n_steps, n_symbols), np.nan, dtype=np.float64)
        mat.ravel()[flat_idx] = df_std[col_name].cast(pl.Float64).to_numpy()
        return mat

    return dates, symbols, df_std, _fill


def _df_to_matrix_arrays(
    df_in: pl.DataFrame,
    name: str,
    *,
    fields: Optional[Sequence[str]] = None,
    symbols: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """
    将 Polars DataFrame 归一化为 (src_dates, src_symbols, {field: (T_src, M) float64})。
    - 含 'symbol' 列：长表透视（复用 _pivot_long_df，严禁重复 (timestamp, symbol)）；
    - 无 'symbol' 列：宽表/单序列自动视为单标的 M=1（默认 symbol=[name]）。
    """
    label = f"matrix['{name}']"
    if df_in.is_empty():
        raise ValueError(f"{label} 的 DataFrame 不能为空。")

    def _pick_value_cols(exclude: set[str]) -> List[str]:
        if fields is not None:
            cols = _select_fields(df_in.schema, fields, label)
            for c in cols:
                if c in exclude:
                    raise ValueError(f"{label} 不能将坐标列 '{c}' 作为数值字段。")
                dt = df_in[c].dtype
                if not (dt.is_numeric() or dt == pl.Boolean):
                    raise ValueError(f"{label} 的字段 '{c}' 为非数值类型 ({dt})。")
            return cols
        cols = [
            c
            for c in df_in.columns
            if c not in exclude and (df_in[c].dtype.is_numeric() or df_in[c].dtype == pl.Boolean)
        ]
        if not cols:
            raise ValueError(f"{label} 的 DataFrame 不包含任何数值列。")
        return cols

    if "symbol" in df_in.columns:
        if symbols is not None:
            raise ValueError(f"{label} 的 DataFrame 已包含 'symbol' 列，请勿再传入 symbols 参数。")
        val_cols = _pick_value_cols({"symbol", "timestamp", "datetime"})
        src_dates, src_symbols, _, fill_col = _pivot_long_df(df_in, label)
        return src_dates, src_symbols, {col: fill_col(col) for col in val_cols}

    # 无 symbol 列：单标的 M=1（宏观/指数/FRED 宽表）
    ts_series = extract_timestamps_series(df_in)
    if ts_series.null_count() > 0:
        raise ValueError(f"{label} 的时间列包含 null 值。")
    if symbols is not None:
        src_symbols = _validate_symbols_unique(symbols, f"{label}.symbols")
        if len(src_symbols) != 1:
            raise ValueError(
                f"{label} 无 'symbol' 列时视为单标的 (M=1)，symbols 长度必须为 1，实际为 {len(src_symbols)}。"
            )
    else:
        src_symbols = [name]
    val_cols = _pick_value_cols({"timestamp", "datetime"})
    df_std = df_in.with_columns(ts_series.alias("_std_ts")).sort("_std_ts")
    src_dates = df_std["_std_ts"].to_numpy().astype(np.int64)
    if src_dates.size > 1 and not np.all(src_dates[1:] > src_dates[:-1]):
        raise ValueError(f"{label} 的 DataFrame 存在重复时间戳。")
    raw_arrays = {
        col: np.ascontiguousarray(df_std[col].cast(pl.Float64).to_numpy()[:, None], dtype=np.float64)
        for col in val_cols
    }
    return src_dates, src_symbols, raw_arrays


class Matrix:
    """
    与 Panel 时间轴对齐的平行二维矩阵容器 (T, M)（如外部市场、宏观序列、异频特征）。

    严守二维不变量：所有字段数组形状统一为 (T, M)（单序列为 (T, 1)），不做 1D/2D 分叉。
    """

    def __init__(
        self,
        dates: np.ndarray,
        symbols: Sequence[str],
        arrays: Mapping[str, np.ndarray],
    ) -> None:
        dates_arr = _validate_dates_1d_strict(dates, "Matrix.dates")
        sym_list = _validate_symbols_unique(symbols, "Matrix.symbols")
        if not isinstance(arrays, Mapping) or len(arrays) == 0:
            raise ValueError("Matrix.arrays 必须为非空映射。")

        expected_shape = (int(dates_arr.size), len(sym_list))
        validated: Dict[str, np.ndarray] = {}
        for k, v in arrays.items():
            key = _validate_slot_name(k, "Matrix 字段")
            arr = np.asarray(v)
            if arr.ndim != 2 or arr.shape != expected_shape:
                raise ValueError(
                    f"Matrix 字段 '{key}' 形状必须为二维 {expected_shape}，实际为 {arr.shape}。"
                )
            if not is_real_numeric_or_bool(arr.dtype):
                raise TypeError(
                    f"Matrix 字段 '{key}' 必须为实数数值或布尔类型，实际 dtype={arr.dtype}。"
                )
            validated[key] = np.ascontiguousarray(arr)

        self.dates: np.ndarray = dates_arr
        self.symbols: Sequence[str] = sym_list
        self._symbols_ro: Tuple[str, ...] = tuple(sym_list)
        self.symbol_to_idx: Mapping[str, int] = {s: i for i, s in enumerate(sym_list)}
        self._ro_symbol_to_idx: MappingProxyType[str, int] = MappingProxyType(
            dict(self.symbol_to_idx)
        )
        self.arrays: Mapping[str, np.ndarray] = validated
        self.shape: Tuple[int, int] = expected_shape
        self.n_steps, self.n_symbols = expected_shape
        self._is_readonly: bool = False

    @property
    def fields(self) -> List[str]:
        """当前 Matrix 包含的字段名列表"""
        return list(self.arrays.keys())

    def get_symbol_idx(self, symbol: Union[str, int, np.integer]) -> int:
        """O(1) 解析标的代码或整数索引"""
        return _resolve_symbol_idx(symbol, self.symbol_to_idx, self.n_symbols, "Matrix")

    def _get_field(self, field: Any) -> np.ndarray:
        if not isinstance(field, str):
            raise TypeError(f"字段名必须为 str，实际为: {type(field).__name__}")
        if field not in self.arrays:
            raise KeyError(f"Matrix 中不存在字段 '{field}'。可用字段: {self.fields}")
        return self.arrays[field]

    def __getitem__(self, key: Any) -> Any:
        """
        统一多维索引（严格二维 (T, M) 语义）：
        - `mat['close']` -> (T, M) ndarray
        - `mat['close', -1]` -> (M,) ndarray
        - `mat['close', -20:, 'us.aapl']` -> (<=20,) ndarray
        - `mat['close', -1, 'us.aapl']` -> scalar
        """
        return _dispatch_getitem(
            key,
            self._get_field,
            self.symbol_to_idx,
            self.n_symbols,
            "Matrix",
            readonly=self._is_readonly,
            error_msg="Matrix 下标格式必须为 mat[field]、mat[field, time] 或 mat[field, time, symbol]。",
        )

    def slice(self, end: int, *, start: int = 0) -> "Matrix":
        """沿时间轴零拷贝截取子矩阵 [start:end]（start 强制关键字防位置误传）"""
        if not (0 <= start < end <= self.n_steps):
            raise ValueError(
                f"非法 Matrix 切片区间 [{start}:{end}]，有效范围为 0 <= start < end <= {self.n_steps}"
            )
        sl = slice(start, end)
        return Matrix(
            dates=self.dates[sl],
            symbols=self.symbols,
            arrays={k: v[sl] for k, v in self.arrays.items()},
        )

    def _prefix_readonly_view(self, end: int) -> "Matrix":
        """零拷贝 O(K) 只读前缀视图 [:end]（供步进上下文热路径使用，避免每步重验 dates 与拷贝 symbols/dict）"""
        if not (0 < end <= self.n_steps):
            raise ValueError(
                f"非法 Matrix 前缀长度 end={end}，有效范围为 1 <= end <= {self.n_steps}"
            )
        sl = slice(0, end)
        ro = object.__new__(Matrix)
        ro.dates = _readonly_array_view(self.dates[sl])
        ro.symbols = self._symbols_ro
        ro._symbols_ro = self._symbols_ro
        ro.symbol_to_idx = self._ro_symbol_to_idx
        ro._ro_symbol_to_idx = self._ro_symbol_to_idx
        ro.arrays = MappingProxyType(
            {k: _readonly_array_view(v[sl]) for k, v in self.arrays.items()}
        )
        ro.shape = (end, self.n_symbols)
        ro.n_steps = end
        ro.n_symbols = self.n_symbols
        ro._is_readonly = True
        return ro

    def readonly_view(self) -> "Matrix":
        """返回零拷贝全只读视图 Matrix（dates/arrays/symbol_to_idx 均不可变）"""
        return self._prefix_readonly_view(self.n_steps)

    def __repr__(self) -> str:
        return f"<Matrix: T={self.n_steps}, M={self.n_symbols}, fields={self.fields}>"


def _normalize_2d_numeric(arr_raw: Any, label: str) -> np.ndarray:
    """校验数组为实数/布尔类型并将 1D (T,) 升维为二维 (T, 1)"""
    arr = np.asarray(arr_raw)
    if not is_real_numeric_or_bool(arr.dtype):
        raise TypeError(f"{label} 必须为实数数值或布尔数组，实际 dtype={arr.dtype}。")
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim == 2:
        return arr
    raise ValueError(f"{label} 仅支持 1D 或 2D 数组，实际维度: {arr.ndim}D。")


def _resolve_matrix_symbols(
    symbols: Optional[Sequence[str]],
    n_m: int,
    name: str,
    label: str,
) -> List[str]:
    """统一校验/推导 dict 与 ndarray 分支的 symbols（M=1 默认 [name]，M>1 必须显式指定）"""
    if symbols is not None:
        src_symbols = _validate_symbols_unique(symbols, f"{label}.symbols")
        if len(src_symbols) != n_m:
            raise ValueError(
                f"{label}.symbols 长度 ({len(src_symbols)}) 与矩阵列数 ({n_m}) 不一致。"
            )
        return src_symbols
    if n_m == 1:
        return [name]
    raise ValueError(f"{label} 为多列矩阵 (M={n_m})，请显式传入 symbols 参数。")


def _align_source_arrays(
    arrays: Dict[str, np.ndarray],
    src_dates: np.ndarray,
    target_dates: np.ndarray,
    *,
    offset: Any,
    label: str,
    stacklevel: int = 5,
) -> Dict[str, np.ndarray]:
    """在形状与类型校验通过后单次解析 offset（含负偏移单次告警）并统一 asof 对齐。"""
    offset_ms = resolve_offset_ms(offset, warn_negative=True, context=label, stacklevel=stacklevel)
    return {
        col: _align_asof(arr, src_dates, target_dates, offset=offset_ms, _warn_negative=False)
        for col, arr in arrays.items()
    }


def _normalize_matrix_source(
    name: str,
    source: Any,
    target_dates: np.ndarray,
    *,
    offset: Union[int, float, timedelta, str] = 0,
    fields: Optional[Sequence[str]] = None,
    source_dates: Optional[Any] = None,
    symbols: Optional[Sequence[str]] = None,
) -> Matrix:
    """将 Matrix / MatrixData / Polars DataFrame / dict / ndarray 统一归一化并 asof 对齐为 Matrix"""
    label = f"matrix['{name}']"
    if isinstance(source, Matrix):
        if parse_offset_ms(offset) != 0 or source_dates is not None or symbols is not None:
            raise ValueError(
                f"{label} 已为对齐的 Matrix 实例，不支持 offset / source_dates / symbols 参数。"
            )
        if not np.array_equal(source.dates, target_dates):
            raise ValueError(f"{label} 的 dates 时间轴与主 Panel 不一致，禁止静默错位。")
        if fields is None:
            return source
        chosen = _select_fields(source.arrays, fields, label)
        return Matrix(
            dates=target_dates,
            symbols=source.symbols,
            arrays={f: source.arrays[f] for f in chosen},
        )

    if _is_matrix_data_like(source):
        if source_dates is not None or symbols is not None:
            raise ValueError(f"{label} 为 MatrixData 时不应额外传 source_dates 或 symbols。")
        src_symbols = _validate_symbols_unique(source.symbols, f"{label}.symbols")
        chosen = _select_fields(source.arrays, fields, label)
        src_dates_arr = np.asarray(source.dates)
        src_dates_len = int(src_dates_arr.size)
        expected_src_shape = (src_dates_len, len(src_symbols))
        raw_arrays: Dict[str, np.ndarray] = {}
        for f in chosen:
            arr = np.asarray(source.arrays[f])
            if arr.ndim != 2 or arr.shape != expected_src_shape:
                raise ValueError(
                    f"{label} 字段 '{f}' 形状必须为二维 {expected_src_shape}，实际为 {arr.shape}。"
                )
            if not is_real_numeric_or_bool(arr.dtype):
                raise TypeError(
                    f"{label} 字段 '{f}' 必须为实数数值或布尔数组，实际 dtype={arr.dtype}。"
                )
            raw_arrays[f] = arr
        aligned = _align_source_arrays(
            raw_arrays, src_dates_arr, target_dates, offset=offset, label=label
        )
        return Matrix(dates=target_dates, symbols=src_symbols, arrays=aligned)

    if isinstance(source, (pl.DataFrame, pl.LazyFrame)):
        if source_dates is not None:
            raise ValueError(f"{label} 为 DataFrame 时不应额外传 source_dates。")
        df_in = _collect_polars_df(source, label)
        src_dates, src_symbols, raw_arrays = _df_to_matrix_arrays(
            df_in, name, fields=fields, symbols=symbols
        )
        aligned = _align_source_arrays(
            raw_arrays, src_dates, target_dates, offset=offset, label=label
        )
        return Matrix(dates=target_dates, symbols=src_symbols, arrays=aligned)

    if isinstance(source, np.ndarray):
        if fields is not None:
            raise ValueError(f"{label} 为裸 ndarray 时不支持 fields 参数。")
        if source_dates is None:
            raise ValueError(f"{label} 为裸 ndarray 时必须提供 source_dates。")
        arr_2d = _normalize_2d_numeric(source, label)
        src_symbols = _resolve_matrix_symbols(symbols, arr_2d.shape[1], name, label)
        aligned = _align_source_arrays(
            {name: arr_2d}, source_dates, target_dates, offset=offset, label=label
        )
        return Matrix(dates=target_dates, symbols=src_symbols, arrays=aligned)

    if isinstance(source, Mapping):
        if source_dates is None:
            raise ValueError(f"{label} 为 dict 时必须提供 source_dates。")
        chosen = _select_fields(source, fields, label)
        norm_2d: Dict[str, np.ndarray] = {}
        n_m: Optional[int] = None
        for f in chosen:
            arr_2d = _normalize_2d_numeric(source[f], f"{label}['{f}']")
            if n_m is None:
                n_m = arr_2d.shape[1]
            elif arr_2d.shape[1] != n_m:
                raise ValueError(
                    f"{label} 中所有字段列数必须一致：'{f}' 列数为 {arr_2d.shape[1]}，预期为 {n_m}。"
                )
            norm_2d[f] = arr_2d
        assert n_m is not None
        src_symbols = _resolve_matrix_symbols(symbols, n_m, name, label)
        aligned = _align_source_arrays(
            norm_2d, source_dates, target_dates, offset=offset, label=label
        )
        return Matrix(dates=target_dates, symbols=src_symbols, arrays=aligned)

    raise TypeError(
        f"{label} 不支持的数据源类型: {type(source).__name__}；"
        "支持 Matrix / MatrixData / Polars DataFrame / dict[str, ndarray] / ndarray。"
    )
