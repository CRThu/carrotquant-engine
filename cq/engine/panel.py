"""
统一行情数据面板 (cq.engine.panel)

作为 CarrotQuant Engine 的统一数据面板（SSOT），原生零拷贝对接
cq.data.MatrixData，并统一持有平行二维矩阵 Matrix、EventTable 与 FieldTable。
"""

from datetime import timedelta
from types import MappingProxyType
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import polars as pl

from cq.engine.matrix import (
    Matrix,
    _is_matrix_data_like,
    _normalize_matrix_source,
    _pivot_long_df,
    _validate_dates_1d_strict,
    _validate_matrix_alignment,
    _validate_slot_name,
    _validate_symbols_unique,
)
from cq.engine.panel_ops import (
    _as_2d_bool,
    _as_2d_float64,
    _derive_factors_from_pre_close_2d,
    _dispatch_getitem,
    _ffill_positive_2d,
    _readonly_array_view,
    _resolve_symbol_idx,
    matrix_dict_to_frame,
)
from cq.engine.tables import EventTable, FieldTable, _collect_polars_df
from cq.engine.time_utils import (
    extract_timestamps_series,
    parse_offset_ms,
    resolve_offset_ms,
    timestamps_to_day_keys,
    validate_tz,
)

REQUIRED_OHLC_FIELDS: Tuple[str, ...] = ("open", "high", "low", "close")
_RESERVED_EXTRA_KEYS = frozenset(
    {
        "dates",
        "open",
        "high",
        "low",
        "close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "adj_factors",
        "volume",
        "amount",
        "can_buy",
        "can_sell",
        "is_tradable",
        "ffill_close",
        "benchmark",
    }
)


def _is_adjustment_factors_like(obj: Any) -> bool:
    """鸭子类型识别 cq.data.AdjustmentFactors（零硬依赖 cq.data）"""
    return (
        callable(getattr(obj, "for_dates", None))
        and hasattr(obj, "symbols")
        and not isinstance(obj, (pl.DataFrame, pl.LazyFrame, np.ndarray))
    )


def _expand_adj_factor_df(
    df: Union[pl.DataFrame, pl.LazyFrame],
    dates: np.ndarray,
    symbols: List[str],
    *,
    factor_col: str = "back_adj_factor",
    tz: str = "UTC",
) -> np.ndarray:
    """
    将稀疏复权因子事件表（对齐 cq.data events: timestamp/datetime + symbol + back_adj_factor）
    按 tz 自然日向后生效（asof backward）展开为 (T, N) float64 因子矩阵（首条事件前填 1.0）。
    原生支持 1d / 5m / 1m 全周期。
    """
    df_in = _collect_polars_df(df, "adj_factors")
    if "symbol" not in df_in.columns:
        raise ValueError("adj_factors 事件表缺失必需列: 'symbol'")
    if factor_col not in df_in.columns:
        raise ValueError(f"adj_factors 事件表缺失复权因子列: '{factor_col}'")

    ts_series = extract_timestamps_series(df_in)
    if ts_series.null_count() > 0:
        raise ValueError("adj_factors 事件表的时间列包含 null 值。")

    n_steps, n_symbols = int(dates.size), len(symbols)
    out = np.ones((n_steps, n_symbols), dtype=np.float64)
    if df_in.is_empty():
        return out

    df_std = (
        df_in.with_columns(
            pl.col("symbol").cast(pl.String),
            ts_series.alias("_std_ts"),
            pl.col(factor_col).cast(pl.Float64).alias("_factor"),
        )
        .filter(pl.col("symbol").is_in(symbols))
    )
    if df_std.is_empty():
        return out
    if df_std["_factor"].null_count() > 0:
        raise ValueError(f"adj_factors 事件表的复权因子列 '{factor_col}' 包含 null 值，禁止静默忽略。")

    ev_days = timestamps_to_day_keys(df_std["_std_ts"].to_numpy().astype(np.int64), tz)
    df_ev = (
        df_std.with_columns(pl.Series("_day_key", ev_days))
        .sort(["symbol", "_day_key", "_std_ts"])
        .unique(subset=["symbol", "_day_key"], keep="last", maintain_order=True)
    )
    panel_days = timestamps_to_day_keys(dates, tz)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    for (sym,), grp in df_ev.group_by(["symbol"], maintain_order=False):
        s_idx = sym_to_idx[str(sym)]
        f_days = grp["_day_key"].to_numpy().astype(np.int64)
        f_vals = grp["_factor"].to_numpy().astype(np.float64)
        if np.any(~np.isfinite(f_vals) | (f_vals <= 0.0)):
            raise ValueError(f"标的 '{sym}' 的复权因子列 '{factor_col}' 包含非正或非有限值。")
        pos = np.searchsorted(f_days, panel_days, side="right") - 1
        valid = pos >= 0
        if np.any(valid):
            out[valid, s_idx] = f_vals[pos[valid]]
    return out


def _resolve_adj_factors_matrix(
    adj_factors: Any,
    dates: np.ndarray,
    symbols: List[str],
    open_mat: np.ndarray,
    close_mat: np.ndarray,
    *,
    factor_col: str = "back_adj_factor",
    tz: str = "UTC",
) -> np.ndarray:
    """将 AdjustmentFactors / 稀疏事件表 / (T, N) ndarray 统一解析为权威 (T, N) 复权因子矩阵"""
    expected_shape = (int(dates.size), len(symbols))
    if _is_adjustment_factors_like(adj_factors):
        other_syms = [str(s) for s in adj_factors.symbols]
        if other_syms != symbols:
            raise ValueError("adj_factors (AdjustmentFactors) 与 Panel 的 symbols 列表不一致。")
        raw_mat = _as_2d_float64(adj_factors.for_dates(dates), "adj_factors", expected_shape)
    elif isinstance(adj_factors, (pl.DataFrame, pl.LazyFrame)):
        return _expand_adj_factor_df(adj_factors, dates, symbols, factor_col=factor_col, tz=tz)
    else:
        raw_mat = _as_2d_float64(adj_factors, "adj_factors", expected_shape)

    valid_price = (np.isfinite(close_mat) & (close_mat > 0.0)) | (
        np.isfinite(open_mat) & (open_mat > 0.0)
    )
    missing = valid_price & (~np.isfinite(raw_mat) | (raw_mat <= 0.0))
    if np.any(missing):
        bad_t, bad_s = np.argwhere(missing)[0]
        raise ValueError(
            f"有效行情单元格 (step={int(bad_t)}, symbol='{symbols[int(bad_s)]}') "
            "缺失有效的正复权因子，禁止静默回退或前向填充掩盖。"
        )
    return _ffill_positive_2d(raw_mat)


class Panel:
    """
    全市场对齐行情数据面板 (T, N)

    Attributes:
        dates: (T,) int64 UTC 0 毫秒时间戳，严格升序唯一。
        symbols: 长度为 N 的唯一标的代码列表。
        open / high / low / close: (T, N) 原始价格矩阵（真实交割用）。
        adj_open / adj_high / adj_low / adj_close: (T, N) 后复权价格矩阵（指标/信号用）。
        volume / amount: 可选 (T, N) 成交量/成交额矩阵，未提供时为 None。
        can_buy / can_sell: (T, N) bool 非对称可交易掩码。
        ffill_close: (T, N) 预计算前向填充原始收盘价（停牌估值用）。
        benchmark: 可选 (T,) float64 基准价格序列。
        extra: 同池主矩阵扩展列字典，支持 (T, N) 或 (T,) 形状。
        matrix: 平行二维矩阵字典 {name: Matrix}（独立标的池 (T, M)）。
        events: 离散事件表字典 {name: EventTable}（适配 cq.data.events）。
        fields: 静态属性表字典 {name: FieldTable}（适配 cq.data.fields）。
    """

    def __init__(
        self,
        dates: np.ndarray,
        symbols: Sequence[str],
        open: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        *,
        adj_factors: Optional[Any] = None,
        adj_factor_col: str = "back_adj_factor",
        adj_from_pre_close: bool = False,
        pre_close: Optional[np.ndarray] = None,
        tz: Optional[str] = None,
        volume: Optional[np.ndarray] = None,
        amount: Optional[np.ndarray] = None,
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
        is_tradable: Optional[np.ndarray] = None,
        benchmark: Optional[np.ndarray] = None,
        extra: Optional[Dict[str, np.ndarray]] = None,
        matrix: Optional[Dict[str, Matrix]] = None,
        events: Optional[Dict[str, EventTable]] = None,
        fields: Optional[Dict[str, FieldTable]] = None,
        _ffill_close: Optional[np.ndarray] = None,
        _precomputed_adj: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
        _precomputed_adj_factors: Optional[np.ndarray] = None,
    ):
        dates_arr = _validate_dates_1d_strict(dates, "dates")
        sym_list = _validate_symbols_unique(symbols, "symbols")

        expected_shape = (int(dates_arr.size), len(sym_list))

        self.dates: np.ndarray = dates_arr
        self.symbols: Sequence[str] = sym_list
        self.symbol_to_idx: Dict[str, int] = {s: i for i, s in enumerate(sym_list)}
        self.shape: Tuple[int, int] = expected_shape
        self.n_steps, self.n_symbols = expected_shape
        if tz is not None:
            if not isinstance(tz, str) or not tz.strip():
                raise ValueError(f"tz 必须为非空字符串或 None，实际为 {tz!r}。")
            tz_clean = tz.strip()
            validate_tz(tz_clean)
            self.tz: Optional[str] = tz_clean
        else:
            self.tz = None
        effective_tz = self.tz or "UTC"

        # 原始价格矩阵
        self.open: np.ndarray = _as_2d_float64(open, "open", expected_shape)
        self.high: np.ndarray = _as_2d_float64(high, "high", expected_shape)
        self.low: np.ndarray = _as_2d_float64(low, "low", expected_shape)
        self.close: np.ndarray = _as_2d_float64(close, "close", expected_shape)

        # 三档正向复权模式（SSOT，零除法反推）：
        # 1. adj_factors（AdjustmentFactors / 稀疏事件表 / (T, N) ndarray）-> 正向乘出 adj_*
        # 2. adj_from_pre_close=True + pre_close（仅日线及以上）-> 正向累乘因子并乘出 adj_*
        # 3. 快捷模式（两者均不传，如直接传后复权价）-> has_adj=False，零拷贝共享 raw
        if not isinstance(adj_from_pre_close, bool):
            raise TypeError(
                f"adj_from_pre_close 必须为 bool，实际为 {type(adj_from_pre_close).__name__}。"
            )
        if adj_factors is not None and adj_from_pre_close:
            raise ValueError("adj_factors 与 adj_from_pre_close=True 互斥，请仅启用一种复权来源。")

        raw_ffill_close: Optional[np.ndarray] = None
        if _precomputed_adj_factors is not None:
            self.adj_factors: Optional[np.ndarray] = _precomputed_adj_factors
            self.has_adj: bool = True
        elif adj_factors is not None:
            self.adj_factors: Optional[np.ndarray] = _resolve_adj_factors_matrix(
                adj_factors,
                self.dates,
                self.symbols,
                self.open,
                self.close,
                factor_col=adj_factor_col,
                tz=effective_tz,
            )
            self.has_adj: bool = True
        elif adj_from_pre_close:
            if pre_close is None:
                raise ValueError("adj_from_pre_close=True 时必须提供 pre_close 矩阵。")
            day_keys = timestamps_to_day_keys(self.dates, effective_tz)
            if len(np.unique(day_keys)) != len(day_keys):
                raise ValueError(
                    "Panel 包含同日多根 Bar（分钟线/高频），不支持 adj_from_pre_close，"
                    "请改用 adj_factors（AdjustmentFactors 或稀疏复权因子事件表）。"
                )
            pc_mat = _as_2d_float64(pre_close, "pre_close", expected_shape)
            raw_ffill_close = _ffill_positive_2d(self.close)
            self.adj_factors = _derive_factors_from_pre_close_2d(self.close, raw_ffill_close, pc_mat)
            self.has_adj = True
        else:
            self.adj_factors = None
            self.has_adj = False

        if self.has_adj:
            if _precomputed_adj is not None:
                self.adj_open, self.adj_high, self.adj_low, self.adj_close = _precomputed_adj
            else:
                assert self.adj_factors is not None
                self.adj_open = np.ascontiguousarray(self.open * self.adj_factors, dtype=np.float64)
                self.adj_high = np.ascontiguousarray(self.high * self.adj_factors, dtype=np.float64)
                self.adj_low = np.ascontiguousarray(self.low * self.adj_factors, dtype=np.float64)
                self.adj_close = np.ascontiguousarray(self.close * self.adj_factors, dtype=np.float64)
        else:
            self.adj_open = self.open
            self.adj_high = self.high
            self.adj_low = self.low
            self.adj_close = self.close

        # 预计算前向填充收盘价（含除权因子时对停牌日按 ffill(adj_close) / adj_factors 对齐除权口径，
        # 确保除权日停牌时 positions * ffill_close 市值严格守恒、不虚增 ratio 倍）
        if _ffill_close is not None:
            self.ffill_close: np.ndarray = _as_2d_float64(_ffill_close, "ffill_close", expected_shape)
        elif self.has_adj:
            assert self.adj_factors is not None
            ffill_adj = _ffill_positive_2d(self.adj_close)
            valid_close = np.isfinite(self.close) & (self.close > 0.0)
            safe_factors = np.where(
                np.isfinite(self.adj_factors) & (self.adj_factors > 0.0),
                self.adj_factors,
                np.nan,
            )
            self.ffill_close = np.ascontiguousarray(
                np.where(valid_close, self.close, ffill_adj / safe_factors),
                dtype=np.float64,
            )
        else:
            self.ffill_close = (
                raw_ffill_close if raw_ffill_close is not None else _ffill_positive_2d(self.close)
            )

        # 可选量额矩阵
        self.volume: Optional[np.ndarray] = (
            _as_2d_float64(volume, "volume", expected_shape) if volume is not None else None
        )
        self.amount: Optional[np.ndarray] = (
            _as_2d_float64(amount, "amount", expected_shape) if amount is not None else None
        )

        # 非对称可交易掩码：禁止同时传 is_tradable 与 can_buy/can_sell 产生覆盖歧义
        if is_tradable is not None and (can_buy is not None or can_sell is not None):
            raise ValueError("is_tradable 与 can_buy/can_sell 互斥，请勿同时传入。")

        if is_tradable is not None:
            base_mask = _as_2d_bool(is_tradable, "is_tradable", expected_shape)
        else:
            base_mask = np.isfinite(self.close) & (self.close > 0.0)
            if self.volume is not None:
                base_mask = base_mask & np.isfinite(self.volume) & (self.volume > 0.0)
            base_mask = np.ascontiguousarray(base_mask, dtype=np.bool_)

        self.can_buy: np.ndarray = (
            _as_2d_bool(can_buy, "can_buy", expected_shape) if can_buy is not None else base_mask
        )
        self.can_sell: np.ndarray = (
            _as_2d_bool(can_sell, "can_sell", expected_shape) if can_sell is not None else base_mask
        )

        self._is_tradable_cache: Optional[np.ndarray] = None
        self._is_readonly: bool = False

        # 可选基准价格序列 (T,)
        if benchmark is not None:
            bench_arr = np.ascontiguousarray(np.asarray(benchmark), dtype=np.float64)
            if bench_arr.ndim != 1 or bench_arr.shape[0] != self.n_steps:
                raise ValueError(
                    f"benchmark 必须为长度 {self.n_steps} 的 1D 数组，实际形状: {bench_arr.shape}"
                )
            self.benchmark: Optional[np.ndarray] = bench_arr
        else:
            self.benchmark = None

        # 额外对齐数值矩阵（支持 (T, N) 或 (T,)）
        validated_extra: Dict[str, np.ndarray] = {}
        if extra:
            for key, val in extra.items():
                key_str = str(key)
                if key_str in _RESERVED_EXTRA_KEYS:
                    raise ValueError(
                        f"extra 键名 '{key_str}' 与 Panel 内置字段冲突，请改用其他名称。"
                    )
                arr = np.asarray(val)
                if arr.shape == expected_shape or arr.shape == (self.n_steps,):
                    validated_extra[key_str] = np.ascontiguousarray(arr)
                else:
                    raise ValueError(
                        f"extra['{key}'] 形状必须为 {expected_shape} 或 {(self.n_steps,)}，"
                        f"实际为 {arr.shape}"
                    )
        self.extra: Dict[str, np.ndarray] = validated_extra

        # 平行二维矩阵（独立标的池 (T, M)，其他数据源统一经 add_matrix 接入）
        parsed_matrix: Dict[str, Matrix] = {}
        if matrix:
            for key, val in matrix.items():
                slot = _validate_slot_name(key, "matrix")
                if not isinstance(val, Matrix):
                    raise TypeError(
                        f"Panel(..., matrix=...) 仅接受已对齐的 Matrix 实例，实际为: {type(val).__name__}；"
                        "其他数据源请使用 panel.add_matrix(...)。"
                    )
                if not np.array_equal(val.dates, self.dates):
                    raise ValueError(f"matrix['{slot}'] 的 dates 时间轴与 Panel 不一致。")
                parsed_matrix[slot] = val
        self.matrix: Mapping[str, Matrix] = MappingProxyType(parsed_matrix)

        # 离散事件表（仅接受已对齐 EventTable，外部 DataFrame 统一经 add_event 挂载）
        parsed_events: Dict[str, EventTable] = {}
        if events:
            for key, val in events.items():
                slot = _validate_slot_name(key, "events")
                if not isinstance(val, EventTable):
                    raise TypeError(
                        f"Panel(..., events=...) 仅接受已对齐的 EventTable 实例，实际为: {type(val).__name__}；"
                        "其他数据源请使用 panel.add_event(...)。"
                    )
                if not np.array_equal(val.dates, self.dates) or tuple(val.symbols) != tuple(self.symbols):
                    raise ValueError(f"events['{slot}'] 的时间轴或标的列表与 Panel 不一致。")
                parsed_events[slot] = val
        self.events: Mapping[str, EventTable] = MappingProxyType(parsed_events)

        # 静态属性表（仅接受已对齐 FieldTable，外部 DataFrame 统一经 add_field 挂载）
        parsed_fields: Dict[str, FieldTable] = {}
        if fields:
            for key, val in fields.items():
                slot = _validate_slot_name(key, "fields")
                if not isinstance(val, FieldTable):
                    raise TypeError(
                        f"Panel(..., fields=...) 仅接受已对齐的 FieldTable 实例，实际为: {type(val).__name__}；"
                        "其他数据源请使用 panel.add_field(...)。"
                    )
                if tuple(val.symbols) != tuple(self.symbols):
                    raise ValueError(f"fields['{slot}'] 标的列表与 Panel 不一致。")
                parsed_fields[slot] = val
        self.fields: Mapping[str, FieldTable] = MappingProxyType(parsed_fields)

    @property
    def is_tradable(self) -> np.ndarray:
        """双向均可交易掩码 (can_buy & can_sell)，懒缓存避免逐 Bar 重复全矩阵分配"""
        if self.can_buy is self.can_sell:
            return self.can_buy
        if self._is_tradable_cache is None:
            cached = np.ascontiguousarray(self.can_buy & self.can_sell, dtype=np.bool_)
            self._is_tradable_cache = _readonly_array_view(cached) if self._is_readonly else cached
        return self._is_tradable_cache

    def get_symbol_idx(self, symbol: Union[str, int, np.integer]) -> int:
        """O(1) 解析标的代码或整数索引"""
        return _resolve_symbol_idx(symbol, self.symbol_to_idx, self.n_symbols, "Panel")

    def _get_array(self, name: str) -> np.ndarray:
        """统一按字段名类型安全反射解析底层矩阵（先公开 ndarray 属性，后 extra）"""
        if not isinstance(name, str):
            raise TypeError(f"字段名必须为 str，实际为: {type(name).__name__}")
        if not name.startswith("_"):
            val = getattr(self, name, None)
            if isinstance(val, np.ndarray):
                return val
        if name in self.extra:
            return self.extra[name]
        raise KeyError(f"Panel 中不存在或未提供字段 '{name}'。")

    def add_matrix(
        self,
        name: str,
        source: Any,
        *,
        offset: Union[int, float, timedelta, str] = 0,
        fields: Optional[Sequence[str]] = None,
        source_dates: Optional[Any] = None,
        symbols: Optional[Sequence[str]] = None,
    ) -> "Panel":
        """
        不可变浅克隆追加/替换 Panel.matrix 平行二维矩阵 (T, M)，返回新 Panel（零数组拷贝）。

        支持源类型：
        - 已对齐 `Matrix`：校验 dates 一致后直接挂载（可选 `fields` 筛选）；
        - `MatrixData`（鸭子类型）：按 `offset` 偏移后做防未来 `asof` 对齐；
        - Polars `DataFrame`/`LazyFrame`：含 `symbol` 列按长表透视，无 `symbol` 列视为单标的 `M=1` 宽表，偏移后 `asof` 对齐；
        - `Dict[str, np.ndarray]` 或单 `np.ndarray`：结合 `source_dates` 与可选 `symbols` 统一转二维后 `asof` 对齐。
        """
        slot = _validate_slot_name(name, "matrix")
        new_matrix = dict(self.matrix)
        new_matrix[slot] = _normalize_matrix_source(
            slot,
            source,
            self.dates,
            offset=offset,
            fields=fields,
            source_dates=source_dates,
            symbols=symbols,
        )
        return self._clone(matrix=new_matrix)

    def add_event(
        self,
        name: str,
        source: Union[EventTable, pl.DataFrame, pl.LazyFrame],
        *,
        align_by: Literal["exact", "day", "asof"] = "exact",
        offset: Union[int, float, timedelta, str] = 0,
        filter_symbols: bool = False,
        tz: str = "UTC",
    ) -> "Panel":
        """
        不可变浅克隆追加/替换 Panel.events 离散事件表，返回新 Panel（零数组拷贝）。
        支持已对齐 `EventTable` 或 Polars `DataFrame`/`LazyFrame`。
        """
        slot = _validate_slot_name(name, "events")
        if isinstance(source, EventTable):
            if (
                align_by != "exact"
                or parse_offset_ms(offset) != 0
                or filter_symbols
                or tz.upper() != "UTC"
            ):
                raise ValueError(
                    f"events['{slot}'] 已为对齐的 EventTable 实例，"
                    "不支持 align_by / offset / filter_symbols / tz 参数。"
                )
            if not np.array_equal(source.dates, self.dates) or tuple(source.symbols) != tuple(self.symbols):
                raise ValueError(f"events['{slot}'] 的时间轴或标的列表与 Panel 不一致。")
            et = source
        else:
            offset_ms = resolve_offset_ms(
                offset, warn_negative=True, context=f"events['{slot}']", stacklevel=3
            )
            et = EventTable.from_df(
                source,
                self.dates,
                self.symbols,
                align_by=align_by,
                tz=tz,
                offset=offset_ms,
                filter_symbols=filter_symbols,
                _warn_negative=False,
            )
        new_events = dict(self.events)
        new_events[slot] = et
        return self._clone(events=new_events)

    def add_field(
        self,
        name: str,
        source: Union[FieldTable, pl.DataFrame, pl.LazyFrame],
    ) -> "Panel":
        """
        不可变浅克隆追加/替换 Panel.fields 静态属性表，返回新 Panel（零数组拷贝）。
        支持已对齐 `FieldTable` 或 Polars `DataFrame`/`LazyFrame`。
        """
        slot = _validate_slot_name(name, "fields")
        if isinstance(source, FieldTable):
            if tuple(source.symbols) != tuple(self.symbols):
                raise ValueError(f"fields['{slot}'] 标的列表与 Panel 不一致。")
            ft = source
        else:
            ft = FieldTable.from_df(source, self.symbols)
        new_fields = dict(self.fields)
        new_fields[slot] = ft
        return self._clone(fields=new_fields)

    def __getitem__(self, key: Any) -> Any:
        """
        统一多维索引（内置行情/复权/量额/掩码列 + extra）：
        - `panel['adj_close']` -> (T, N) ndarray
        - `panel['adj_close', -20:]` -> (<=20, N) ndarray
        - `panel['adj_close', -20:, 'sh.600000']` -> (<=20,) ndarray
        - `panel['close', -1, 'sh.600000']` -> float
        """
        return _dispatch_getitem(
            key,
            self._get_array,
            self.symbol_to_idx,
            self.n_symbols,
            "Panel",
            error_msg="Panel 下标格式必须为 panel[col]、panel[col, time] 或 panel[col, time, symbol]。",
        )

    def _clone(self, **overrides: Any) -> "Panel":
        """单点克隆构造，供 slice / with_tradable 复用，杜绝字段漂移"""
        kwargs: Dict[str, Any] = {
            "dates": self.dates,
            "symbols": self.symbols,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "adj_factors": None,
            "_precomputed_adj_factors": self.adj_factors if self.has_adj else None,
            "_precomputed_adj": (
                (self.adj_open, self.adj_high, self.adj_low, self.adj_close)
                if self.has_adj
                else None
            ),
            "volume": self.volume,
            "amount": self.amount,
            "can_buy": self.can_buy,
            "can_sell": self.can_sell,
            "benchmark": self.benchmark,
            "extra": dict(self.extra),
            "matrix": dict(self.matrix) or None,
            "events": dict(self.events) or None,
            "fields": dict(self.fields) or None,
            "tz": self.tz,
            "_ffill_close": self.ffill_close,
        }
        kwargs.update(overrides)
        return Panel(**kwargs)

    def slice(self, end: int, *, start: int = 0) -> "Panel":
        """
        沿时间轴零拷贝截取子面板 [start:end]，供防未来截断自检与区间切片使用。
        `start` 强制关键字，防止与 Python `[start:end]` 位置顺序混淆。
        同步截断 extra、matrix 与 events，保证严格零未来泄漏。
        """
        if not (0 <= start < end <= self.n_steps):
            raise ValueError(
                f"非法切片区间 [{start}:{end}]，有效范围为 0 <= start < end <= {self.n_steps}"
            )
        sl = slice(start, end)
        extra_sliced = {k: v[sl] for k, v in self.extra.items()}
        matrix_sliced = {k: m.slice(end, start=start) for k, m in self.matrix.items()}
        events_sliced = {k: ev.slice(end, start=start) for k, ev in self.events.items()}
        ffill_sliced = self.ffill_close[sl] if start == 0 else None
        adj_factors_sliced = self.adj_factors[sl] if self.adj_factors is not None else None
        precomputed_adj = (
            (self.adj_open[sl], self.adj_high[sl], self.adj_low[sl], self.adj_close[sl])
            if self.has_adj
            else None
        )

        return self._clone(
            dates=self.dates[sl],
            open=self.open[sl],
            high=self.high[sl],
            low=self.low[sl],
            close=self.close[sl],
            adj_factors=None,
            _precomputed_adj_factors=adj_factors_sliced,
            _precomputed_adj=precomputed_adj,
            volume=self.volume[sl] if self.volume is not None else None,
            amount=self.amount[sl] if self.amount is not None else None,
            can_buy=self.can_buy[sl],
            can_sell=self.can_sell[sl],
            benchmark=self.benchmark[sl] if self.benchmark is not None else None,
            extra=extra_sliced,
            matrix=matrix_sliced or None,
            events=events_sliced or None,
            _ffill_close=ffill_sliced,
        )

    def readonly_view(self) -> "Panel":
        """返回零拷贝全只读视图 Panel（所有底层数组、字典与事件/属性表均禁止原地修改）"""
        ro = object.__new__(Panel)
        ro.dates = _readonly_array_view(self.dates)
        ro.symbols = tuple(self.symbols)
        ro.symbol_to_idx = MappingProxyType(dict(self.symbol_to_idx))
        ro.shape = self.shape
        ro.n_steps = self.n_steps
        ro.n_symbols = self.n_symbols
        ro.tz = self.tz

        ro.open = _readonly_array_view(self.open)
        ro.high = _readonly_array_view(self.high)
        ro.low = _readonly_array_view(self.low)
        ro.close = _readonly_array_view(self.close)
        ro.has_adj = self.has_adj
        if self.has_adj:
            ro.adj_open = _readonly_array_view(self.adj_open)
            ro.adj_high = _readonly_array_view(self.adj_high)
            ro.adj_low = _readonly_array_view(self.adj_low)
            ro.adj_close = _readonly_array_view(self.adj_close)
            ro.adj_factors = (
                _readonly_array_view(self.adj_factors) if self.adj_factors is not None else None
            )
        else:
            ro.adj_open = ro.open
            ro.adj_high = ro.high
            ro.adj_low = ro.low
            ro.adj_close = ro.close
            ro.adj_factors = None

        ro.volume = _readonly_array_view(self.volume) if self.volume is not None else None
        ro.amount = _readonly_array_view(self.amount) if self.amount is not None else None
        ro.can_buy = _readonly_array_view(self.can_buy)
        ro.can_sell = (
            ro.can_buy if self.can_buy is self.can_sell else _readonly_array_view(self.can_sell)
        )
        ro.ffill_close = _readonly_array_view(self.ffill_close)
        ro.benchmark = _readonly_array_view(self.benchmark) if self.benchmark is not None else None
        ro.extra = MappingProxyType({k: _readonly_array_view(v) for k, v in self.extra.items()})
        ro.matrix = MappingProxyType({k: m.readonly_view() for k, m in self.matrix.items()})
        ro.events = MappingProxyType({k: ev.readonly_view() for k, ev in self.events.items()})
        ro.fields = MappingProxyType({k: fd.readonly_view() for k, fd in self.fields.items()})
        ro._is_tradable_cache = None
        ro._is_readonly = True
        return ro

    def with_tradable(
        self,
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
    ) -> "Panel":
        """返回共享价格内存、仅替换可交易掩码的新 Panel（不可变风格）"""
        return self._clone(
            can_buy=can_buy if can_buy is not None else self.can_buy,
            can_sell=can_sell if can_sell is not None else self.can_sell,
        )

    @classmethod
    def from_matrix(
        cls,
        raw: Any,
        *,
        adj_factors: Optional[Any] = None,
        adj_factor_col: str = "back_adj_factor",
        adj_from_pre_close: bool = False,
        tz: Optional[str] = None,
        benchmark: Optional[Any] = None,
        extra: Optional[Dict[str, Any]] = None,
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
        is_tradable: Optional[np.ndarray] = None,
    ) -> "Panel":
        """
        从 cq.data.MatrixData（或遵循 dates/symbols/arrays 鸭子协议的对象）零拷贝构建主矩阵 Panel。
        平行数据源（matrix / events / fields）统一通过 `.add_matrix()` / `.add_event()` / `.add_field()` 链式挂载。

        支持三种正向复权模式（零除法反推）：
        1. `adj_factors`：传入 `cq.data.AdjustmentFactors`、稀疏复权因子事件表 (`DataFrame`/`LazyFrame`)
           或 `(T, N)` 因子矩阵，原生兼容 1d/5m/1m 全周期；
        2. `adj_from_pre_close=True`：基于 `raw` 中的 `pre_close`/`preclose` 列正向累乘推导（仅日线及以上）；
        3. 快捷模式（两者均省略，如直接传后复权 `MatrixData`）：`has_adj=False`，零拷贝共享。
        """
        if not _is_matrix_data_like(raw):
            raise TypeError(
                f"raw 必须为 MatrixData（具备 dates/symbols/arrays 属性），实际为: {type(raw)}"
            )

        raw_dates_in = np.asarray(raw.dates)
        if not np.issubdtype(raw_dates_in.dtype, np.integer):
            raise TypeError(f"raw.dates 必须为整型时间戳数组，实际 dtype={raw_dates_in.dtype}")
        base_dates = np.ascontiguousarray(raw_dates_in, dtype=np.int64)
        base_symbols = [str(s) for s in raw.symbols]
        raw_arrays: Dict[str, np.ndarray] = raw.arrays

        missing_raw = [f for f in REQUIRED_OHLC_FIELDS if f not in raw_arrays]
        if missing_raw:
            raise ValueError(f"raw MatrixData 缺失必需的 OHLC 字段: {missing_raw}")

        pre_close_arr: Optional[np.ndarray] = None
        if adj_from_pre_close:
            if "pre_close" in raw_arrays:
                pre_close_arr = raw_arrays["pre_close"]
            elif "preclose" in raw_arrays:
                pre_close_arr = raw_arrays["preclose"]
            else:
                raise ValueError(
                    "adj_from_pre_close=True 时，raw MatrixData 必须包含 'pre_close' 或 'preclose' 字段。"
                )

        # 解析 benchmark（支持 1D 数组或单标的 MatrixData）
        bench_arr: Optional[np.ndarray] = None
        if benchmark is not None:
            if _is_matrix_data_like(benchmark):
                b_dates_in = np.asarray(benchmark.dates)
                if not np.issubdtype(b_dates_in.dtype, np.integer):
                    raise TypeError(f"benchmark.dates 必须为整型时间戳数组，实际 dtype={b_dates_in.dtype}")
                b_dates = np.asarray(b_dates_in, dtype=np.int64)
                if not np.array_equal(base_dates, b_dates):
                    raise ValueError("benchmark MatrixData 与主矩阵 dates 时间轴不一致。")
                if "close" not in benchmark.arrays:
                    raise ValueError("benchmark MatrixData 缺失 'close' 字段。")
                b_close = np.asarray(benchmark.arrays["close"], dtype=np.float64)
                if b_close.ndim != 2 or b_close.shape[1] != 1:
                    raise ValueError(
                        f"benchmark MatrixData 必须仅包含 1 个标的，实际列数: "
                        f"{b_close.shape[1] if b_close.ndim == 2 else b_close.shape}"
                    )
                bench_arr = np.ascontiguousarray(b_close[:, 0], dtype=np.float64)
            else:
                bench_arr = np.asarray(benchmark, dtype=np.float64)

        # 解析 extra（严格仅接受与主矩阵同池的 (T, N) 或全局 (T,) 数组，或同标的池单字段 MatrixData）
        parsed_extra: Dict[str, np.ndarray] = {}
        if extra:
            for key, val in extra.items():
                if _is_matrix_data_like(val):
                    if len(val.arrays) != 1:
                        raise ValueError(
                            f"extra['{key}'] 为多字段 MatrixData ({list(val.arrays.keys())})，"
                            f"请显式传入单个数组如 mat['field']。"
                        )
                    _validate_matrix_alignment(base_dates, base_symbols, val, f"extra['{key}']")
                    parsed_extra[key] = next(iter(val.arrays.values()))
                else:
                    parsed_extra[key] = np.asarray(val)

        # 将 raw 中除基础列外的其他字段自动透传至 extra（不覆盖显式 extra）
        base_fields = set(REQUIRED_OHLC_FIELDS) | {"volume", "amount"}
        for field_name, arr in raw_arrays.items():
            if field_name not in base_fields and field_name not in parsed_extra:
                parsed_extra[field_name] = arr

        return cls(
            dates=base_dates,
            symbols=base_symbols,
            open=raw_arrays["open"],
            high=raw_arrays["high"],
            low=raw_arrays["low"],
            close=raw_arrays["close"],
            adj_factors=adj_factors,
            adj_factor_col=adj_factor_col,
            adj_from_pre_close=adj_from_pre_close,
            pre_close=pre_close_arr,
            tz=tz,
            volume=raw_arrays.get("volume"),
            amount=raw_arrays.get("amount"),
            can_buy=can_buy,
            can_sell=can_sell,
            is_tradable=is_tradable,
            benchmark=bench_arr,
            extra=parsed_extra or None,
        )

    @classmethod
    def from_df(
        cls,
        df: Union[pl.DataFrame, pl.LazyFrame],
        *,
        adj_factor_col: Optional[str] = None,
        adj_factors: Optional[Any] = None,
        adj_from_pre_close: bool = False,
        tz: Optional[str] = None,
        extra_cols: Optional[Sequence[str]] = None,
        benchmark: Optional[np.ndarray] = None,
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
        is_tradable: Optional[np.ndarray] = None,
    ) -> "Panel":
        """
        从 Polars DataFrame / LazyFrame 单趟构建主矩阵 Panel（便于独立脚本与单元测试）。
        平行数据源（matrix / events / fields）统一通过 `.add_matrix()` / `.add_event()` / `.add_field()` 链式挂载。
        """
        df = _collect_polars_df(df, "df")
        if df.is_empty():
            raise ValueError("无法从空 DataFrame 构建 Panel。")

        missing_ohlc = [c for c in REQUIRED_OHLC_FIELDS if c not in df.columns]
        if missing_ohlc:
            raise ValueError(f"DataFrame 缺失必需的 OHLC 列: {missing_ohlc}")

        dates, symbols, df_std, _fill = _pivot_long_df(df, "DataFrame")

        open_mat = _fill("open")
        high_mat = _fill("high")
        low_mat = _fill("low")
        close_mat = _fill("close")
        vol_mat = _fill("volume") if "volume" in df_std.columns else None
        amt_mat = _fill("amount") if "amount" in df_std.columns else None

        if adj_factor_col is not None and adj_factors is not None:
            raise ValueError("adj_factor_col 与 adj_factors 互斥，请勿同时传入。")
        resolved_adj_factors: Any = adj_factors
        if adj_factor_col is not None:
            if adj_factor_col not in df_std.columns:
                raise ValueError(f"指定的复权因子列 '{adj_factor_col}' 不存在。")
            resolved_adj_factors = _fill(adj_factor_col)

        pre_close_mat: Optional[np.ndarray] = None
        if adj_from_pre_close:
            if "pre_close" in df_std.columns:
                pre_close_mat = _fill("pre_close")
            elif "preclose" in df_std.columns:
                pre_close_mat = _fill("preclose")
            else:
                raise ValueError(
                    "adj_from_pre_close=True 时，DataFrame 必须包含 'pre_close' 或 'preclose' 列。"
                )

        extra_dict: Dict[str, np.ndarray] = {}
        if extra_cols:
            for col in extra_cols:
                if col not in df_std.columns:
                    raise ValueError(f"指定的 extra 列 '{col}' 不存在。")
                if not (df_std[col].dtype.is_numeric() or df_std[col].dtype == pl.Boolean):
                    raise ValueError(
                        f"extra 列 '{col}' 为非数值/布尔类型 ({df_std[col].dtype})，无法构建矩阵。"
                    )
                extra_dict[col] = _fill(col)

        return cls(
            dates=dates,
            symbols=symbols,
            open=open_mat,
            high=high_mat,
            low=low_mat,
            close=close_mat,
            adj_factors=resolved_adj_factors,
            adj_from_pre_close=adj_from_pre_close,
            pre_close=pre_close_mat,
            tz=tz,
            volume=vol_mat,
            amount=amt_mat,
            can_buy=can_buy,
            can_sell=can_sell,
            is_tradable=is_tradable,
            benchmark=benchmark,
            extra=extra_dict or None,
        )

    def matrix_to_frame(
        self,
        matrices: Union[np.ndarray, Mapping[str, np.ndarray]],
        *,
        name: str = "value",
        drop_nan: bool = True,
        drop_zero: bool = False,
        float_dtype: Literal["float32", "float64"] = "float64",
        tz: str = "UTC",
    ) -> pl.DataFrame:
        """
        将单个或多个 `(T, N)` 矩阵对齐转换为与 `cq.data.write` 完全兼容的 Polars 标准长表
        (`timestamp`, `datetime`, `symbol`, `<col...>`)。

        支持稀疏过滤（`drop_nan=True` 剔除全列均为 NaN 的单元格；`drop_zero=True` 剔除全列均为 0 的单元格）
        与浮点精度降维（`float_dtype="float32"` 可将大规模因子 Parquet 体积再缩减 ~50%）。
        """
        if isinstance(matrices, Mapping):
            if not matrices:
                raise ValueError("matrices 字典不能为空。")
            items: Mapping[str, np.ndarray] = matrices
            for col_name in items:
                if not isinstance(col_name, str) or not col_name.strip():
                    raise ValueError(f"列名必须为非空字符串，实际为 {col_name!r}。")
                if col_name in ("timestamp", "datetime", "symbol"):
                    raise ValueError(f"列名不能与内置坐标列重名: {col_name!r}。")
        else:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"name 必须为非空字符串，实际为 {name!r}。")
            if name in ("timestamp", "datetime", "symbol"):
                raise ValueError(f"name 不能与内置坐标列重名: {name!r}。")
            items = {name: matrices}

        # 形状、实数/布尔 dtype 与 float_dtype 校验单点收敛于 matrix_dict_to_frame（SSOT）
        return matrix_dict_to_frame(
            self.dates,
            self.symbols,
            items,
            drop_nan=drop_nan,
            drop_zero=drop_zero,
            float_dtype=float_dtype,
            tz=tz,
        )

    def __repr__(self) -> str:
        return (
            f"<Panel: T={self.n_steps}, N={self.n_symbols}, "
            f"adj={self.has_adj}, benchmark={self.benchmark is not None}, "
            f"extra={list(self.extra.keys())}, "
            f"matrix={list(self.matrix.keys())}, "
            f"events={list(self.events.keys())}, fields={list(self.fields.keys())}>"
        )
