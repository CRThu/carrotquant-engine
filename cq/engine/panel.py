"""
统一行情数据面板 (cq.engine.panel)

作为 CarrotQuant Engine 的统一数据面板（SSOT），原生零拷贝对接
cq.data.MatrixData，并组合 EventTable / FieldTable 完整覆盖 timeseries / events / fields 三模态。
"""

from types import MappingProxyType
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
from numba import njit
import numpy as np
import polars as pl

from cq.engine.tables import EventTable, FieldTable, _collect_polars_df
from cq.engine.time_utils import extract_timestamps_series, timestamps_to_day_keys

REQUIRED_OHLC_FIELDS: Tuple[str, ...] = ("open", "high", "low", "close")


def is_real_numeric_or_bool(dtype: np.dtype) -> bool:
    """校验 NumPy dtype 是否为实数（浮点/整型）或布尔类型，拒绝复数/字符串/对象数组"""
    return (
        np.issubdtype(dtype, np.floating)
        or np.issubdtype(dtype, np.integer)
        or dtype == np.bool_
    )


def nan_safe_float(val: Optional[float]) -> Optional[float]:
    """将 NaN/Inf/None 转为 None，供 JSON 序列化使用"""
    if val is None:
        return None
    f = float(val)
    return None if (np.isnan(f) or np.isinf(f)) else f


def _as_2d_float64(arr: Any, name: str, expected_shape: Tuple[int, int]) -> np.ndarray:
    """校验并转为 C-Contiguous float64 2D 数组（已满足条件时零拷贝）"""
    mat = np.asarray(arr)
    if mat.ndim != 2 or mat.shape != expected_shape:
        raise ValueError(
            f"字段 '{name}' 形状必须为 {expected_shape}，实际为 {mat.shape}"
        )
    return np.ascontiguousarray(mat, dtype=np.float64)


def _as_2d_bool(arr: Any, name: str, expected_shape: Tuple[int, int]) -> np.ndarray:
    """校验并转为 C-Contiguous bool 2D 数组（严禁浮点 NaN 静默转为 True）"""
    mat = np.asarray(arr)
    if mat.dtype != np.bool_:
        raise TypeError(
            f"掩码 '{name}' 必须为 bool 类型数组，实际 dtype={mat.dtype}。"
        )
    if mat.ndim != 2 or mat.shape != expected_shape:
        raise ValueError(
            f"掩码 '{name}' 形状必须为 {expected_shape}，实际为 {mat.shape}"
        )
    return np.ascontiguousarray(mat, dtype=np.bool_)


def _readonly_array_view(arr: np.ndarray) -> np.ndarray:
    """创建零拷贝只读视图，不影响原数组可写状态"""
    view = arr.view()
    view.flags.writeable = False
    return view


@njit(nogil=True, cache=True)
def _derive_factors_from_pre_close_2d(
    close: np.ndarray,
    ffill_close: np.ndarray,
    pre_close: np.ndarray,
) -> np.ndarray:
    """
    基于交易所盘前公布的 pre_close 与前有效收盘 ffill_close[t-1] 正向累乘推导后复权因子矩阵 (T, N)。
    停牌日（close 非有限或 <= 0）直接沿用前一日因子，避免数据源在停牌日填充除权参考价时重复累乘；
    仅在有效交易日且 abs(prev_close - pre_close) > 1e-6 时累乘 ratio = prev_close / pre_close。
    """
    n_steps, n_symbols = close.shape
    out = np.empty((n_steps, n_symbols), dtype=np.float64)
    for j in range(n_symbols):
        factor = 1.0
        out[0, j] = 1.0
        for i in range(1, n_steps):
            c = close[i, j]
            if np.isfinite(c) and c > 0.0:
                prev_c = ffill_close[i - 1, j]
                pc = pre_close[i, j]
                if (
                    np.isfinite(prev_c)
                    and prev_c > 0.0
                    and np.isfinite(pc)
                    and pc > 0.0
                    and abs(prev_c - pc) > 1e-6
                ):
                    factor *= prev_c / pc
            out[i, j] = factor
    return out


@njit(nogil=True, cache=True)
def _ffill_positive_2d(mat: np.ndarray) -> np.ndarray:
    """沿时间轴 (axis=0) 单趟前向填充有限且 > 0 的有效价格，零临时数组分配"""
    n_steps, n_symbols = mat.shape
    out = np.empty((n_steps, n_symbols), dtype=np.float64)
    for j in range(n_symbols):
        last = np.nan
        for i in range(n_steps):
            v = mat[i, j]
            if np.isfinite(v) and v > 0.0:
                last = v
            out[i, j] = last
    return out


@njit(nogil=True, cache=True)
def _has_duplicate_flat_idx(flat_idx: np.ndarray, total_size: int) -> bool:
    """O(M) 单趟布尔位图判重，遇首个重复即熔断返回，避免 O(M log M) 全排序"""
    seen = np.zeros(total_size, dtype=np.uint8)
    for i in range(flat_idx.size):
        idx = flat_idx[i]
        if seen[idx] != 0:
            return True
        seen[idx] = 1
    return False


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
    n_steps, n_symbols = int(dates.size), len(symbols)
    out = np.ones((n_steps, n_symbols), dtype=np.float64)
    if df_in.is_empty():
        return out

    if "symbol" not in df_in.columns:
        raise ValueError("adj_factors 事件表缺失必需列: 'symbol'")
    if factor_col not in df_in.columns:
        raise ValueError(f"adj_factors 事件表缺失复权因子列: '{factor_col}'")

    ts_series = extract_timestamps_series(df_in)
    if ts_series.null_count() > 0:
        raise ValueError("adj_factors 事件表的时间列包含 null 值。")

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
        raise ValueError(f"'{label}' 与主矩阵的 symbols 标的列表不一致，禁止静默错位。")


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
        extra: 额外对齐数值矩阵字典，支持 (T, N) 或 (T,) 形状。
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
        adj_tz: str = "UTC",
        volume: Optional[np.ndarray] = None,
        amount: Optional[np.ndarray] = None,
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
        is_tradable: Optional[np.ndarray] = None,
        benchmark: Optional[np.ndarray] = None,
        extra: Optional[Dict[str, np.ndarray]] = None,
        events: Optional[Dict[str, Union[EventTable, pl.DataFrame, pl.LazyFrame]]] = None,
        fields: Optional[Dict[str, Union[FieldTable, pl.DataFrame, pl.LazyFrame]]] = None,
        event_align_by: Literal["exact", "day"] = "exact",
        event_tz: str = "UTC",
        _ffill_close: Optional[np.ndarray] = None,
        _precomputed_adj: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    ):
        raw_dates = np.asarray(dates)
        if raw_dates.ndim != 1 or raw_dates.size == 0:
            raise ValueError(f"dates 必须为非空 1D 数组，实际形状: {raw_dates.shape}")
        if not np.issubdtype(raw_dates.dtype, np.integer):
            raise TypeError(f"dates 必须为整型时间戳数组，实际 dtype={raw_dates.dtype}")
        dates_arr = np.ascontiguousarray(raw_dates, dtype=np.int64)
        if dates_arr.size > 1 and not np.all(dates_arr[1:] > dates_arr[:-1]):
            raise ValueError("dates 必须严格升序且无重复时间戳。")

        sym_list = [str(s) for s in symbols]
        if len(sym_list) == 0:
            raise ValueError("symbols 不能为空。")
        if len(set(sym_list)) != len(sym_list):
            raise ValueError("symbols 包含重复标的代码。")

        expected_shape = (int(dates_arr.size), len(sym_list))

        self.dates: np.ndarray = dates_arr
        self.symbols: List[str] = sym_list
        self.symbol_to_idx: Dict[str, int] = {s: i for i, s in enumerate(sym_list)}
        self.shape: Tuple[int, int] = expected_shape
        self.n_steps, self.n_symbols = expected_shape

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
        if adj_factors is not None:
            self.adj_factors: Optional[np.ndarray] = _resolve_adj_factors_matrix(
                adj_factors,
                self.dates,
                self.symbols,
                self.open,
                self.close,
                factor_col=adj_factor_col,
                tz=adj_tz,
            )
            self.has_adj: bool = True
        elif adj_from_pre_close:
            if pre_close is None:
                raise ValueError("adj_from_pre_close=True 时必须提供 pre_close 矩阵。")
            day_keys = timestamps_to_day_keys(self.dates, adj_tz)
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
                arr = np.asarray(val)
                if arr.shape == expected_shape or arr.shape == (self.n_steps,):
                    validated_extra[str(key)] = np.ascontiguousarray(arr)
                else:
                    raise ValueError(
                        f"extra['{key}'] 形状必须为 {expected_shape} 或 {(self.n_steps,)}，"
                        f"实际为 {arr.shape}"
                    )
        self.extra: Dict[str, np.ndarray] = validated_extra

        # 离散事件表（适配 cq.data.events）
        parsed_events: Dict[str, EventTable] = {}
        if events:
            for key, val in events.items():
                if isinstance(val, EventTable):
                    if not np.array_equal(val.dates, self.dates) or val.symbols != self.symbols:
                        raise ValueError(
                            f"events['{key}'] 的时间轴或标的列表与 Panel 不一致。"
                        )
                    parsed_events[str(key)] = val
                else:
                    parsed_events[str(key)] = EventTable.from_df(
                        val, self.dates, self.symbols, align_by=event_align_by, tz=event_tz
                    )
        self.events: Dict[str, EventTable] = parsed_events

        # 静态属性表（适配 cq.data.fields）
        parsed_fields: Dict[str, FieldTable] = {}
        if fields:
            for key, val in fields.items():
                if isinstance(val, FieldTable):
                    if val.symbols != self.symbols:
                        raise ValueError(f"fields['{key}'] 标的列表与 Panel 不一致。")
                    parsed_fields[str(key)] = val
                else:
                    parsed_fields[str(key)] = FieldTable.from_df(val, self.symbols)
        self.fields: Dict[str, FieldTable] = parsed_fields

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
        if isinstance(symbol, (int, np.integer)) and not isinstance(symbol, bool):
            idx = int(symbol)
            if 0 <= idx < self.n_symbols:
                return idx
            raise IndexError(f"标的索引 {idx} 超出范围 [0, {self.n_symbols - 1}]。")
        if isinstance(symbol, str):
            if symbol in self.symbol_to_idx:
                return self.symbol_to_idx[symbol]
            raise KeyError(f"标的代码 '{symbol}' 不在当前 Panel 中。")
        raise TypeError(f"不支持的标的索引类型: {type(symbol)}")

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

    def _resolve_symbol_key(self, sym_key: Any) -> Any:
        """将标的代码/代码列表解析为 NumPy 可用整数下标，原样透传 slice/ndarray"""
        if isinstance(sym_key, str):
            return self.get_symbol_idx(sym_key)
        if isinstance(sym_key, (int, np.integer)) and not isinstance(sym_key, bool):
            return self.get_symbol_idx(sym_key)
        if isinstance(sym_key, (list, tuple)):
            return [self.get_symbol_idx(s) for s in sym_key]
        return sym_key

    def _index_array(
        self,
        arr: np.ndarray,
        time_key: Any = None,
        sym_key: Any = None,
        *,
        has_time: bool = False,
        has_sym: bool = False,
        readonly: bool = False,
    ) -> Any:
        """按 (time, symbol) 统一切片/索引数组（供 Panel.__getitem__ 与 Context.__getitem__ 共享）"""
        if has_sym:
            if arr.ndim != 2:
                raise IndexError("1D 字段不支持按标的索引。")
            res = arr[time_key, self._resolve_symbol_key(sym_key)]
        elif has_time:
            res = arr[time_key]
        else:
            res = arr

        if isinstance(res, np.ndarray):
            return _readonly_array_view(res) if readonly else res
        if isinstance(res, np.generic):
            return res.item()
        return res

    def __getitem__(self, key: Any) -> Any:
        """
        统一多维索引（内置行情/复权/量额/掩码列 + extra）：
        - `panel['adj_close']` -> (T, N) ndarray
        - `panel['adj_close', -20:]` -> (<=20, N) ndarray
        - `panel['adj_close', -20:, 'sh.600000']` -> (<=20,) ndarray
        - `panel['close', -1, 'sh.600000']` -> float
        """
        if isinstance(key, str):
            return self._get_array(key)
        if isinstance(key, tuple) and 1 <= len(key) <= 3:
            arr = self._get_array(key[0])
            if len(key) == 1:
                return arr
            if len(key) == 2:
                return self._index_array(arr, time_key=key[1], has_time=True)
            return self._index_array(
                arr, time_key=key[1], sym_key=key[2], has_time=True, has_sym=True
            )
        raise KeyError(
            "Panel 下标格式必须为 panel[col]、panel[col, time] 或 panel[col, time, symbol]。"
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
            "adj_factors": self.adj_factors,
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
            "events": dict(self.events) or None,
            "fields": dict(self.fields) or None,
            "_ffill_close": self.ffill_close,
        }
        kwargs.update(overrides)
        return Panel(**kwargs)

    def slice(self, end: int, start: int = 0) -> "Panel":
        """
        沿时间轴零拷贝截取子面板 [start:end]，供防未来截断自检与区间切片使用。
        同步截断 extra 与 events，保证严格零未来泄漏。
        """
        if not (0 <= start < end <= self.n_steps):
            raise ValueError(
                f"非法切片区间 [{start}:{end}]，有效范围为 0 <= start < end <= {self.n_steps}"
            )
        sl = slice(start, end)
        extra_sliced = {k: v[sl] for k, v in self.extra.items()}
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
            adj_factors=adj_factors_sliced,
            _precomputed_adj=precomputed_adj,
            volume=self.volume[sl] if self.volume is not None else None,
            amount=self.amount[sl] if self.amount is not None else None,
            can_buy=self.can_buy[sl],
            can_sell=self.can_sell[sl],
            benchmark=self.benchmark[sl] if self.benchmark is not None else None,
            extra=extra_sliced,
            events=events_sliced or None,
            _ffill_close=ffill_sliced,
        )

    def readonly_view(self) -> "Panel":
        """返回零拷贝全只读视图 Panel（所有底层数组、字典与事件/属性表均禁止原地修改）"""
        ro = object.__new__(Panel)
        ro.dates = _readonly_array_view(self.dates)
        ro.symbols = list(self.symbols)
        ro.symbol_to_idx = MappingProxyType(dict(self.symbol_to_idx))
        ro.shape = self.shape
        ro.n_steps = self.n_steps
        ro.n_symbols = self.n_symbols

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
        adj_tz: str = "UTC",
        benchmark: Optional[Any] = None,
        extra: Optional[Dict[str, Any]] = None,
        events: Optional[Dict[str, Union[EventTable, pl.DataFrame, pl.LazyFrame]]] = None,
        fields: Optional[Dict[str, Union[FieldTable, pl.DataFrame, pl.LazyFrame]]] = None,
        event_align_by: Literal["exact", "day"] = "exact",
        event_tz: str = "UTC",
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
        is_tradable: Optional[np.ndarray] = None,
    ) -> "Panel":
        """
        从 cq.data.MatrixData（或遵循 dates/symbols/arrays 鸭子协议的对象）零拷贝构建 Panel。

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

        # 解析 extra（支持直接传 NumPy 数组或单字段 MatrixData）
        parsed_extra: Dict[str, np.ndarray] = {}
        if extra:
            for key, val in extra.items():
                if _is_matrix_data_like(val):
                    _validate_matrix_alignment(base_dates, base_symbols, val, f"extra['{key}']")
                    if len(val.arrays) != 1:
                        raise ValueError(
                            f"extra['{key}'] 为多字段 MatrixData ({list(val.arrays.keys())})，"
                            f"请显式传入单个数组如 mat['field']。"
                        )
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
            adj_tz=adj_tz,
            volume=raw_arrays.get("volume"),
            amount=raw_arrays.get("amount"),
            can_buy=can_buy,
            can_sell=can_sell,
            is_tradable=is_tradable,
            benchmark=bench_arr,
            extra=parsed_extra or None,
            events=events,
            fields=fields,
            event_align_by=event_align_by,
            event_tz=event_tz,
        )

    @classmethod
    def from_df(
        cls,
        df: Union[pl.DataFrame, pl.LazyFrame],
        *,
        adj_factor_col: Optional[str] = None,
        adj_factors: Optional[Any] = None,
        adj_from_pre_close: bool = False,
        adj_tz: str = "UTC",
        extra_cols: Optional[Sequence[str]] = None,
        benchmark: Optional[np.ndarray] = None,
        events: Optional[Dict[str, Union[EventTable, pl.DataFrame, pl.LazyFrame]]] = None,
        fields: Optional[Dict[str, Union[FieldTable, pl.DataFrame, pl.LazyFrame]]] = None,
        event_align_by: Literal["exact", "day"] = "exact",
        event_tz: str = "UTC",
        can_buy: Optional[np.ndarray] = None,
        can_sell: Optional[np.ndarray] = None,
        is_tradable: Optional[np.ndarray] = None,
    ) -> "Panel":
        """
        从 Polars DataFrame / LazyFrame 单趟构建 Panel（便于独立脚本与单元测试）。
        """
        df = _collect_polars_df(df, "df")
        if df.is_empty():
            raise ValueError("无法从空 DataFrame 构建 Panel。")

        if "symbol" not in df.columns:
            raise ValueError("DataFrame 缺失必需列: 'symbol'")
        if df["symbol"].null_count() > 0:
            raise ValueError("DataFrame 的 'symbol' 列包含 null 值。")
        missing_ohlc = [c for c in REQUIRED_OHLC_FIELDS if c not in df.columns]
        if missing_ohlc:
            raise ValueError(f"DataFrame 缺失必需的 OHLC 列: {missing_ohlc}")

        ts_series = extract_timestamps_series(df)
        if ts_series.null_count() > 0:
            raise ValueError("DataFrame 的时间列包含 null 值。")
        df_std = df.with_columns(
            pl.col("symbol").cast(pl.String),
            ts_series.alias("_std_ts"),
        )

        dates = (
            df_std.select("_std_ts")
            .unique()
            .sort("_std_ts")["_std_ts"]
            .to_numpy()
            .astype(np.int64)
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
            raise ValueError("DataFrame 存在重复的 (timestamp, symbol) 记录，禁止静默覆盖。")

        def _fill(col_name: str) -> np.ndarray:
            mat = np.full((n_steps, n_symbols), np.nan, dtype=np.float64)
            vals = df_std[col_name].cast(pl.Float64).to_numpy()
            mat.ravel()[flat_idx] = vals
            return mat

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
                if not df_std[col].dtype.is_numeric():
                    raise ValueError(
                        f"extra 列 '{col}' 为非数值类型 ({df_std[col].dtype})，无法构建数值矩阵。"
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
            adj_tz=adj_tz,
            volume=vol_mat,
            amount=amt_mat,
            can_buy=can_buy,
            can_sell=can_sell,
            is_tradable=is_tradable,
            benchmark=benchmark,
            extra=extra_dict or None,
            events=events,
            fields=fields,
            event_align_by=event_align_by,
            event_tz=event_tz,
        )

    def __repr__(self) -> str:
        return (
            f"<Panel: T={self.n_steps}, N={self.n_symbols}, "
            f"adj={self.has_adj}, benchmark={self.benchmark is not None}, "
            f"extra={list(self.extra.keys())}, "
            f"events={list(self.events.keys())}, fields={list(self.fields.keys())}>"
        )


def _resolve_limit_pct(
    panel: Panel,
    limit_pct: Union[float, np.ndarray, Callable[[str], float]],
) -> Union[float, np.ndarray]:
    """将标量、按标的回调或 (N,)/(T, N) 幅度表统一校验为可与 ret(T-1, N) 广播的阈值（允许 +inf 表示无限制）"""
    if callable(limit_pct):
        arr = np.asarray([float(limit_pct(sym)) for sym in panel.symbols], dtype=np.float64)
    elif isinstance(limit_pct, bool):
        raise TypeError("limit_pct 不支持 bool 类型。")
    elif isinstance(limit_pct, (int, float, np.integer, np.floating)):
        val = float(limit_pct)
        if np.isnan(val) or val <= 0.0:
            raise ValueError(f"limit_pct 必须为正数或 +inf，实际为: {limit_pct}")
        return val
    else:
        arr = np.asarray(limit_pct, dtype=np.float64)

    if arr.ndim == 1:
        if arr.shape[0] != panel.n_symbols:
            raise ValueError(
                f"1D limit_pct 长度必须等于标的数量 {panel.n_symbols}，实际为 {arr.shape}"
            )
    elif arr.ndim == 2:
        if arr.shape != panel.shape:
            raise ValueError(
                f"2D limit_pct 形状必须等于 Panel 形状 {panel.shape}，实际为 {arr.shape}"
            )
    else:
        raise ValueError(
            f"limit_pct 数组维度必须为 1D (N,) 或 2D (T, N)，实际为 {arr.ndim}D"
        )

    if np.any(np.isnan(arr)) or np.any(arr <= 0.0):
        raise ValueError("limit_pct 数组中所有元素必须为正数或 +inf（禁止 NaN 与 <= 0）。")
    return arr


def infer_limit_masks(
    panel: Panel,
    *,
    limit_pct: Union[float, np.ndarray, Callable[[str], float]] = 0.098,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    基于一字板形态推导非对称涨跌停可交易掩码 (can_buy, can_sell)。

    Args:
        panel: 统一行情面板。
        limit_pct: 涨跌停幅度（正数百分比，+inf 表示无涨跌停限制），支持 4 种输入：
            - `float`：全市场统一阈值（默认 0.098）；
            - `Callable[[str], float]`：按标的代码一次生成 (N,) 阈值（如区分主板/双创/北交所）；
            - `np.ndarray` `(N,)`：按标的静态阈值；
            - `np.ndarray` `(T, N)`：按日按标的动态阈值（支持历史 ST 戴帽/摘帽与新股前 5 日 `+inf`）。

    判定规则（使用后复权收盘价计算前收涨跌幅，避免除权除息日误判跌停）：
    - 一字涨停：high == low 且 ret >= +limit_pct -> 不可买，可卖。
    - 一字跌停：high == low 且 ret <= -limit_pct -> 不可卖，可买。
    - 停牌（基于 panel 原始可交易掩码）保持买卖均不可交易。
    """
    resolved = _resolve_limit_pct(panel, limit_pct)

    can_buy = panel.can_buy.copy()
    can_sell = panel.can_sell.copy()
    if panel.n_steps < 2:
        return can_buy, can_sell

    # 使用前向填充后的复权收盘价作为前收参考，正确跨越停牌日
    ffill_adj_close = _ffill_positive_2d(panel.adj_close)
    prev_close = ffill_adj_close[:-1]
    curr_close = panel.adj_close[1:]
    valid_prev = (
        np.isfinite(prev_close)
        & (prev_close > 0.0)
        & np.isfinite(curr_close)
        & (curr_close > 0.0)
    )

    # 一字板：原始 high 与 low 严格相等且为正价
    one_tick = (
        np.isfinite(panel.high[1:])
        & np.isfinite(panel.low[1:])
        & (panel.high[1:] > 0.0)
        & np.isclose(panel.high[1:], panel.low[1:], rtol=0.0, atol=1e-8)
    )
    ret = np.where(valid_prev, (curr_close - prev_close) / np.where(valid_prev, prev_close, 1.0), 0.0)

    if isinstance(resolved, np.ndarray):
        thresh = resolved[1:] if resolved.ndim == 2 else resolved[np.newaxis, :]
    else:
        thresh = resolved

    limit_up = valid_prev & one_tick & (ret >= thresh)
    limit_down = valid_prev & one_tick & (ret <= -thresh)

    can_buy[1:] &= ~limit_up
    can_sell[1:] &= ~limit_down
    return can_buy, can_sell
