"""
Panel 纯数组辅助、复权前向填充、一字板涨跌停推断与标准长表导出 (cq.engine.panel_ops)
"""

from datetime import timedelta
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union
from numba import njit
import numpy as np
import polars as pl

from cq.engine.time_utils import resolve_offset_ms, shift_timestamps_ms, ts_array_to_iso_series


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


def sanitize_json_value(val: Any) -> Any:
    """递归将浮点 NaN/Inf 转为 None、NumPy 标量/数组转为原生类型、字典键转为 str，确保严格 JSON 安全"""
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return nan_safe_float(float(val))
    if isinstance(val, np.ndarray):
        return [sanitize_json_value(v) for v in val.tolist()]
    if isinstance(val, dict):
        return {str(k): sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_json_value(v) for v in val]
    return val


def _as_2d_float64(arr: Any, name: str, expected_shape: Tuple[int, int]) -> np.ndarray:
    """校验并转为 C-Contiguous float64 2D 数组（已满足条件时零拷贝）"""
    mat = np.asarray(arr)
    if mat.ndim != 2 or mat.shape != expected_shape:
        raise ValueError(f"字段 '{name}' 形状必须为 {expected_shape}，实际为 {mat.shape}")
    return np.ascontiguousarray(mat, dtype=np.float64)


def _as_2d_bool(arr: Any, name: str, expected_shape: Tuple[int, int]) -> np.ndarray:
    """校验并转为 C-Contiguous bool 2D 数组（严禁浮点 NaN 静默转为 True）"""
    mat = np.asarray(arr)
    if mat.dtype != np.bool_:
        raise TypeError(f"掩码 '{name}' 必须为 bool 类型数组，实际 dtype={mat.dtype}。")
    if mat.ndim != 2 or mat.shape != expected_shape:
        raise ValueError(f"掩码 '{name}' 形状必须为 {expected_shape}，实际为 {mat.shape}")
    return np.ascontiguousarray(mat, dtype=np.bool_)


def _readonly_array_view(arr: np.ndarray) -> np.ndarray:
    """创建零拷贝只读视图，不影响原数组可写状态"""
    view = arr.view()
    view.flags.writeable = False
    return view


def _resolve_symbol_idx(
    symbol: Union[str, int, np.integer],
    symbol_to_idx: Mapping[str, int],
    n_symbols: int,
    owner: str,
) -> int:
    """O(1) 解析标的代码或整数索引（供 Panel / Matrix 共享）"""
    if isinstance(symbol, (int, np.integer)) and not isinstance(symbol, bool):
        idx = int(symbol)
        if 0 <= idx < n_symbols:
            return idx
        raise IndexError(f"标的索引 {idx} 超出范围 [0, {n_symbols - 1}]。")
    if isinstance(symbol, str):
        if symbol in symbol_to_idx:
            return symbol_to_idx[symbol]
        raise KeyError(f"标的代码 '{symbol}' 不在当前 {owner} 中。")
    raise TypeError(f"不支持的标的索引类型: {type(symbol)}")


def _resolve_symbol_key(
    sym_key: Any,
    symbol_to_idx: Mapping[str, int],
    n_symbols: int,
    owner: str,
) -> Any:
    """将标的代码/代码列表解析为 NumPy 可用整数下标，原样透传 slice/ndarray"""
    if isinstance(sym_key, str):
        return _resolve_symbol_idx(sym_key, symbol_to_idx, n_symbols, owner)
    if isinstance(sym_key, (int, np.integer)) and not isinstance(sym_key, bool):
        return _resolve_symbol_idx(sym_key, symbol_to_idx, n_symbols, owner)
    if isinstance(sym_key, (list, tuple)):
        return [_resolve_symbol_idx(s, symbol_to_idx, n_symbols, owner) for s in sym_key]
    return sym_key


def _index_array(
    arr: np.ndarray,
    symbol_to_idx: Mapping[str, int],
    n_symbols: int,
    owner: str,
    time_key: Any = None,
    sym_key: Any = None,
    *,
    has_time: bool = False,
    has_sym: bool = False,
    readonly: bool = False,
) -> Any:
    """按 (time, symbol) 统一切片/索引数组（供 Panel / Matrix / Context 共享）"""
    if has_sym:
        if arr.ndim != 2:
            raise IndexError("1D 字段不支持按标的索引。")
        res = arr[time_key, _resolve_symbol_key(sym_key, symbol_to_idx, n_symbols, owner)]
    elif has_time:
        res = arr[time_key]
    else:
        res = arr

    if isinstance(res, np.ndarray):
        return _readonly_array_view(res) if readonly else res
    if isinstance(res, np.generic):
        return res.item()
    return res


def _dispatch_getitem(
    key: Any,
    get_array: Callable[[str], np.ndarray],
    symbol_to_idx: Mapping[str, int],
    n_symbols: int,
    owner: str,
    *,
    time_end: Optional[int] = None,
    readonly: bool = False,
    error_msg: str,
) -> Any:
    """统一分发 `[field]` / `[field, time]` / `[field, time, symbol]` 下标语法（SSOT）"""
    if isinstance(key, str):
        arr = get_array(key)
        if time_end is not None:
            arr = arr[:time_end]
        return _readonly_array_view(arr) if (readonly and time_end is not None) else arr
    if isinstance(key, tuple) and 1 <= len(key) <= 3:
        arr = get_array(key[0])
        if time_end is not None:
            arr = arr[:time_end]
        if len(key) == 1:
            return _readonly_array_view(arr) if (readonly and time_end is not None) else arr
        if len(key) == 2:
            return _index_array(
                arr,
                symbol_to_idx,
                n_symbols,
                owner,
                time_key=key[1],
                has_time=True,
                readonly=readonly,
            )
        return _index_array(
            arr,
            symbol_to_idx,
            n_symbols,
            owner,
            time_key=key[1],
            sym_key=key[2],
            has_time=True,
            has_sym=True,
            readonly=readonly,
        )
    raise KeyError(error_msg)


@njit(nogil=True, cache=True)
def _derive_factors_from_pre_close_2d(
    close: np.ndarray,
    ffill_close: np.ndarray,
    pre_close: np.ndarray,
) -> np.ndarray:
    """基于交易所盘前公布的 pre_close 与前有效收盘 ffill_close[t-1] 正向累乘推导后复权因子矩阵 (T, N)"""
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


def _resolve_limit_pct(
    panel: Any,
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
        raise ValueError(f"limit_pct 数组维度必须为 1D (N,) 或 2D (T, N)，实际为 {arr.ndim}D")

    if np.any(np.isnan(arr)) or np.any(arr <= 0.0):
        raise ValueError("limit_pct 数组中所有元素必须为正数或 +inf（禁止 NaN 与 <= 0）。")
    return arr


def infer_limit_masks(
    panel: Any,
    *,
    limit_pct: Union[float, np.ndarray, Callable[[str], float]] = 0.098,
) -> Tuple[np.ndarray, np.ndarray]:
    """基于一字板形态推导非对称涨跌停可交易掩码 (can_buy, can_sell)"""
    resolved = _resolve_limit_pct(panel, limit_pct)

    can_buy = panel.can_buy.copy()
    can_sell = panel.can_sell.copy()
    if panel.n_steps < 2:
        return can_buy, can_sell

    ffill_adj_close = _ffill_positive_2d(panel.adj_close)
    prev_close = ffill_adj_close[:-1]
    curr_close = panel.adj_close[1:]
    valid_prev = (
        np.isfinite(prev_close)
        & (prev_close > 0.0)
        & np.isfinite(curr_close)
        & (curr_close > 0.0)
    )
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


def matrix_dict_to_frame(
    dates: np.ndarray,
    symbols: Sequence[str],
    matrices: Mapping[str, np.ndarray],
    *,
    drop_nan: bool = True,
    drop_zero: bool = False,
    float_dtype: Literal["float32", "float64"] = "float64",
    tz: str = "UTC",
) -> pl.DataFrame:
    """将对齐于 `(dates, symbols)` 的一个或多个 `(T, N)` 矩阵转为 Polars 标准长表"""
    if float_dtype not in ("float32", "float64"):
        raise ValueError(f"float_dtype 必须为 'float32' 或 'float64'，实际为 {float_dtype!r}。")
    if not matrices:
        raise ValueError("matrices 字典不能为空。")
    dates_arr = np.asarray(dates)
    if dates_arr.ndim != 1:
        raise ValueError(f"dates 必须为 1D 数组，实际维度为 {dates_arr.ndim}D。")
    n_steps = int(dates_arr.size)
    n_symbols = len(symbols)
    expected_shape = (n_steps, n_symbols)
    validated: Dict[str, np.ndarray] = {}
    for col_name, mat in matrices.items():
        arr = np.asarray(mat)
        if arr.ndim != 2 or arr.shape != expected_shape:
            raise ValueError(
                f"矩阵 '{col_name}' 形状 {arr.shape} 与坐标轴 (len(dates)={n_steps}, len(symbols)={n_symbols}) 不一致。"
            )
        if not is_real_numeric_or_bool(arr.dtype):
            raise TypeError(f"矩阵 '{col_name}' 必须为实数数值或布尔类型，实际 dtype={arr.dtype}。")
        validated[col_name] = arr

    target_f_np = np.float32 if float_dtype == "float32" else np.float64

    def _empty_frame() -> pl.DataFrame:
        schema: Dict[str, Any] = {
            "timestamp": pl.Int64,
            "datetime": pl.String,
            "symbol": pl.String,
        }
        for col_name, arr in validated.items():
            if arr.dtype == np.bool_:
                schema[col_name] = pl.Boolean
            elif np.issubdtype(arr.dtype, np.integer):
                schema[col_name] = pl.Int64
            else:
                schema[col_name] = pl.Float32 if float_dtype == "float32" else pl.Float64
        return pl.DataFrame(schema=schema)

    if n_steps == 0 or n_symbols == 0:
        return _empty_frame()

    keep = np.zeros((n_steps, n_symbols), dtype=np.bool_)
    if not drop_nan and not drop_zero:
        keep[:, :] = True
    else:
        for arr in validated.values():
            valid = np.ones((n_steps, n_symbols), dtype=np.bool_)
            if drop_nan and np.issubdtype(arr.dtype, np.floating):
                valid &= np.isfinite(arr)
            if drop_zero:
                valid &= arr if arr.dtype == np.bool_ else (arr != 0)
            keep |= valid

    t_idx, s_idx = np.nonzero(keep)
    if t_idx.size == 0:
        return _empty_frame()

    dt_per_step = ts_array_to_iso_series(dates_arr, tz=tz).to_numpy()
    sym_arr = np.asarray(symbols, dtype=object)
    cols: Dict[str, Any] = {
        "timestamp": dates_arr[t_idx],
        "datetime": dt_per_step[t_idx],
        "symbol": sym_arr[s_idx].tolist(),
    }
    for col_name, arr in validated.items():
        vals = arr[t_idx, s_idx]
        if np.issubdtype(arr.dtype, np.floating):
            vals = vals.astype(target_f_np, copy=False)
        elif np.issubdtype(arr.dtype, np.integer):
            vals = vals.astype(np.int64, copy=False)
        cols[col_name] = vals
    return pl.DataFrame(cols)


def _align_asof(
    source_values: np.ndarray,
    source_dates: np.ndarray,
    target_dates: np.ndarray,
    *,
    offset: Union[int, float, timedelta, str] = 0,
    fill_value: float = float("nan"),
    _warn_negative: bool = True,
) -> np.ndarray:
    """
    跨表/跨市场/混频防未来 asof backward 纯数组对齐原语（仅限内部调用）。

    入库时间戳本身已代表真实可用时刻时无需传 `offset`（默认 0）。
    仅当参考源入库时间需偏置时传入 `offset`：
    `'+3h'` / `'3h'` 表示延后 3 小时才可见，`'-1m'` 表示提前 1 分钟可见（支持 `ms/s/m/h/d`、`timedelta`、毫秒整数）。

    严格满足因果门控 `shift(source_dates, offset) <= target_dates`。
    """
    tgt_dates_raw = np.asarray(target_dates)
    if tgt_dates_raw.ndim != 1 or tgt_dates_raw.size == 0:
        raise ValueError(f"target_dates 必须为非空 1D 时间戳数组，实际形状: {tgt_dates_raw.shape}")
    if not np.issubdtype(tgt_dates_raw.dtype, np.integer):
        raise TypeError(f"target_dates 必须为整型数组，实际 dtype={tgt_dates_raw.dtype}")

    src_dates_raw = np.asarray(source_dates)
    if src_dates_raw.ndim != 1 or src_dates_raw.size == 0:
        raise ValueError(f"source_dates 必须为非空 1D 时间戳数组，实际形状: {src_dates_raw.shape}")
    if not np.issubdtype(src_dates_raw.dtype, np.integer):
        raise TypeError(f"source_dates 必须为整型数组，实际 dtype={src_dates_raw.dtype}")

    raw_arr = np.asarray(source_values)
    if not is_real_numeric_or_bool(raw_arr.dtype):
        raise TypeError(
            f"source_values 必须为实数数值或布尔数组，实际 dtype={raw_arr.dtype}。"
        )
    if raw_arr.ndim not in (1, 2) or raw_arr.shape[0] != src_dates_raw.size:
        raise ValueError(
            f"source_values 第一维长度 ({raw_arr.shape[0] if raw_arr.ndim >= 1 else '0D'}) "
            f"必须与 source_dates 长度 ({src_dates_raw.size}) 一致，且仅支持 1D/2D。"
        )
    src_arr = np.asarray(raw_arr, dtype=np.float64)

    offset_ms = resolve_offset_ms(
        offset,
        warn_negative=_warn_negative,
        context="asof 对齐",
        stacklevel=3,
    )
    eff_src = shift_timestamps_ms(src_dates_raw, offset_ms)
    eff_tgt = np.ascontiguousarray(tgt_dates_raw, dtype=np.int64)

    if eff_src.size > 1 and not np.all(eff_src[1:] > eff_src[:-1]):
        raise ValueError("偏移后的 source_dates 必须严格升序且无重复时间戳。")

    pos = np.searchsorted(eff_src, eff_tgt, side="right") - 1
    valid = pos >= 0
    if src_arr.ndim == 1:
        out = np.full(eff_tgt.size, fill_value, dtype=np.float64)
        if np.any(valid):
            out[valid] = src_arr[pos[valid]]
        return out

    out = np.full((eff_tgt.size, src_arr.shape[1]), fill_value, dtype=np.float64)
    if np.any(valid):
        out[valid, :] = src_arr[pos[valid], :]
    return out
