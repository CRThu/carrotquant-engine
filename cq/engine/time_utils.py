"""
时间戳与时区转换工具模块 (cq.engine.time_utils)

提供 UTC 毫秒级时间戳 (Int64) 与日期字符串、ISO 格式以及 Polars Series 之间的单点权威转换。
严格基于标准库 datetime 与 timezone.utc，保持零重量级第三方依赖。
"""

from datetime import datetime, timedelta, timezone
import re
from typing import Any
import warnings
import numpy as np
import polars as pl

MS_PER_DAY: int = 86_400_000

# 显式周期 -> 年化因子映射表（SSOT，零时间戳步长猜测；分钟线按 A 股 4 小时/日折算，非 A 股显式传 annualization_factor）
FREQ_ANNUALIZATION_MAP: dict[str, float] = {
    "1d": 252.0,
    "1w": 52.0,
    "1M": 12.0,
    "1mo": 12.0,
    "1q": 4.0,
    "1y": 1.0,
    "1m": 252.0 * 240.0,
    "5m": 252.0 * 48.0,
    "15m": 252.0 * 16.0,
    "30m": 252.0 * 8.0,
    "60m": 252.0 * 4.0,
    "1h": 252.0 * 4.0,
}


def parse_date_to_ms(date_val: Any) -> int:
    """
    将输入日期 (yyyy-mm-dd 字符串、ISO 字符串或毫秒级整数) 解析为 UTC 0 毫秒级 Int64 时间戳。
    对 None、空串、布尔值与非法数值显式 Fail-Fast 抛错。
    """
    if date_val is None:
        raise ValueError("日期值不能为 None。")
    if isinstance(date_val, bool):
        raise ValueError(f"无法解析布尔值为时间戳: {date_val!r}")
    if isinstance(date_val, (int, float, np.integer, np.floating)):
        if not np.isfinite(float(date_val)):
            raise ValueError(f"时间戳数值必须为有限数，实际为: {date_val!r}")
        return int(date_val)
    if isinstance(date_val, str):
        clean_str = date_val.strip()
        if not clean_str:
            raise ValueError("日期字符串不能为空。")
        try:
            return int(clean_str)
        except ValueError:
            pass

        clean_iso = clean_str.replace(" ", "T")
        if len(clean_iso) == 10:  # YYYY-MM-DD
            dt = datetime.strptime(clean_iso, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        else:
            if clean_iso.endswith("z"):
                clean_iso = clean_iso[:-1] + "Z"
            dt = datetime.fromisoformat(clean_iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)

    raise ValueError(f"不支持的日期格式：{date_val} (类型: {type(date_val)})")


def ts_to_iso_str(
    ts_ms: Any,
    fmt: str = "%Y-%m-%d %H:%M:%S",
    *,
    tz: str = "UTC",
) -> str:
    """
    将 UTC 毫秒时间戳按指定 IANA 时区格式化为可读字符串（支持 1970 年前负时间戳）。
    若已是字符串则直接返回；None 返回空串。
    """
    if ts_ms is None:
        return ""
    if isinstance(ts_ms, bool):
        raise TypeError(f"ts_to_iso_str 不支持布尔值: {ts_ms!r}")
    if isinstance(ts_ms, (str, np.str_)):
        return str(ts_ms)
    if isinstance(ts_ms, (int, float, np.integer, np.floating)):
        fval = float(ts_ms)
        if not np.isfinite(fval):
            return ""
        ms_int = int(fval)
        if tz.upper() == "UTC":
            try:
                # 使用 timedelta 避开 Windows CRT 对 1970 年前负时间戳抛出 OSError 的缺陷
                dt = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=ms_int)
                return dt.strftime(fmt)
            except (ValueError, OSError, OverflowError) as exc:
                raise ValueError(f"无法将时间戳 {ts_ms!r} 格式化为 UTC 字符串: {exc}") from exc
        try:
            s = pl.Series([ms_int], dtype=pl.Int64)
            return str(
                s.cast(pl.Datetime("ms", time_zone="UTC"))
                .dt.convert_time_zone(tz)
                .dt.strftime(fmt)
                .item()
            )
        except Exception as exc:
            raise ValueError(f"无效的 IANA 时区名称 '{tz}': {exc}") from exc
    return str(ts_ms)


def validate_tz(tz: str) -> None:
    """强校验 IANA 时区名称合法性（UTC 走零开销快路径，非法时区立即 Fail-Fast 抛 ValueError）。"""
    if not isinstance(tz, str) or not tz.strip():
        raise ValueError(f"tz 必须为非空 IANA 时区字符串，实际为 {tz!r}。")
    if tz.upper() == "UTC":
        return
    try:
        pl.Series([0], dtype=pl.Int64).cast(pl.Datetime("ms", time_zone="UTC")).dt.convert_time_zone(tz)
    except Exception as exc:
        raise ValueError(f"无效的 IANA 时区名称 '{tz}': {exc}") from exc


_OFFSET_PATTERN = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(ms|s|m|h|d)\s*$")
_OFFSET_UNIT_MS: dict[str, int] = {
    "ms": 1,
    "s": 1_000,
    "m": 60_000,
    "h": 3_600_000,
    "d": MS_PER_DAY,
}


def parse_offset_ms(offset: Any) -> int:
    """
    将时间偏移量（int/float 毫秒、timedelta 或 '16h'/'1m'/'-30m'/'1d' 等字符串）解析为整毫秒。
    拒绝布尔值、非有限数及未知单位（Fail-Fast）。
    """
    if offset is None:
        return 0
    if isinstance(offset, bool):
        raise TypeError(f"offset 不支持布尔值: {offset!r}")
    if isinstance(offset, (int, np.integer)):
        return int(offset)
    if isinstance(offset, (float, np.floating)):
        fval = float(offset)
        if not np.isfinite(fval):
            raise ValueError(f"offset 必须为有限数，实际为: {offset!r}")
        return int(round(fval))
    if isinstance(offset, timedelta):
        return int(round(offset.total_seconds() * 1000.0))
    if isinstance(offset, str):
        m = _OFFSET_PATTERN.match(offset)
        if m is None:
            raise ValueError(
                f"无法解析时间偏移 '{offset}'，支持格式如 '16h'、'1m'、'-30m'、'500ms'、'1d'。"
            )
        val = float(m.group(1))
        unit = m.group(2)
        return int(round(val * _OFFSET_UNIT_MS[unit]))
    raise TypeError(
        f"offset 必须为 int/float/timedelta/str/None，实际为: {type(offset).__name__}"
    )


def resolve_offset_ms(
    offset: Any,
    *,
    warn_negative: bool = False,
    context: str = "",
    stacklevel: int = 2,
) -> int:
    """
    解析时间偏移量（整毫秒）；当 warn_negative=True 且偏移为负时发出单次防未来盲区提醒。
    """
    offset_ms = parse_offset_ms(offset)
    if warn_negative and offset_ms < 0:
        prefix = f"{context} " if context else ""
        warnings.warn(
            f"{prefix}使用了负 offset ({offset!r})：对齐结果在传入 check_lookahead 前已固化，"
            "前缀截断自检无法捕获由此引入的前视泄漏，请确认物理可用时刻不晚于目标 Bar。",
            UserWarning,
            stacklevel=stacklevel,
        )
    return offset_ms


def shift_timestamps_ms(ts_ms: np.ndarray, offset: Any = 0) -> np.ndarray:
    """
    按指定偏移量平移 UTC 0 毫秒时间戳数组。
    `offset` 支持 `int/float` 毫秒、`timedelta` 或 `'3h'`/`'+3h'`/`'-1m'` 字符串。
    """
    raw = np.asarray(ts_ms)
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"ts_ms 必须为整型时间戳数组，实际 dtype={raw.dtype}")
    arr = np.ascontiguousarray(raw, dtype=np.int64)
    offset_ms = parse_offset_ms(offset)
    if offset_ms == 0 or arr.size == 0:
        return arr
    return np.ascontiguousarray(arr + offset_ms, dtype=np.int64)


def ts_array_to_iso_series(
    ts_arr: np.ndarray,
    *,
    tz: str = "UTC",
    fmt: str = "%Y-%m-%d %H:%M:%S",
    name: str = "datetime",
) -> pl.Series:
    """
    将 UTC 0 毫秒时间戳数组单趟向量化格式化为指定 IANA 时区的可读字符串 Series。
    空数组返回空 pl.String Series；非法时区立即 Fail-Fast 抛 ValueError。
    """
    validate_tz(tz)
    arr = np.asarray(ts_arr, dtype=np.int64)
    if arr.size == 0:
        return pl.Series(name, [], dtype=pl.String)
    s = pl.Series(name, arr, dtype=pl.Int64).cast(pl.Datetime("ms", time_zone="UTC"))
    if tz.upper() != "UTC":
        s = s.dt.convert_time_zone(tz)
    return s.dt.strftime(fmt)


def timestamps_to_day_keys(ts_ms: np.ndarray, tz: str = "UTC") -> np.ndarray:
    """
    将 UTC 0 毫秒时间戳数组转为指定 IANA 时区下的自然日整数键（序数天）。
    tz == 'UTC' 走整数除法快路径；非 UTC 使用 Polars 内置 IANA 时区库向量化转换。
    """
    arr = np.asarray(ts_ms, dtype=np.int64)
    if tz.upper() == "UTC":
        return arr // MS_PER_DAY
    s = pl.Series("_ts", arr, dtype=pl.Int64)
    try:
        local_days = (
            s.cast(pl.Datetime("ms", time_zone="UTC"))
            .dt.convert_time_zone(tz)
            .dt.date()
            .cast(pl.Int32)
            .to_numpy()
            .astype(np.int64)
        )
    except Exception as exc:
        raise ValueError(f"无效的 IANA 时区名称 '{tz}': {exc}") from exc
    return local_days


def resolve_annualization_factor(
    freq: str = "1d",
    annualization_factor: Any = None,
) -> float:
    """
    依据显式周期标识 `freq`（默认 '1d'）或显式 `annualization_factor` 解析年化因子（SSOT）。
    不进行任何时间戳步长猜测；未知周期或非法数值立即 Fail-Fast 抛错。
    """
    if annualization_factor is not None:
        if isinstance(annualization_factor, bool) or not isinstance(
            annualization_factor, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"annualization_factor 必须为有限正数，实际为: {annualization_factor!r}"
            )
        fval = float(annualization_factor)
        if not np.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"annualization_factor 必须为有限正数，实际为: {annualization_factor}")
        return fval

    if not isinstance(freq, str) or freq not in FREQ_ANNUALIZATION_MAP:
        raise ValueError(
            f"不支持的周期标识 freq={freq!r}，可选: {sorted(FREQ_ANNUALIZATION_MAP.keys())}；"
            "自定义市场交易时长请显式传入 annualization_factor。"
        )
    return FREQ_ANNUALIZATION_MAP[freq]


def extract_timestamps_series(df: pl.DataFrame) -> pl.Series:
    """
    从 Polars DataFrame 中提取并标准化为 UTC 毫秒级 Int64 时间戳 Series。
    优先以 'timestamp' 为权威主键；严格按 dtype 分流，严禁对非 ms Datetime 静默错误强转。
    """
    if "timestamp" in df.columns:
        ts_col = df["timestamp"]
        if isinstance(ts_col.dtype, pl.Datetime) or ts_col.dtype == pl.Date:
            return ts_col.cast(pl.Datetime("ms")).cast(pl.Int64)
        if ts_col.dtype.is_integer() or ts_col.dtype == pl.Null:
            return ts_col.cast(pl.Int64)
        raise TypeError(
            f"'timestamp' 列必须为整型毫秒时间戳或 Date/Datetime 类型，实际 dtype={ts_col.dtype}"
        )
    if "datetime" in df.columns:
        dt_col = df["datetime"]
        if isinstance(dt_col.dtype, pl.Datetime) or dt_col.dtype == pl.Date:
            return dt_col.cast(pl.Datetime("ms")).cast(pl.Int64)
        if dt_col.dtype.is_integer() or dt_col.dtype == pl.Null:
            return dt_col.cast(pl.Int64)
        if dt_col.dtype == pl.String:
            orig_nulls = dt_col.null_count()
            parsed = dt_col.str.to_datetime(time_unit="ms", strict=False)
            if parsed.null_count() > orig_nulls:
                parsed = dt_col.str.to_datetime(format="%Y-%m-%d", time_unit="ms", strict=False)
            if parsed.null_count() > orig_nulls:
                raise ValueError("datetime 列包含无法解析的非法日期字符串。")
            return parsed.cast(pl.Int64)
        raise TypeError(
            f"'datetime' 列必须为 Date/Datetime、String 或整型毫秒时间戳，实际 dtype={dt_col.dtype}"
        )
    raise ValueError("数据源缺失必需的时间列：'timestamp' 或 'datetime'")
