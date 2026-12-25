"""
单元测试：时间工具模块 (test_time_utils.py)
"""

from datetime import datetime
import numpy as np
import polars as pl
import pytest

from cq.engine.time_utils import (
    parse_date_to_ms,
    ts_to_iso_str,
    ts_array_to_iso_series,
    extract_timestamps_series,
    resolve_annualization_factor,
)


def test_parse_date_to_ms_various_formats():
    """测试 parse_date_to_ms 对各种输入格式的解析与 Fail-Fast"""
    # 1. None 与空串严格抛错
    with pytest.raises(ValueError, match="None"):
        parse_date_to_ms(None)
    with pytest.raises(ValueError, match="不能为空"):
        parse_date_to_ms("")
    with pytest.raises(ValueError, match="不能为空"):
        parse_date_to_ms("   ")
    with pytest.raises(ValueError, match="有限数"):
        parse_date_to_ms(float("nan"))

    # 2. 整数 / 浮点数毫秒戳
    assert parse_date_to_ms(1704067200000) == 1704067200000
    assert parse_date_to_ms(1704067200000.0) == 1704067200000
    assert parse_date_to_ms("1704067200000") == 1704067200000

    # 3. YYYY-MM-DD
    ms_day = parse_date_to_ms("2024-01-01")
    assert ms_day == 1704067200000

    # 4. YYYY-MM-DD HH:MM:SS (UTC 0 精确毫秒断言)
    ms_dt = parse_date_to_ms("2024-01-01 15:00:00")
    assert ms_dt == 1704121200000

    # 5. ISO8601 带正/负时区与小写 z
    ms_iso_pos = parse_date_to_ms("2024-01-01T15:00:00.000+08:00")
    assert ms_iso_pos == 1704092400000
    ms_iso_neg = parse_date_to_ms("2024-01-01T15:00:00-05:00")
    assert ms_iso_neg == 1704139200000
    ms_iso_z = parse_date_to_ms("2024-01-01T00:00:00z")
    assert ms_iso_z == 1704067200000

    # 6. 布尔值与非法格式
    with pytest.raises(ValueError, match="布尔值"):
        parse_date_to_ms(True)
    with pytest.raises(ValueError, match="布尔值"):
        parse_date_to_ms(False)
    with pytest.raises(ValueError, match="不支持的日期格式"):
        parse_date_to_ms([12345])


def test_ts_to_iso_str():
    """测试 ts_to_iso_str 转换、负时间戳、时区与布尔拦截"""
    assert ts_to_iso_str(None) == ""
    assert ts_to_iso_str(0) == "1970-01-01 00:00:00"
    assert ts_to_iso_str(-86_400_000) == "1969-12-31 00:00:00"
    assert ts_to_iso_str("2024-01-01") == "2024-01-01"
    # 极端溢出毫秒时间戳触发 OSError/OverflowError 显式抛错，禁止静默返回裸整数串
    huge_ts = 10**18
    with pytest.raises(ValueError, match="格式化"):
        ts_to_iso_str(huge_ts)
    # 非数字非字符串对象
    assert ts_to_iso_str([1, 2]) == "[1, 2]"
    # 拒绝布尔值
    with pytest.raises(TypeError, match="布尔值"):
        ts_to_iso_str(True)

    # 1704067200000 -> 2024-01-01 00:00:00 UTC / 2024-01-01 08:00:00 Asia/Shanghai
    assert ts_to_iso_str(1704067200000) == "2024-01-01 00:00:00"
    assert ts_to_iso_str(1704067200000, tz="Asia/Shanghai") == "2024-01-01 08:00:00"
    with pytest.raises(ValueError, match="时区"):
        ts_to_iso_str(1704067200000, tz="Invalid/Zone")


def test_extract_timestamps_precision_and_resolve_freq():
    """测试 timestamp 列非 ms Datetime 精度保护与显式 freq 年化解析"""
    # P0-2: Python datetime 默认构造 pl.Datetime("us")，严禁直转 Int64 放大 1000x
    df_us = pl.DataFrame({"timestamp": [datetime(2024, 1, 1), datetime(2024, 1, 2)]})
    assert df_us["timestamp"].dtype == pl.Datetime("us")
    s_us = extract_timestamps_series(df_us)
    assert s_us.to_list() == [1704067200000, 1704153600000]

    df_ns = df_us.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    assert extract_timestamps_series(df_ns).to_list() == [1704067200000, 1704153600000]

    df_date = pl.DataFrame({"timestamp": ["2024-01-01"]}).with_columns(
        pl.col("timestamp").str.to_date()
    )
    assert extract_timestamps_series(df_date).to_list() == [1704067200000]

    with pytest.raises(TypeError, match="timestamp"):
        extract_timestamps_series(pl.DataFrame({"timestamp": ["2024-01-01"]}))

    # 显式 freq 年化映射（零猜测）
    assert resolve_annualization_factor("1d") == 252.0
    assert resolve_annualization_factor("1w") == 52.0
    assert resolve_annualization_factor("1M") == 12.0
    assert resolve_annualization_factor("1m") == 252.0 * 240.0
    assert resolve_annualization_factor("5m") == 252.0 * 48.0
    assert resolve_annualization_factor("15m") == 252.0 * 16.0
    assert resolve_annualization_factor("30m") == 252.0 * 8.0
    assert resolve_annualization_factor("60m") == 252.0 * 4.0
    assert resolve_annualization_factor("1d", annualization_factor=365.0) == 365.0
    with pytest.raises(ValueError, match="freq"):
        resolve_annualization_factor("2h")
    with pytest.raises(ValueError, match="annualization_factor"):
        resolve_annualization_factor("1d", annualization_factor=0.0)


def test_extract_timestamps_series():
    """测试 extract_timestamps_series 对 timestamp / datetime / Date 等列的处理"""
    # 1. 含有 timestamp (Int64)
    df_ts = pl.DataFrame({"timestamp": [1704067200000, 1704153600000]})
    s1 = extract_timestamps_series(df_ts)
    assert s1.dtype == pl.Int64
    assert s1.to_list() == [1704067200000, 1704153600000]

    # 2. 含有 datetime (String YYYY-MM-DD 与 ISO 完整格式)
    df_str = pl.DataFrame({"datetime": ["2024-01-01", "2024-01-02"]})
    s2 = extract_timestamps_series(df_str)
    assert s2.dtype == pl.Int64
    assert s2.to_list() == [1704067200000, 1704153600000]

    # 3. 含有 datetime (Datetime)
    df_dt = pl.DataFrame({"datetime": ["2024-01-01 00:00:00", "2024-01-02 00:00:00"]}).with_columns(
        pl.col("datetime").str.to_datetime(time_unit="ms")
    )
    s3 = extract_timestamps_series(df_dt)
    assert s3.dtype == pl.Int64
    assert s3.to_list() == [1704067200000, 1704153600000]

    # 4. 含有 datetime (Int64 数值列经 cast 转换)
    df_num = pl.DataFrame({"datetime": [1704067200000, 1704153600000]})
    s4 = extract_timestamps_series(df_num)
    assert s4.dtype == pl.Int64
    assert s4.to_list() == [1704067200000, 1704153600000]

    # 4b. 含有 pl.Date 与 tz-aware pl.Datetime
    df_date = pl.DataFrame({"datetime": ["2024-01-01", "2024-01-02"]}).with_columns(
        pl.col("datetime").str.to_date()
    )
    assert extract_timestamps_series(df_date).to_list() == [1704067200000, 1704153600000]

    df_tz = pl.DataFrame({"datetime": ["2024-01-01T08:00:00+08:00"]}).with_columns(
        pl.col("datetime").str.to_datetime(time_unit="ms", time_zone="Asia/Shanghai")
    )
    assert extract_timestamps_series(df_tz).to_list() == [1704067200000]

    # 5. 非法日期字符串抛出异常（杜绝静默 null）
    df_bad_str = pl.DataFrame({"datetime": ["2024-01-01", "not-a-date"]})
    with pytest.raises(ValueError, match="无法解析的非法日期字符串"):
        extract_timestamps_series(df_bad_str)

    # 6. 缺失时间列抛出异常
    df_invalid = pl.DataFrame({"value": [1.0, 2.0]})
    with pytest.raises(ValueError, match="数据源缺失必需的时间列"):
        extract_timestamps_series(df_invalid)


def test_ts_array_to_iso_series():
    """测试 ts_array_to_iso_series 向量化格式化（空数组、负时间戳、多时区、非法时区）"""
    empty_s = ts_array_to_iso_series(np.empty(0, dtype=np.int64))
    assert empty_s.dtype == pl.String and empty_s.len() == 0

    arr = np.array([-86_400_000, 0, 1_704_067_200_000], dtype=np.int64)
    s_utc = ts_array_to_iso_series(arr, tz="UTC")
    assert s_utc.to_list() == [
        "1969-12-31 00:00:00",
        "1970-01-01 00:00:00",
        "2024-01-01 00:00:00",
    ]
    s_sh = ts_array_to_iso_series(arr, tz="Asia/Shanghai", fmt="%Y-%m-%d %H:%M")
    assert s_sh.to_list() == [
        "1969-12-31 08:00",
        "1970-01-01 08:00",
        "2024-01-01 08:00",
    ]
    with pytest.raises(ValueError, match="时区"):
        ts_array_to_iso_series(arr, tz="Bad/Timezone")


def test_parse_offset_ms_and_shift_timestamps_ms():
    """测试 parse_offset_ms 解析与 shift_timestamps_ms 固定毫秒平移"""
    from datetime import timedelta
    from cq.engine.time_utils import parse_offset_ms, shift_timestamps_ms

    assert parse_offset_ms(None) == 0
    assert parse_offset_ms(0) == 0
    assert parse_offset_ms(1500) == 1500
    assert parse_offset_ms("500ms") == 500
    assert parse_offset_ms("30s") == 30_000
    assert parse_offset_ms("-5m") == -300_000
    assert parse_offset_ms("16h") == 57_600_000
    assert parse_offset_ms(" 16h ") == 57_600_000
    assert parse_offset_ms("-1.5h") == -5_400_000
    assert parse_offset_ms("1d") == 86_400_000
    assert parse_offset_ms(np.int64(250)) == 250
    assert parse_offset_ms(timedelta(hours=3, minutes=30)) == 12_600_000

    with pytest.raises(TypeError, match="布尔"):
        parse_offset_ms(True)
    with pytest.raises(TypeError, match="offset"):
        parse_offset_ms(np.bool_(True))
    with pytest.raises(ValueError, match="有限"):
        parse_offset_ms(float("nan"))
    with pytest.raises(ValueError, match="有限"):
        parse_offset_ms(float("inf"))
    with pytest.raises(ValueError, match="无法解析"):
        parse_offset_ms("16w")
    with pytest.raises(TypeError, match="offset"):
        parse_offset_ms([1])

    arr = np.array([1_704_067_200_000, 1_704_153_600_000], dtype=np.int64)
    assert np.array_equal(shift_timestamps_ms(arr, 0), arr)
    assert np.array_equal(shift_timestamps_ms(arr, "16h"), arr + 16 * 3_600_000)
    assert np.array_equal(shift_timestamps_ms(arr, "-1m"), arr - 60_000)
    assert np.array_equal(shift_timestamps_ms(np.empty(0, dtype=np.int64), "1h"), np.empty(0, dtype=np.int64))
    with pytest.raises(TypeError, match="整型时间戳数组"):
        shift_timestamps_ms(np.array([1.5, 2.5]), "1h")
