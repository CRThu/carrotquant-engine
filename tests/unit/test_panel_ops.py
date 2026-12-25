"""
Panel 纯数组原语单元测试：infer_limit_masks / matrix_dict_to_frame / _align_asof (tests/unit/test_panel_ops.py)
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import polars as pl
import pytest

import cq.engine as ce
from cq.engine.panel import Panel
from cq.engine.panel_ops import infer_limit_masks
from cq.engine.tables import EventTable, FieldTable


@dataclass
class MockMatrixData:
    """模拟 cq.data.MatrixData 鸭子类型"""
    dates: np.ndarray
    symbols: List[str]
    arrays: Dict[str, np.ndarray]


def _make_basic_arrays(t: int = 5, n: int = 2):
    dates = np.array([1704067200000 + i * 86_400_000 for i in range(t)], dtype=np.int64)
    symbols = [f"sh.60000{i}" for i in range(n)]
    base = np.arange(1, t * n + 1, dtype=np.float64).reshape(t, n) + 10.0
    o = np.ascontiguousarray(base)
    h = np.ascontiguousarray(base + 1.0)
    l = np.ascontiguousarray(base - 1.0)
    c = np.ascontiguousarray(base + 0.5)
    v = np.ascontiguousarray(np.full((t, n), 1000.0, dtype=np.float64))
    return dates, symbols, o, h, l, c, v


class TestInferLimitMasks:
    def test_one_tick_limit_up_down_and_ex_dividend_protection(self):
        dates = np.array([1704067200000 + i * 86_400_000 for i in range(5)], dtype=np.int64)
        symbols = ["limit_up_down", "ex_dividend", "resume_limit"]

        # 3 只测试标的：
        # 0: t=1 一字涨停(+10%), t=2 正常涨停(非一字板), t=3 一字跌停(-10%), t=4 正常交易
        # 1: t=1 10送10除权（原始价腰斩且一字形态，但复权价持平 -> 绝不能误判跌停！）
        # 2: t=1 停牌, t=2 复牌一字涨停(+10%)
        o = np.array([
            [10.0, 20.0, 10.0],
            [11.0, 10.0, np.nan],
            [12.0, 10.0, 11.0],
            [10.89, 10.0, 11.0],
            [10.5, 10.0, 11.0],
        ])
        h = np.array([
            [10.2, 20.5, 10.2],
            [11.0, 10.0, np.nan],   # sym0 一字涨停, sym1 除权一字
            [12.1, 10.5, 11.0],     # sym0 非一字涨停, sym2 复牌一字涨停
            [10.89, 10.2, 11.5],    # sym0 一字跌停
            [11.0, 10.2, 11.5],
        ])
        l = np.array([
            [9.8, 19.5, 9.8],
            [11.0, 10.0, np.nan],
            [11.8, 9.9, 11.0],
            [10.89, 9.8, 10.8],
            [10.2, 9.8, 10.8],
        ])
        c = np.array([
            [10.0, 20.0, 10.0],
            [11.0, 10.0, np.nan],
            [12.1, 10.0, 11.0],
            [10.89, 10.0, 11.0],
            [10.8, 10.0, 11.0],
        ])
        adj_factor = np.array([
            [1.0, 1.0, 1.0],
            [1.0, 2.0, 1.0],
            [1.0, 2.0, 1.0],
            [1.0, 2.0, 1.0],
            [1.0, 2.0, 1.0],
        ])

        panel = Panel(
            dates, symbols, o, h, l, c,
            adj_factors=adj_factor,
        )
        can_buy, can_sell = infer_limit_masks(panel, limit_pct=0.098)

        # sym0 t=1 一字涨停：不可买、可卖
        assert not can_buy[1, 0] and can_sell[1, 0]
        # sym0 t=2 非一字涨停：买卖均可
        assert can_buy[2, 0] and can_sell[2, 0]
        # sym0 t=3 一字跌停：可买、不可卖
        assert can_buy[3, 0] and not can_sell[3, 0]

        # sym1 t=1 除权日：复权价未跌，不可误判跌停
        assert can_buy[1, 1] and can_sell[1, 1]

        # sym2 t=1 停牌：买卖均不可；t=2 复牌一字涨停：不可买、可卖
        assert not can_buy[1, 2] and not can_sell[1, 2]
        assert not can_buy[2, 2] and can_sell[2, 2]

    def test_edge_cases(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays(t=1, n=2)
        panel_1 = Panel(dates, symbols, o, h, l, c)
        cb, cs = infer_limit_masks(panel_1)
        assert np.all(cb) and np.all(cs)

        with pytest.raises(ValueError, match="必须为正数或 \\+inf"):
            infer_limit_masks(panel_1, limit_pct=0.0)
        with pytest.raises(ValueError, match="必须为正数或 \\+inf"):
            infer_limit_masks(panel_1, limit_pct=np.nan)
        with pytest.raises(ValueError, match="必须为正数或 \\+inf"):
            infer_limit_masks(panel_1, limit_pct=-np.inf)
        with pytest.raises(TypeError, match="bool"):
            infer_limit_masks(panel_1, limit_pct=True)  # type: ignore[arg-type]

        # +inf 标量表示全市场无涨跌停限制
        cb_inf, cs_inf = infer_limit_masks(panel_1, limit_pct=np.inf)
        assert np.all(cb_inf) and np.all(cs_inf)

    def test_limit_pct_callable_1d_2d_and_inf_unlimited(self):
        """验证 infer_limit_masks 支持按代码回调、1D (N,)、2D (T, N) 及 +inf 无限制"""
        dates = np.array([1704067200000 + i * 86_400_000 for i in range(3)], dtype=np.int64)
        symbols = ["sh.600000", "sz.300001", "bj.830001"]
        # t=1 三只股均一字 +10%；t=2 三只股均一字 -10%
        px = np.array([
            [10.0, 10.0, 10.0],
            [11.0, 11.0, 11.0],
            [9.9, 9.9, 9.9],
        ], dtype=np.float64)
        panel = Panel(dates, symbols, px, px, px, px)

        # 1. Callable[[str], float]：仅主板(0.098)被一字涨跌停拦截，创业板(0.198)与北交所(0.298)放行
        cb_fn, cs_fn = infer_limit_masks(
            panel,
            limit_pct=lambda s: 0.298 if s.startswith("bj.") else (0.198 if s.startswith("sz.300") else 0.098),
        )
        assert not cb_fn[1, 0] and cb_fn[1, 1] and cb_fn[1, 2]
        assert not cs_fn[2, 0] and cs_fn[2, 1] and cs_fn[2, 2]

        # 2. 1D (N,) 数组与 +inf（无限制）
        cb_1d, cs_1d = infer_limit_masks(panel, limit_pct=np.array([0.098, np.inf, 0.298]))
        assert not cb_1d[1, 0] and cb_1d[1, 1] and cb_1d[1, 2]
        assert not cs_1d[2, 0] and cs_1d[2, 1] and cs_1d[2, 2]

        # 3. 2D (T, N) 动态幅度表：模拟 t=1 新股无限制 (+inf)、t=2 主板恢复 10% 与 ST 5%
        lim_2d = np.array([
            [np.inf, 0.198, 0.298],
            [np.inf, 0.198, 0.298],
            [0.098, 0.048, 0.298],
        ], dtype=np.float64)
        cb_2d, cs_2d = infer_limit_masks(panel, limit_pct=lim_2d)
        assert cb_2d[1, 0]  # t=1 为 +inf，放行
        assert not cs_2d[2, 0] and not cs_2d[2, 1] and cs_2d[2, 2]

        # 错误形状与非法值校验
        with pytest.raises(ValueError, match="1D limit_pct 长度"):
            infer_limit_masks(panel, limit_pct=np.array([0.098, 0.198]))
        with pytest.raises(ValueError, match="2D limit_pct 形状"):
            infer_limit_masks(panel, limit_pct=np.full((2, 3), 0.098))
        with pytest.raises(ValueError, match="维度必须为 1D"):
            infer_limit_masks(panel, limit_pct=np.full((1, 1, 3), 0.098))
        with pytest.raises(ValueError, match="必须为正数或 \\+inf"):
            infer_limit_masks(panel, limit_pct=np.array([0.098, -0.1, 0.298]))
        with pytest.raises(ValueError, match="必须为正数或 \\+inf"):
            infer_limit_masks(panel, limit_pct=np.array([0.098, np.nan, 0.298]))

    def test_top_level_exports(self):
        assert ce.Panel is Panel
        assert ce.EventTable is EventTable
        assert ce.FieldTable is FieldTable
        assert ce.infer_limit_masks is infer_limit_masks

    def test_ffill_empty_matrix_guard(self):
        from cq.engine.panel_ops import _ffill_positive_2d

        empty = np.empty((0, 2), dtype=np.float64)
        out = _ffill_positive_2d(empty)
        assert out.shape == (0, 2)


class TestPanelOps:
    """matrix_dict_to_frame / sanitize_json_value / 内部 _align_asof 边界测试"""

    def test_panel_ops_matrix_dict_to_frame_and_sanitize_edge_cases(self):
        from cq.engine.panel_ops import matrix_dict_to_frame, nan_safe_float, sanitize_json_value

        dates = np.arange(2, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        syms = ["A", "B"]

        # nan_safe_float & sanitize_json_value 全类型分支
        assert nan_safe_float(None) is None
        sentinel = object()
        sanitized = sanitize_json_value(
            {
                1: np.bool_(True),
                2: np.array([1.0, np.nan, np.inf]),
                3: (np.int64(7), sentinel),
            }
        )
        assert sanitized["1"] is True
        assert sanitized["2"] == [1.0, None, None]
        assert sanitized["3"] == [7, sentinel]

        # drop_zero=True + bool/int/float32 混合导出
        df = matrix_dict_to_frame(
            dates,
            syms,
            {
                "flag": np.array([[True, False], [False, False]], dtype=np.bool_),
                "cnt": np.array([[0, 2], [0, 0]], dtype=np.int32),
                "score": np.array([[0.0, np.nan], [0.0, 1.5]], dtype=np.float64),
            },
            drop_nan=True,
            drop_zero=True,
            float_dtype="float32",
        )
        assert df.height == 3
        assert df.schema["flag"] == pl.Boolean
        assert df.schema["cnt"] == pl.Int64
        assert df.schema["score"] == pl.Float32

        # drop_nan=False & drop_zero=False 全保留
        df_all = matrix_dict_to_frame(
            dates, syms, {"x": np.array([[np.nan, 0.0], [1.0, 2.0]])}, drop_nan=False, drop_zero=False
        )
        assert df_all.height == 4

        # 空日期与全 NaN 均返回带精确 schema 的空表
        empty_by_dates = matrix_dict_to_frame(
            np.empty(0, dtype=np.int64),
            syms,
            {
                "b": np.empty((0, 2), dtype=np.bool_),
                "i": np.empty((0, 2), dtype=np.int64),
                "f": np.empty((0, 2), dtype=np.float64),
            },
            float_dtype="float32",
        )
        assert empty_by_dates.height == 0 and empty_by_dates.schema["f"] == pl.Float32

        empty_by_nan = matrix_dict_to_frame(dates, syms, {"f": np.full((2, 2), np.nan)})
        assert empty_by_nan.height == 0 and empty_by_nan.schema["f"] == pl.Float64

        # 异常参数 Fail-Fast
        with pytest.raises(ValueError, match="不能为空"):
            matrix_dict_to_frame(dates, syms, {})
        with pytest.raises(ValueError, match="1D"):
            matrix_dict_to_frame(dates.reshape(1, 2), syms, {"x": np.zeros((2, 2))})
        with pytest.raises(ValueError, match="形状"):
            matrix_dict_to_frame(dates, syms, {"x": np.zeros((3, 2))})

    def test_align_asof_1d_1m_mixed_freq_and_validation(self):
        from cq.engine.panel_ops import _align_asof

        # 1d 美股 2024-03-08 00:00-05:00 (+16h -> 北京 03-09 05:00) -> 对齐到 03-11 A 股 1m
        us_day = (
            pl.Series(["2024-03-08 00:00:00", "2024-03-11 00:00:00"])
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", time_zone="America/New_York")
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .to_numpy()
        )
        cn_1m_qmt = (
            pl.Series(["2024-03-11 09:30:00", "2024-03-11 15:00:00"])
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", time_zone="Asia/Shanghai")
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .to_numpy()
        )
        res_1m = _align_asof(
            np.array([10.0, 20.0]),
            us_day,
            cn_1m_qmt,
            offset="16h",
        )
        assert np.all(res_1m == 10.0)

        # 负 offset 示例：提前 1h 可见，同时必须触发 UserWarning 防呆提醒且指向调用方
        with pytest.warns(UserWarning, match="负 offset") as rec_neg:
            res_neg = _align_asof(
                np.array([10.0, 20.0]),
                us_day,
                cn_1m_qmt,
                offset="-1h",
            )
        assert len(rec_neg) == 1
        assert rec_neg[0].filename == __file__
        assert res_neg[0] == 10.0 and res_neg[1] == 20.0

        # 非法数组/时间戳维度或 dtype 均 Fail-Fast
        with pytest.raises(ValueError, match="target_dates"):
            _align_asof(np.array([10.0, 20.0]), us_day, np.array([], dtype=np.int64))
        with pytest.raises(TypeError, match="target_dates"):
            _align_asof(np.array([10.0, 20.0]), us_day, np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="source_dates"):
            _align_asof(np.array([10.0, 20.0]), np.array([], dtype=np.int64), cn_1m_qmt)
        with pytest.raises(TypeError, match="source_dates"):
            _align_asof(np.array([10.0, 20.0]), np.array([1.0, 2.0]), cn_1m_qmt)
        with pytest.raises(TypeError, match="source_values"):
            _align_asof(np.array(["a", "b"]), us_day, cn_1m_qmt)
