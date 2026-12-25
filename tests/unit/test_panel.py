"""
Panel 统一行情数据面板单元测试 (tests/unit/test_panel.py)
"""

from dataclasses import dataclass
from typing import Dict, List
import warnings
import numpy as np
import polars as pl
import pytest

import cq.engine as ce
from cq.engine.panel import Panel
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


class TestPanelInitAndValidation:
    def test_basic_init_and_zero_copy(self):
        dates, symbols, o, h, l, c, v = _make_basic_arrays()
        bench = np.linspace(3000.0, 3100.0, 5)
        extra_2d = np.ones((5, 2), dtype=np.float64)
        extra_1d = np.arange(5, dtype=np.float64)

        panel = Panel(
            dates=dates,
            symbols=symbols,
            open=o,
            high=h,
            low=l,
            close=c,
            volume=v,
            benchmark=bench,
            extra={"factor": extra_2d, "regime": extra_1d},
        )

        assert panel.shape == (5, 2)
        assert panel.n_steps == 5
        assert panel.n_symbols == 2
        assert not panel.has_adj
        # C-Contiguous float64 零拷贝复用
        assert np.shares_memory(panel.open, o)
        assert panel.adj_close is panel.close
        assert panel.can_buy is panel.can_sell
        assert panel.is_tradable is panel.can_buy
        assert np.all(panel.is_tradable)
        assert panel.benchmark is not None
        assert "factor" in panel.extra and "regime" in panel.extra
        assert "Panel: T=5, N=2" in repr(panel)

    def test_init_with_explicit_adj_and_asymmetric_masks(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays()
        can_buy = np.ones((5, 2), dtype=bool)
        can_buy[2, 0] = False
        can_sell = np.ones((5, 2), dtype=bool)
        can_sell[3, 1] = False

        panel = Panel(
            dates=dates,
            symbols=symbols,
            open=o,
            high=h,
            low=l,
            close=c,
            adj_factors=np.full(o.shape, 2.0),
            can_buy=can_buy,
            can_sell=can_sell,
        )

        assert panel.has_adj
        assert np.allclose(panel.adj_close, c * 2.0)
        assert not panel.can_buy[2, 0] and panel.can_sell[2, 0]
        assert panel.can_buy[3, 1] and not panel.can_sell[3, 1]
        assert not panel.is_tradable[2, 0]
        assert not panel.is_tradable[3, 1]

    def test_validation_errors(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays()

        # 空 / 2D / 非整型 / 非升序 dates
        with pytest.raises(ValueError, match="非空 1D"):
            Panel(np.array([], dtype=np.int64), symbols, o, h, l, c)
        with pytest.raises(ValueError, match="非空 1D"):
            Panel(dates.reshape(1, -1), symbols, o, h, l, c)
        with pytest.raises(TypeError, match="整型时间戳"):
            Panel(dates.astype(np.float64), symbols, o, h, l, c)
        with pytest.raises(ValueError, match="严格升序"):
            Panel(np.array([1, 2, 2, 4, 5]), symbols, o, h, l, c)

        # 空 / 重复 symbols
        with pytest.raises(ValueError, match="symbols 不能为空"):
            Panel(dates, [], o, h, l, c)
        with pytest.raises(ValueError, match="重复标的代码"):
            Panel(dates, ["sh.600000", "sh.600000"], o, h, l, c)

        # OHLC 形状错误
        with pytest.raises(ValueError, match="形状必须为"):
            Panel(dates, symbols, o[:, :1], h, l, c)

        # adj_factors 与 adj_from_pre_close 互斥
        with pytest.raises(ValueError, match="互斥"):
            Panel(
                dates, symbols, o, h, l, c,
                adj_factors=np.ones(o.shape),
                adj_from_pre_close=True,
                pre_close=c,
            )

        # 掩码形状 / 类型 / 互斥错误
        with pytest.raises(ValueError, match="掩码 'is_tradable'"):
            Panel(dates, symbols, o, h, l, c, is_tradable=np.ones((5, 1), dtype=bool))
        with pytest.raises(TypeError, match="必须为 bool 类型"):
            Panel(dates, symbols, o, h, l, c, can_buy=np.full((5, 2), np.nan))
        with pytest.raises(ValueError, match="互斥"):
            Panel(
                dates, symbols, o, h, l, c,
                is_tradable=np.ones((5, 2), dtype=bool),
                can_buy=np.ones((5, 2), dtype=bool),
            )

        # benchmark 形状错误
        with pytest.raises(ValueError, match="benchmark 必须为长度"):
            Panel(dates, symbols, o, h, l, c, benchmark=np.ones(3))

        # extra 形状错误
        with pytest.raises(ValueError, match="extra\\['bad'\\]"):
            Panel(dates, symbols, o, h, l, c, extra={"bad": np.ones((4, 2))})


class TestPanelBehaviorAndSlice:
    def test_ffill_close_and_suspension_mask(self):
        dates, symbols, o, h, l, c, v = _make_basic_arrays(t=5, n=2)
        # 标的 0：期初停牌(t=0 NaN)，t=2 停牌(NaN)，t=4 价格 0 无效
        c[0, 0] = np.nan
        c[2, 0] = np.nan
        c[4, 0] = 0.0
        # 标的 1：t=1 成交量为 0（停牌）
        v[1, 1] = 0.0

        panel = Panel(dates, symbols, o, h, l, c, volume=v)

        assert np.isnan(panel.ffill_close[0, 0])
        assert panel.ffill_close[1, 0] == c[1, 0]
        assert panel.ffill_close[2, 0] == c[1, 0]
        assert panel.ffill_close[3, 0] == c[3, 0]
        assert panel.ffill_close[4, 0] == c[3, 0]

        assert not panel.is_tradable[0, 0]
        assert not panel.is_tradable[2, 0]
        assert not panel.is_tradable[4, 0]
        assert not panel.is_tradable[1, 1]
        assert panel.is_tradable[2, 1]

    def test_get_symbol_idx(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays()
        panel = Panel(dates, symbols, o, h, l, c)

        assert panel.get_symbol_idx("sh.600001") == 1
        assert panel.get_symbol_idx(0) == 0
        assert panel.get_symbol_idx(np.int64(1)) == 1

        with pytest.raises(KeyError, match="不在当前 Panel"):
            panel.get_symbol_idx("sz.000001")
        with pytest.raises(IndexError, match="超出范围"):
            panel.get_symbol_idx(5)
        with pytest.raises(TypeError, match="不支持的标的索引类型"):
            panel.get_symbol_idx(True)

    def test_slice_and_with_tradable(self):
        dates, symbols, o, h, l, c, v = _make_basic_arrays(t=6, n=2)
        c[2, 0] = np.nan  # t=2 停牌
        panel = Panel(
            dates, symbols, o, h, l, c,
            adj_factors=np.full(o.shape, 1.5),
            volume=v, benchmark=np.arange(6, dtype=np.float64),
            extra={"sig": np.ones((6, 2))},
        )

        # start == 0 前缀切片：复用 ffill_close，严格无未来
        p_prefix = panel.slice(3)
        assert p_prefix.shape == (3, 2)
        assert np.shares_memory(p_prefix.close, panel.close)
        assert p_prefix.ffill_close[2, 0] == c[1, 0]
        assert p_prefix.benchmark is not None and len(p_prefix.benchmark) == 3

        # start > 0 切片：起点停牌时 ffill_close[0] 必须为 NaN（不泄漏 start 之前的数据）
        p_mid = panel.slice(5, start=2)
        assert p_mid.shape == (3, 2)
        assert np.isnan(p_mid.ffill_close[0, 0])
        assert p_mid.ffill_close[1, 0] == c[3, 0]

        # 非法切片区间
        with pytest.raises(ValueError, match="非法切片区间"):
            panel.slice(0)
        with pytest.raises(ValueError, match="非法切片区间"):
            panel.slice(3, start=3)
        with pytest.raises(ValueError, match="非法切片区间"):
            panel.slice(10)

        # with_tradable 共享价格数组，不修改原面板
        new_buy = np.zeros((6, 2), dtype=bool)
        p_new = panel.with_tradable(can_buy=new_buy)
        assert np.shares_memory(p_new.close, panel.close)
        assert not np.any(p_new.can_buy)
        assert panel.can_buy[0, 0]  # 原面板未被污染

    def test_panel_unified_getitem_indexing(self):
        """验证 Panel[col] / Panel[col, time] / Panel[col, time, symbol] 统一多维索引"""
        dates, symbols, o, h, l, c, v = _make_basic_arrays(t=5, n=3)
        panel = Panel(
            dates, symbols, o, h, l, c,
            volume=v,
            extra={"pe": np.full((5, 3), 12.0), "macro": np.arange(5, dtype=np.float64)},
        )
        np.testing.assert_array_equal(panel["close"], c)
        np.testing.assert_array_equal(panel[("adj_close",)], c)
        np.testing.assert_array_equal(panel["close", -2:], c[-2:])
        assert panel["close", -1, "sh.600001"] == float(c[-1, 1])
        np.testing.assert_array_equal(panel["pe", -3:, "sh.600000"], np.full(3, 12.0))
        np.testing.assert_array_equal(panel["close", :, ["sh.600000", "sh.600002"]], c[:, [0, 2]])
        np.testing.assert_array_equal(panel["close", :, 1], c[:, 1])
        assert panel["macro", -1] == 4.0

        with pytest.raises(IndexError, match="1D 字段不支持"):
            _ = panel["macro", -1, "sh.600000"]
        with pytest.raises(KeyError, match="不存在或未提供字段"):
            _ = panel["amount"]
        with pytest.raises(KeyError, match="不存在或未提供字段"):
            _ = panel["nope"]
        with pytest.raises(KeyError, match="不存在或未提供字段"):
            _ = panel["symbols"]
        with pytest.raises(KeyError, match="不存在或未提供字段"):
            _ = panel["_private"]
        with pytest.raises(TypeError, match="字段名必须为 str"):
            _ = panel[(123,)]
        with pytest.raises(KeyError, match="Panel 下标格式"):
            _ = panel[123]


class TestPanelFromMatrix:
    def test_from_matrix_full_workflow(self):
        dates, symbols, o, h, l, c, v = _make_basic_arrays(t=4, n=2)
        raw_mat = MockMatrixData(
            dates=dates,
            symbols=symbols,
            arrays={"open": o, "high": h, "low": l, "close": c, "volume": v, "turnover": v * 0.01},
        )
        bench_mat = MockMatrixData(
            dates=dates,
            symbols=["sh.000300"],
            arrays={"close": np.array([[3000.0], [3010.0], [3020.0], [3030.0]])},
        )
        extra_mat = MockMatrixData(
            dates=dates,
            symbols=symbols,
            arrays={"pe_ttm": np.full((4, 2), 15.0)},
        )
        panel = Panel.from_matrix(
            raw=raw_mat,
            adj_factors=np.full((4, 2), 2.0),
            benchmark=bench_mat,
            extra={"pe": extra_mat, "custom": np.ones((4, 2))},
        )

        assert panel.shape == (4, 2)
        assert panel.has_adj
        # C-Contiguous float64 零拷贝验证
        assert np.shares_memory(panel.open, o)
        assert np.allclose(panel.adj_close, c * 2)
        assert np.allclose(panel.benchmark, [3000.0, 3010.0, 3020.0, 3030.0])
        assert "pe" in panel.extra and "custom" in panel.extra and "turnover" in panel.extra

    def test_from_matrix_float32_and_fortran_order(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays(t=4, n=2)
        raw_mat = MockMatrixData(
            dates=dates,
            symbols=symbols,
            arrays={
                "open": np.asfortranarray(o, dtype=np.float32),
                "high": np.asfortranarray(h, dtype=np.float32),
                "low": np.asfortranarray(l, dtype=np.float32),
                "close": np.asfortranarray(c, dtype=np.float32),
            },
        )
        panel = Panel.from_matrix(raw_mat)
        assert panel.open.dtype == np.float64 and panel.open.flags["C_CONTIGUOUS"]
        assert np.allclose(panel.close, c)

    def test_from_matrix_errors(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays(t=4, n=2)
        raw_mat = MockMatrixData(dates, symbols, {"open": o, "high": h, "low": l, "close": c})

        with pytest.raises(TypeError, match="raw 必须为 MatrixData"):
            Panel.from_matrix({"open": o})

        bad_raw = MockMatrixData(dates, symbols, {"open": o, "close": c})
        with pytest.raises(ValueError, match="缺失必需的 OHLC"):
            Panel.from_matrix(bad_raw)
        with pytest.raises(TypeError, match="raw.dates 必须为整型"):
            Panel.from_matrix(MockMatrixData(dates.astype(np.float64), symbols, raw_mat.arrays))

        # adj_factors 与 adj_from_pre_close 校验
        with pytest.raises(ValueError, match="形状必须为"):
            Panel.from_matrix(raw_mat, adj_factors=np.ones((2, 2)))
        with pytest.raises(ValueError, match="pre_close"):
            Panel.from_matrix(raw_mat, adj_from_pre_close=True)

        # benchmark 校验
        with pytest.raises(TypeError, match="benchmark.dates 必须为整型"):
            Panel.from_matrix(
                raw_mat,
                benchmark=MockMatrixData(dates.astype(np.float64), ["idx"], {"close": np.ones((4, 1))}),
            )
        with pytest.raises(ValueError, match="benchmark MatrixData 与主矩阵 dates"):
            Panel.from_matrix(raw_mat, benchmark=MockMatrixData(dates + 1, ["idx"], {"close": np.ones((4, 1))}))
        with pytest.raises(ValueError, match="缺失 'close'"):
            Panel.from_matrix(raw_mat, benchmark=MockMatrixData(dates, ["idx"], {"open": np.ones((4, 1))}))
        with pytest.raises(ValueError, match="仅包含 1 个标的"):
            Panel.from_matrix(raw_mat, benchmark=MockMatrixData(dates, symbols, {"close": c}))

        # benchmark 直接传 1D ndarray
        p_bench = Panel.from_matrix(raw_mat, benchmark=np.ones(4))
        assert p_bench.benchmark is not None and len(p_bench.benchmark) == 4

        # extra 多字段 MatrixData 报错
        multi_extra = MockMatrixData(dates, symbols, {"a": o, "b": c})
        with pytest.raises(ValueError, match="多字段 MatrixData"):
            Panel.from_matrix(raw_mat, extra={"m": multi_extra})


class TestPanelFromDf:
    def test_from_df_and_lazyframe(self):
        df = pl.DataFrame({
            "timestamp": [1704067200000, 1704153600000, 1704240000000, 1704067200000, 1704240000000],
            "symbol": ["sh.600000", "sh.600000", "sh.600000", "sz.000001", "sz.000001"],
            "open": [10.0, 11.0, 12.0, 20.0, 22.0],
            "high": [10.5, 11.5, 12.5, 20.5, 22.5],
            "low": [9.5, 10.5, 11.5, 19.5, 21.5],
            "close": [10.2, 11.2, 12.2, 20.2, 22.2],
            "volume": [100.0, 200.0, 300.0, 400.0, 500.0],
            "back_adj_factor": [1.0, 1.0, 2.0, 1.5, 1.5],
            "pe": [10.0, 11.0, 12.0, 8.0, 9.0],
        })

        # 测试 LazyFrame 自动 collect
        panel = Panel.from_df(df.lazy(), adj_factor_col="back_adj_factor", extra_cols=["pe"])
        assert panel.shape == (3, 2)
        assert panel.symbols == ["sh.600000", "sz.000001"]
        assert panel.has_adj
        # sz.000001 在第 2 天缺失（停牌）
        assert np.isnan(panel.close[1, 1])
        assert not panel.is_tradable[1, 1]
        assert panel.ffill_close[1, 1] == 20.2
        # 复权价格校验
        assert panel.adj_close[2, 0] == pytest.approx(24.4)
        assert panel.extra["pe"][0, 1] == 8.0

    def test_from_df_errors(self):
        with pytest.raises(TypeError, match="Polars DataFrame"):
            Panel.from_df({"a": [1]})

        with pytest.raises(ValueError, match="空 DataFrame"):
            Panel.from_df(pl.DataFrame())

        with pytest.raises(ValueError, match="缺失必需列: 'symbol'"):
            Panel.from_df(pl.DataFrame({"timestamp": [1], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0]}))

        with pytest.raises(ValueError, match="缺失必需的 OHLC"):
            Panel.from_df(pl.DataFrame({"timestamp": [1], "symbol": ["a"], "close": [1.0]}))

        valid_df = pl.DataFrame({
            "timestamp": [1704067200000],
            "symbol": ["a"],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0],
            "note": ["text"],
        })
        with pytest.raises(ValueError, match="复权因子列 'missing' 不存在"):
            Panel.from_df(valid_df, adj_factor_col="missing")
        with pytest.raises(ValueError, match="extra 列 'missing' 不存在"):
            Panel.from_df(valid_df, extra_cols=["missing"])
        with pytest.raises(ValueError, match="非数值/布尔类型"):
            Panel.from_df(valid_df, extra_cols=["note"])

    def test_from_df_p0_guards(self):
        # 1. 乱序行 + datetime 字符串列 -> 精确对齐无错位
        df_unordered = pl.DataFrame({
            "datetime": ["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-01"],
            "symbol": ["sz.000001", "sh.600000", "sh.600000", "sz.000001"],
            "open": [21.0, 10.0, 11.0, 20.0],
            "high": [21.5, 10.5, 11.5, 20.5],
            "low": [20.5, 9.5, 10.5, 19.5],
            "close": [21.2, 10.2, 11.2, 20.2],
        })
        p = Panel.from_df(df_unordered)
        assert p.symbols == ["sh.600000", "sz.000001"]
        assert p.close[0, 0] == 10.2 and p.close[1, 0] == 11.2
        assert p.close[0, 1] == 20.2 and p.close[1, 1] == 21.2

        # 2. 重复 (timestamp, symbol) 显式抛错
        df_dup = pl.DataFrame({
            "timestamp": [1704067200000, 1704067200000],
            "symbol": ["sh.600000", "sh.600000"],
            "open": [10.0, 99.0], "high": [10.0, 99.0], "low": [10.0, 99.0], "close": [10.0, 99.0],
        })
        with pytest.raises(ValueError, match="重复的 \\(timestamp, symbol\\)"):
            Panel.from_df(df_dup)

        # 3. null 时间戳与 null symbol 显式抛错
        df_null_ts = pl.DataFrame({
            "timestamp": [None], "symbol": ["sh.600000"],
            "open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0],
        })
        with pytest.raises(ValueError, match="时间列包含 null"):
            Panel.from_df(df_null_ts)

        df_null_sym = pl.DataFrame({
            "timestamp": [1704067200000], "symbol": [None],
            "open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0],
        })
        with pytest.raises(ValueError, match="'symbol' 列包含 null"):
            Panel.from_df(df_null_sym)

        # 4. 有效行情单元格期初缺失 adj_factor 严禁静默回退 1.0
        df_missing_adj = pl.DataFrame({
            "timestamp": [1704067200000, 1704153600000],
            "symbol": ["sh.600000", "sh.600000"],
            "open": [10.0, 10.0], "high": [10.0, 10.0], "low": [10.0, 10.0], "close": [10.0, 10.0],
            "back_adj_factor": [None, 5.0],
        })
        with pytest.raises(ValueError, match="缺失有效的正复权因子"):
            Panel.from_df(df_missing_adj, adj_factor_col="back_adj_factor")


class TestReadonlyDeepIsolationAndAdjFactorGuards:
    """P0-3 深度只读隔离与 Panel.from_df 复权因子严格校验测试"""

    def test_readonly_view_blocks_event_field_and_dict_mutation(self):
        dates = np.arange(4, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        prices = np.full((4, 2), 10.0)
        ev_df = pl.DataFrame(
            {"timestamp": [int(dates[0])], "symbol": ["a"], "val": [1.0]}
        )
        fd_df = pl.DataFrame({"symbol": ["a", "b"], "ind": ["bank", "tech"]})
        panel = (
            Panel(
                dates=dates,
                symbols=["a", "b"],
                open=prices,
                high=prices,
                low=prices,
                close=prices,
                extra={"pe": prices},
            )
            .add_event("ev", ev_df)
            .add_field("fd", fd_df)
        )
        # 普通 Panel 也暴露只读映射，防止绕过 add_* 校验直接写入
        with pytest.raises(TypeError):
            panel.matrix["new"] = None  # type: ignore[index, assignment]
        with pytest.raises(TypeError):
            panel.events["new"] = panel.events["ev"]  # type: ignore[index]
        with pytest.raises(TypeError):
            panel.fields["new"] = panel.fields["fd"]  # type: ignore[index]

        ro = panel.readonly_view()
        assert set(vars(panel).keys()) == set(vars(ro).keys())
        assert isinstance(ro.symbols, tuple)
        assert isinstance(ro.events["ev"].symbols, tuple)
        assert isinstance(ro.events["ev"].columns, tuple)
        assert isinstance(ro.fields["fd"].symbols, tuple)
        assert isinstance(ro.fields["fd"].columns, tuple)
        assert not ro.events["ev"].dates.flags.writeable
        # readonly_view 的 EventTable / FieldTable (tuple symbols) 仍可挂载回普通 Panel (list symbols)
        panel_reattached = panel.add_event("ev2", ro.events["ev"]).add_field("fd2", ro.fields["fd"])
        assert "ev2" in panel_reattached.events and "fd2" in panel_reattached.fields

        # 修改返回副本不得污染原 Panel
        at_copy = ro.events["ev"].at(0)
        at_copy["a"][0]["val"] = 999.0
        assert panel.events["ev"].at(0)["a"][0]["val"] == 1.0

        fd_copy = ro.fields["fd"].get("a")
        fd_copy[0]["ind"] = "hacked"
        assert panel.fields["fd"].get("a")[0]["ind"] == "bank"

        with pytest.raises(TypeError):
            ro.extra["new"] = prices  # type: ignore[index]
        with pytest.raises(TypeError):
            ro.events["new"] = panel.events["ev"]  # type: ignore[index]

    def test_from_df_rejects_missing_adj_factor_on_valid_traded_day(self):
        # 第二天有有效成交价但复权因子为 NaN，严禁被前向填充静默掩盖
        df = pl.DataFrame(
            {
                "timestamp": [1_704_067_200_000, 1_704_153_600_000],
                "symbol": ["a", "a"],
                "open": [10.0, 11.0],
                "high": [10.5, 11.5],
                "low": [9.5, 10.5],
                "close": [10.0, 11.0],
                "adj_factor": [1.0, float("nan")],
            }
        )
        with pytest.raises(ValueError, match="缺失有效的正复权因子"):
            Panel.from_df(df, adj_factor_col="adj_factor")


class TestUnifiedForwardAdjustmentModes:
    """三档正向复权模式（AdjustmentFactors / 稀疏事件表 / adj_from_pre_close）测试"""

    def test_sparse_event_df_and_adjustment_factors_duck_typing_on_intraday_1m(self):
        # 2 个交易日 × 每日 2 根分钟线（共 4 步）；第 2 日发生 10 送 10 除权（factor=2.0）
        day0 = 1_704_067_200_000  # 2024-01-01 00:00 UTC
        day1 = day0 + 86_400_000  # 2024-01-02 00:00 UTC
        dates = np.array([day0 + 60_000, day0 + 120_000, day1 + 60_000, day1 + 120_000], dtype=np.int64)
        symbols = ["sh.600000", "sz.000001"]
        raw_p = np.array(
            [
                [20.0, 10.0],
                [20.0, 10.0],
                [10.0, 10.0],
                [11.0, 10.0],
            ]
        )
        # 形态 1：稀疏复权因子事件表（仅含除权日 1 条记录，首日前自动填 1.0，分钟线按日自动展开）
        ev_factor_df = pl.DataFrame(
            {
                "timestamp": [day1],
                "symbol": ["sh.600000"],
                "back_adj_factor": [2.0],
            }
        )
        p_df = Panel(
            dates=dates,
            symbols=symbols,
            open=raw_p,
            high=raw_p,
            low=raw_p,
            close=raw_p,
            adj_factors=ev_factor_df,
        )
        assert p_df.has_adj
        expected_f = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
        np.testing.assert_allclose(p_df.adj_factors, expected_f)
        np.testing.assert_allclose(p_df.adj_close, raw_p * expected_f)

        # 形态 2：鸭子类型 cq.data.AdjustmentFactors
        class _MockAdjustmentFactors:
            def __init__(self, syms, mat):
                self.symbols = syms
                self._mat = mat

            def for_dates(self, target_dates):
                assert np.array_equal(target_dates, dates)
                return self._mat

        raw_mat = MockMatrixData(
            dates=dates,
            symbols=symbols,
            arrays={"open": raw_p, "high": raw_p, "low": raw_p, "close": raw_p},
        )
        p_af = Panel.from_matrix(
            raw=raw_mat, adj_factors=_MockAdjustmentFactors(symbols, expected_f)
        )
        assert p_af.has_adj
        np.testing.assert_allclose(p_af.adj_close, raw_p * expected_f)

    def test_adj_from_pre_close_derivation_and_intraday_guard(self):
        # 日线：t=0 收 20，t=1 10 送 10 除权 pre_close=10、收 10，t=2 10 派 10 元除息 pre_close=9、收 9
        dates = np.arange(3, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        raw_p = np.array([[20.0], [10.0], [9.0]])
        pre_close = np.array([[20.0], [10.0], [9.0]])
        raw_mat = MockMatrixData(
            dates=dates,
            symbols=["sh.600000"],
            arrays={"open": raw_p, "high": raw_p, "low": raw_p, "close": raw_p, "pre_close": pre_close},
        )
        p = Panel.from_matrix(raw=raw_mat, adj_from_pre_close=True)
        assert p.has_adj
        # t=0: f=1.0 -> adj=20; t=1: f=20/10=2.0 -> adj=20; t=2: f=2.0*(10/9)=20/9 -> adj=20
        np.testing.assert_allclose(p.adj_factors[:, 0], [1.0, 2.0, 20.0 / 9.0])
        np.testing.assert_allclose(p.adj_close[:, 0], [20.0, 20.0, 20.0])

        # 分钟线（同日多 Bar）必须拒绝 adj_from_pre_close
        min_dates = np.array([dates[0], dates[0] + 60_000, dates[1]], dtype=np.int64)
        min_mat = MockMatrixData(
            dates=min_dates,
            symbols=["sh.600000"],
            arrays={"open": raw_p, "high": raw_p, "low": raw_p, "close": raw_p, "pre_close": pre_close},
        )
        with pytest.raises(ValueError, match="不支持 adj_from_pre_close"):
            Panel.from_matrix(raw=min_mat, adj_from_pre_close=True)

    def test_adj_from_pre_close_skips_suspended_days_without_double_compounding(self):
        # P0 回归：停牌日 close=NaN 但数据源仍填除权参考价 pre_close=5.0，严禁停牌日与复牌日重复累乘
        dates = np.arange(3, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        raw_close = np.array([[10.0], [np.nan], [5.2]])
        raw_open = np.array([[10.0], [np.nan], [5.0]])
        pre_close = np.array([[10.0], [5.0], [5.0]])
        p = Panel(
            dates=dates,
            symbols=["sh.600000"],
            open=raw_open,
            high=raw_close,
            low=raw_open,
            close=raw_close,
            pre_close=pre_close,
            adj_from_pre_close=True,
        )
        np.testing.assert_allclose(p.adj_factors[:, 0], [1.0, 1.0, 2.0])
        assert np.isnan(p.adj_close[1, 0])
        assert p.adj_close[2, 0] == pytest.approx(10.4)

    def test_sparse_adj_factor_df_rejects_null_and_from_df_modes(self):
        # P1 回归：稀疏复权事件表含 Polars null 严禁静默丢弃
        dates = np.arange(2, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        raw_p = np.array([[10.0], [5.0]])
        null_ev = pl.DataFrame(
            {"timestamp": [dates[1]], "symbol": ["sh.600000"], "back_adj_factor": [None]}
        )
        with pytest.raises(ValueError, match="包含 null 值"):
            Panel(
                dates=dates,
                symbols=["sh.600000"],
                open=raw_p,
                high=raw_p,
                low=raw_p,
                close=raw_p,
                adj_factors=null_ev,
            )

        # 空稀疏复权事件表仍必须校验必需列；合法 schema 空表合法返回全 1.0
        with pytest.raises(ValueError, match="缺失必需列: 'symbol'"):
            Panel(
                dates=dates,
                symbols=["sh.600000"],
                open=raw_p,
                high=raw_p,
                low=raw_p,
                close=raw_p,
                adj_factors=pl.DataFrame(schema={"timestamp": pl.Int64, "back_adj_factor": pl.Float64}),
            )
        with pytest.raises(ValueError, match="缺失复权因子列"):
            Panel(
                dates=dates,
                symbols=["sh.600000"],
                open=raw_p,
                high=raw_p,
                low=raw_p,
                close=raw_p,
                adj_factors=pl.DataFrame(schema={"timestamp": pl.Int64, "symbol": pl.String}),
            )
        p_empty_valid = Panel(
            dates=dates,
            symbols=["sh.600000"],
            open=raw_p,
            high=raw_p,
            low=raw_p,
            close=raw_p,
            adj_factors=pl.DataFrame(
                schema={"timestamp": pl.Int64, "symbol": pl.String, "back_adj_factor": pl.Float64}
            ),
        )
        np.testing.assert_allclose(p_empty_valid.adj_factors, [[1.0], [1.0]])

        # panel.add_matrix 多字段负 offset 仅触发 1 次 UserWarning 且不含私有函数名
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p_empty_valid.add_matrix(
                "ext",
                {"a": np.array([[1.0], [2.0]]), "b": np.array([[3.0], [4.0]])},
                source_dates=dates,
                offset="-1h",
            )
        neg_warns = [w for w in caught if issubclass(w.category, UserWarning) and "负 offset" in str(w.message)]
        assert len(neg_warns) == 1
        assert "_align_asof" not in str(neg_warns[0].message)
        assert neg_warns[0].filename == __file__

        # Panel.from_df 支持外部稀疏 adj_factors 与 adj_from_pre_close，且与 adj_factor_col 互斥
        kline_df = pl.DataFrame(
            {
                "timestamp": [dates[0], dates[1]],
                "symbol": ["sh.600000", "sh.600000"],
                "open": [20.0, 10.0],
                "high": [20.0, 10.0],
                "low": [20.0, 10.0],
                "close": [20.0, 10.0],
                "pre_close": [20.0, 10.0],
                "af": [1.0, 2.0],
            }
        )
        ev_df = pl.DataFrame(
            {"timestamp": [dates[1]], "symbol": ["sh.600000"], "back_adj_factor": [2.0]}
        )
        p_ev = Panel.from_df(kline_df, adj_factors=ev_df)
        p_pc = Panel.from_df(kline_df, adj_from_pre_close=True)
        np.testing.assert_allclose(p_ev.adj_close, [[20.0], [20.0]])
        np.testing.assert_allclose(p_pc.adj_close, [[20.0], [20.0]])

        with pytest.raises(ValueError, match="互斥"):
            Panel.from_df(kline_df, adj_factor_col="af", adj_factors=ev_df)
        with pytest.raises(ValueError, match="互斥"):
            Panel.from_df(kline_df, adj_factor_col="af", adj_from_pre_close=True)

        # EventTable.to_mask(where=...) 传入字典副本，回调原地篡改不污染内部状态
        ev_tbl = EventTable.from_df(
            pl.DataFrame({"timestamp": [dates[0]], "symbol": ["sh.600000"], "val": [1]}),
            dates=dates,
            symbols=["sh.600000"],
        )

        def _mutating_pred(r):
            r["val"] = 999
            return True

        assert ev_tbl.to_mask(where=_mutating_pred)[0, 0]
        assert ev_tbl.at_symbol(0, "sh.600000")[0]["val"] == 1

    def test_zero_copy_adj_factors_and_bool_extra_and_reserved_key(self):
        dates = np.array([1_704_067_200_000, 1_704_153_600_000], dtype=np.int64)
        df = pl.DataFrame(
            {
                "timestamp": dates,
                "symbol": ["sh.600000", "sh.600000"],
                "open": [20.0, 10.0],
                "high": [20.0, 10.0],
                "low": [20.0, 10.0],
                "close": [20.0, 10.0],
                "af": [1.0, 2.0],
                "is_st": [False, True],
            }
        )
        p = Panel.from_df(df, adj_factor_col="af", extra_cols=["is_st"])
        assert p.extra["is_st"].tolist() == [[0.0], [1.0]]
        assert p.adj_factors is not None

        p_trad = p.with_tradable()
        p_mat = p.add_matrix("m", np.ones((2, 1)), source_dates=dates)
        p_sl = p.slice(1)
        assert p_trad.adj_factors is p.adj_factors
        assert p_mat.adj_factors is p.adj_factors
        assert p_sl.adj_factors is not None and np.shares_memory(p_sl.adj_factors, p.adj_factors)

        with pytest.raises(ValueError, match="内置字段冲突"):
            Panel(
                dates=dates,
                symbols=["sh.600000"],
                open=np.full((2, 1), 10.0),
                high=np.full((2, 1), 10.0),
                low=np.full((2, 1), 10.0),
                close=np.full((2, 1), 10.0),
                extra={"close": np.full((2, 1), 1.0)},
            )
