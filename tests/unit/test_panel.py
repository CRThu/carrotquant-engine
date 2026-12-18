"""
单元测试：统一行情数据面板 (test_panel.py)
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import polars as pl
import pytest

import cq.engine as ce
from cq.engine.panel import Panel, infer_limit_masks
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
        with pytest.raises(ValueError, match="非数值类型"):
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
        from cq.engine.panel import _ffill_positive_2d

        empty = np.empty((0, 2), dtype=np.float64)
        out = _ffill_positive_2d(empty)
        assert out.shape == (0, 2)


class TestEventTableAndFieldTable:
    def test_event_table_day_and_exact_and_aggregations(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays(t=4, n=2)
        # 故意乱序传入，验证按 _std_ts 稳定排序后 first/last 确定性；含 NaN 验证 count 口径
        ev_df = pl.DataFrame({
            "timestamp": [
                int(dates[1]) + 7200_000,   # 同日较晚记录 (250.0)
                int(dates[1]) + 3600_000,   # 同日较早记录 (100.0)
                int(dates[1]) + 9000_000,   # 同日 NaN 记录
                int(dates[2]),              # step=2 sh.600001
                int(dates[0]) - 86_400_000, # 范围外时间
                int(dates[1]),              # 范围外标的
            ],
            "symbol": ["sh.600000", "sh.600000", "sh.600000", "sh.600001", "sh.600000", "sz.999999"],
            "net_amount": [250.0, 100.0, float("nan"), -50.0, 999.0, 888.0],
            "branch": ["游资B", "机构A", "空值", "机构C", "忽略", "忽略"],
        })

        panel = Panel(dates, symbols, o, h, l, c, events={"lhb": ev_df}, event_align_by="day", event_tz="UTC")
        ev = panel.events["lhb"]

        assert ev.total_events == 4
        assert "EventTable: T=4, N=2, events=4" in repr(ev)
        assert len(ev.at_symbol(1, "sh.600000")) == 3
        assert ev.at_symbol(0, "sh.600000") == []
        assert ev.at(2)["sh.600001"][0]["branch"] == "机构C"

        # 向量化掩码与条件过滤（where），以及各种聚合（first/last 按时间排序确定，count 指定列时排除 NaN）
        mask = ev.to_mask()
        assert mask.shape == (4, 2)
        assert mask[1, 0] and mask[2, 1] and not mask[0, 0]
        big_mask = ev.to_mask(where=lambda r: r["net_amount"] is not None and r["net_amount"] > 200.0)
        assert big_mask[1, 0] and not big_mask[2, 1]

        # 通用正/反查 .query() 与 .df
        assert ev.df.height == 4
        assert ev.query(symbol="sh.600001")["branch"].to_list() == ["机构C"]
        assert ev.query(branch=["机构A", "机构C"])["symbol"].to_list() == ["sh.600000", "sh.600001"]
        assert ev.query().height == 4
        with pytest.raises(KeyError, match="不存在列"):
            ev.query(missing="x")

        assert ev.to_matrix("net_amount", agg="sum")[1, 0] == 350.0
        assert ev.to_matrix("net_amount", agg="mean")[1, 0] == 175.0
        assert ev.to_matrix("net_amount", agg="first")[1, 0] == 100.0
        assert ev.to_matrix("net_amount", agg="last")[1, 0] == 250.0
        assert ev.to_matrix("net_amount", agg="max")[1, 0] == 250.0
        assert ev.to_matrix("net_amount", agg="min")[1, 0] == 100.0
        assert ev.to_matrix(agg="count", fill_value=0.0)[1, 0] == 3.0
        assert ev.to_matrix("net_amount", agg="count", fill_value=0.0)[1, 0] == 2.0
        assert np.isnan(ev.to_matrix("net_amount", agg="sum")[0, 0])

        # Panel.slice() 同步截断 EventTable 与 .df 防未来（统一 slice(end, start=0) 签名）
        p_sub = panel.slice(2, start=1)
        assert p_sub.events["lhb"].n_steps == 1
        assert len(p_sub.events["lhb"].at_symbol(0, "sh.600000")) == 3
        assert p_sub.events["lhb"].total_events == 3
        assert p_sub.events["lhb"].df.height == 3
        assert p_sub.events["lhb"].query(symbol="sh.600001").is_empty()

        # 默认 align_by="exact" 精确毫秒匹配
        p_exact = Panel(dates, symbols, o, h, l, c, events={"lhb": ev_df})
        assert p_exact.events["lhb"].total_events == 1
        assert p_exact.events["lhb"].at_symbol(2, "sh.600001")[0]["net_amount"] == -50.0

    def test_event_table_ashare_timezone_day_alignment(self):
        """验证 A 股 Asia/Shanghai 跨 UTC 零点不会发生 +1 日静默错位"""
        from cq.engine.time_utils import parse_date_to_ms

        # A 股日线 2024-01-02 与 2024-01-03 的 00:00:00+08:00 (UTC 为前一日 16:00:00)
        d0 = parse_date_to_ms("2024-01-02T00:00:00+08:00")
        d1 = parse_date_to_ms("2024-01-03T00:00:00+08:00")
        dates = np.array([d0, d1], dtype=np.int64)
        symbols = ["sh.600000"]
        p_arr = np.array([[10.0], [11.0]], dtype=np.float64)

        # 事件发生在 2024-01-02 15:30:00+08:00 (UTC 为 2024-01-02 07:30:00)
        ev_ts = parse_date_to_ms("2024-01-02T15:30:00+08:00")
        ev_df = pl.DataFrame({
            "timestamp": [ev_ts],
            "symbol": ["sh.600000"],
            "net_amount": [500.0],
        })

        panel = Panel(
            dates, symbols, p_arr, p_arr, p_arr, p_arr,
            events={"lhb": ev_df},
            event_align_by="day",
            event_tz="Asia/Shanghai",
        )
        # 必须对齐到 step=0 (2024-01-02)，绝不能错位到 step=1 (2024-01-03)
        assert len(panel.events["lhb"].at_symbol(0, "sh.600000")) == 1
        assert panel.events["lhb"].at_symbol(1, "sh.600000") == []
        assert panel.events["lhb"].to_matrix("net_amount")[0, 0] == 500.0

        # 非法时区显式抛错
        with pytest.raises(ValueError, match="无效的 IANA 时区"):
            EventTable.from_df(ev_df, dates, symbols, align_by="day", tz="Mars/Phobos")

    def test_event_table_errors_and_empty(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays(t=3, n=2)
        empty_ev = EventTable.from_df(pl.DataFrame(), dates, symbols)
        assert empty_ev.total_events == 0
        assert not np.any(empty_ev.to_mask())

        # 分钟线（同日多 Bar）禁止 align_by="day"
        min_dates = np.array([1704067200000, 1704067260000, 1704067320000], dtype=np.int64)
        ev_df = pl.DataFrame({"timestamp": [1704067200000], "symbol": ["sh.600000"], "val": [1.0]})
        with pytest.raises(ValueError, match="不支持 align_by='day'"):
            EventTable.from_df(ev_df, min_dates, symbols, align_by="day")

        with pytest.raises(ValueError, match="align_by 仅支持"):
            EventTable.from_df(ev_df, dates, symbols, align_by="invalid")
        with pytest.raises(ValueError, match="缺失必需列: 'symbol'"):
            EventTable.from_df(pl.DataFrame({"timestamp": [1]}), dates, symbols)
        with pytest.raises(ValueError, match="'symbol' 列包含 null"):
            EventTable.from_df(pl.DataFrame({"timestamp": [1], "symbol": [None]}), dates, symbols)
        with pytest.raises(ValueError, match="时间列包含 null"):
            EventTable.from_df(pl.DataFrame({"timestamp": [None], "symbol": ["sh.600000"]}), dates, symbols)

        ev = EventTable.from_df(ev_df, dates, symbols)
        with pytest.raises(IndexError, match="超出 EventTable"):
            ev.at(5)
        with pytest.raises(ValueError, match="非法事件切片区间"):
            ev.slice(2, start=2)
        with pytest.raises(ValueError, match="不支持的聚合方式"):
            ev.to_matrix("val", agg="median")
        with pytest.raises(ValueError, match="必须指定数值列名"):
            ev.to_matrix(agg="sum")
        with pytest.raises(KeyError, match="不存在列"):
            ev.to_matrix("missing", agg="sum")
        with pytest.raises(KeyError, match="不存在列"):
            ev.to_matrix("missing", agg="count")

        # 同长度但 dates 不同的预构建 EventTable 传入 Panel 显式报错
        with pytest.raises(ValueError, match="时间轴或标的列表与 Panel 不一致"):
            Panel(dates, symbols, o, h, l, c, events={"bad": EventTable.from_df(ev_df, dates + 1, symbols)})

    def test_field_table_workflow_and_errors(self):
        dates, symbols, o, h, l, c, _ = _make_basic_arrays(t=3, n=3)
        df_concept = pl.DataFrame({
            "symbol": ["sh.600000", "sh.600000", "sh.600001", "sh.600002", "sz.999999"],
            "board_name": ["银行", "算力", "半导体", "医药", "算力"],
            "industry": ["金融", "金融", "电子", None, "科技"],
        })

        panel = Panel(dates, symbols, o, h, l, c, fields={"concept": df_concept})
        ft = panel.fields["concept"]
        assert "FieldTable: N=3, mapped=3" in repr(ft)

        # 热路径 O(1) 单股查询 + 通用正/反查 .query() 与 .df
        assert len(ft.get("sh.600000")) == 2
        assert ft.get("sz.000001") == []
        assert ft.df.height == 4
        assert ft.query(symbol="sh.600000")["board_name"].to_list() == ["银行", "算力"]
        assert ft.query(board_name=["算力", "半导体"])["symbol"].to_list() == ["sh.600000", "sh.600001"]
        assert ft.query(board_name="不存在概念")["symbol"].to_list() == []
        assert ft.query(industry=None)["symbol"].to_list() == ["sh.600002"]

        # 向量化 mask（单值与多值集合）
        assert ft.mask("board_name", "算力").tolist() == [True, False, False]
        assert ft.mask("board_name", ["算力", "半导体"]).tolist() == [True, True, False]

        # 1:N 行业分组标签：首条为 None 时取后续首条非空，全 None 时回退 default
        df_labels_1n = pl.DataFrame({
            "symbol": ["sh.600000", "sh.600000", "sh.600001", "sh.600002"],
            "industry": [None, "金融", "电子", None],
        })
        ft_1n = FieldTable.from_df(df_labels_1n, symbols)
        assert ft_1n.labels("industry", default="Unknown").tolist() == ["金融", "电子", "Unknown"]

        labels = ft.labels("industry", default="Unknown")
        assert labels.tolist() == ["金融", "电子", "Unknown"]

        # 手动构造（不传 df）兜底构建 .df
        ft_manual = FieldTable(symbols, ["symbol", "board_name"], {"sh.600000": [{"symbol": "sh.600000", "board_name": "银行"}]})
        assert ft_manual.query(board_name="银行")["symbol"].to_list() == ["sh.600000"]
        ev_manual = EventTable(dates, symbols, ["symbol", "val"], {0: {"sh.600000": [{"symbol": "sh.600000", "val": 1.0}]}})
        assert ev_manual.query(symbol="sh.600000")["val"].to_list() == [1.0]

        # 空表与异常校验
        empty_ft = FieldTable.from_df(pl.DataFrame(), symbols)
        assert empty_ft.get("sh.600000") == []
        assert empty_ft.df.is_empty()

        with pytest.raises(ValueError, match="缺失必需列: 'symbol'"):
            FieldTable.from_df(pl.DataFrame({"a": [1]}), symbols)
        with pytest.raises(ValueError, match="'symbol' 列包含 null"):
            FieldTable.from_df(pl.DataFrame({"symbol": [None], "a": [1]}), symbols)
        with pytest.raises(ValueError, match="至少需要 1 个属性列"):
            FieldTable.from_df(pl.DataFrame({"symbol": ["sh.600000"]}), symbols)
        with pytest.raises(KeyError, match="不存在列"):
            ft.query(missing="x")
        with pytest.raises(KeyError, match="不存在列"):
            ft.mask("missing", "x")
        with pytest.raises(KeyError, match="不存在列"):
            ft.labels("missing")
        with pytest.raises(ValueError, match="标的列表与 Panel 不一致"):
            Panel(dates, symbols, o, h, l, c, fields={"bad": FieldTable.from_df(df_concept, symbols[:2])})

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


class TestReadonlyDeepIsolationAndAdjFactorGuards:
    """P0-3 深度只读隔离与 Panel.from_df 复权因子严格校验测试"""

    def test_readonly_view_blocks_event_field_and_dict_mutation(self):
        dates = np.arange(4, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        prices = np.full((4, 2), 10.0)
        ev_df = pl.DataFrame(
            {"timestamp": [int(dates[0])], "symbol": ["a"], "val": [1.0]}
        )
        fd_df = pl.DataFrame({"symbol": ["a", "b"], "ind": ["bank", "tech"]})
        panel = Panel(
            dates=dates,
            symbols=["a", "b"],
            open=prices,
            high=prices,
            low=prices,
            close=prices,
            extra={"pe": prices},
            events={"ev": ev_df},
            fields={"fd": fd_df},
        )
        ro = panel.readonly_view()
        assert set(vars(panel).keys()) == set(vars(ro).keys())
        assert not ro.events["ev"].dates.flags.writeable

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
    """验证三档正向复权模式：AdjustmentFactors / 稀疏事件表（含跨周期 1m） / pre_close 推导"""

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
