"""
平行二维矩阵容器 Matrix 与 Panel.add_matrix / ctx.matrix 单元测试 (tests/unit/test_matrix.py)
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import polars as pl
import pytest

from cq.engine.config import BacktestConfig, EngineConfig
from cq.engine.panel import Panel
from cq.engine.tables import FieldTable


@dataclass
class MockMatrixData:
    """模拟 cq.data.MatrixData 鸭子类型"""
    dates: np.ndarray
    symbols: List[str]
    arrays: Dict[str, np.ndarray]


class TestMatrixAndCrossMarket:
    """Matrix 容器隔离、add_matrix 全数据源对齐、ctx.matrix 只读前缀与跨市场防未来测试"""

    def test_top_level_exports_cleanup(self):
        import cq.engine as cqe

        assert hasattr(cqe, "Matrix")
        assert not hasattr(cqe, "align_asof")
        assert "Matrix" in cqe.__all__
        assert "align_asof" not in cqe.__all__

    def test_align_asof_us_dst_to_ashare_open_and_close(self):
        from cq.engine import check_lookahead, LookaheadBiasError
        from cq.engine.panel_ops import _align_asof

        # 美东 2024-03-08 (周五 00:00-05:00) 与 2024-03-11 (周一 00:00-04:00, 已切夏令时)
        us_midnights = (
            pl.Series(["2024-03-08 00:00:00", "2024-03-11 00:00:00"])
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", time_zone="America/New_York")
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .to_numpy()
        )
        # 2024-03-08 美东 16:00 (-05:00) = 北京 2024-03-09 05:00
        # 2024-03-11 美东 16:00 (-04:00) = 北京 2024-03-12 04:00
        us_mat = MockMatrixData(us_midnights, ["^IXIC"], {"close": np.array([[100.0], [200.0]])})

        # A 股 2024-03-08、2024-03-11、2024-03-12 收盘 15:00 (+08:00)
        cn_close = (
            pl.Series(["2024-03-08 15:00:00", "2024-03-11 15:00:00", "2024-03-12 15:00:00"])
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", time_zone="Asia/Shanghai")
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .to_numpy()
        )
        # 内部 _align_asof 严守二维输出 (T, 1)（不再自动拍平为 (T,)）
        aligned_at_close = _align_asof(
            us_mat.arrays["close"], us_midnights, cn_close, offset="16h"
        )
        assert aligned_at_close.shape == (3, 1)
        assert np.isnan(aligned_at_close[0, 0])
        assert aligned_at_close[1, 0] == 100.0
        assert aligned_at_close[2, 0] == 200.0

        # 验证 Panel.from_matrix 已删除 extra 单标的 MatrixData 自动拍平特例
        n_sym = 2
        ohlc = np.full((3, n_sym), 10.0)
        cn_mat = MockMatrixData(
            cn_close, ["sh.600000", "sz.000001"],
            {"open": ohlc, "high": ohlc, "low": ohlc, "close": ohlc},
        )
        us_aligned_mat = MockMatrixData(cn_close, ["^IXIC"], {"us_close": aligned_at_close})
        with pytest.raises(ValueError, match="add_matrix"):
            Panel.from_matrix(cn_mat, extra={"us_close": us_aligned_mat})

        # 改用 Panel.add_matrix 接入 + check_lookahead 跨市场防未来闭环
        panel = Panel.from_matrix(cn_mat).add_matrix("us", us_mat, offset="16h")
        assert panel.matrix["us"]["close"].shape == (3, 1)
        assert np.array_equal(panel.matrix["us"]["close"], aligned_at_close, equal_nan=True)
        assert "matrix=['us']" in repr(panel)

        def causal_fn(p: Panel) -> np.ndarray:
            return np.broadcast_to(p.matrix["us"]["close"], p.shape).copy()

        def leaky_fn(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan)
            if p.n_steps > 1:
                out[:-1] = p.matrix["us"]["close"][1:]
            return out

        def mutate_fn(p: Panel) -> np.ndarray:
            p.matrix["us"]["close"][0, 0] = -1.0
            return np.zeros(p.shape)

        res = check_lookahead(causal_fn, panel, sample_steps=2)
        assert res[1, 0] == 100.0
        with pytest.raises(LookaheadBiasError):
            check_lookahead(leaky_fn, panel, sample_steps=2)
        with pytest.raises(ValueError, match="read-only"):
            check_lookahead(mutate_fn, panel, sample_steps=2)

    def test_matrix_container_and_isolation(self):
        from cq.engine import Matrix

        dates = np.array([1704067200000, 1704153600000, 1704240000000], dtype=np.int64)
        syms = ["us.aapl", "us.msft"]
        close = np.array([[100.0, 300.0], [101.0, 305.0], [102.0, 310.0]])
        vol = np.array([[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]])
        mat = Matrix(dates, syms, {"close": close, "volume": vol})

        assert mat.shape == (3, 2)
        assert mat.n_steps == 3 and mat.n_symbols == 2
        assert mat.fields == ["close", "volume"]
        assert mat.get_symbol_idx("us.msft") == 1
        assert mat.get_symbol_idx(0) == 0
        assert mat["close"].shape == (3, 2)
        assert mat[("close",)].shape == (3, 2)
        assert np.array_equal(mat["close", -1], np.array([102.0, 310.0]))
        assert np.array_equal(mat["close", -2:, "us.aapl"], np.array([101.0, 102.0]))
        assert np.array_equal(mat["close", -1, ["us.msft", "us.aapl"]], np.array([310.0, 102.0]))
        assert mat["close", -1, "us.msft"] == 310.0
        assert isinstance(mat["close", -1, "us.msft"], float)
        assert "Matrix: T=3, M=2, fields=['close', 'volume']" in repr(mat)

        # slice(end, start=0) 与 readonly_view()
        sub = mat.slice(3, start=1)
        assert sub.shape == (2, 2)
        assert sub["close", 0, "us.aapl"] == 101.0
        ro = mat.readonly_view()
        assert not ro.dates.flags.writeable
        assert not ro["close"].flags.writeable
        assert not ro["close", -1].flags.writeable
        assert not ro["close", -2:, "us.aapl"].flags.writeable
        assert isinstance(ro.symbols, tuple)
        assert ro.symbols == ("us.aapl", "us.msft")
        with pytest.raises(TypeError):
            ro.arrays["close"] = close  # type: ignore[index]
        with pytest.raises(TypeError):
            ro.symbol_to_idx["x"] = 0  # type: ignore[index]
        # 连续调用 _prefix_readonly_view 共享不可变 _symbols_ro / _ro_symbol_to_idx（O(K) 零 O(M) 拷贝）
        ro1 = mat._prefix_readonly_view(2)
        ro2 = mat._prefix_readonly_view(3)
        assert ro1.symbols is ro2.symbols
        assert ro1.symbol_to_idx is ro2.symbol_to_idx

        # int64 / bool 矩阵直构
        m_typed = Matrix(dates, ["a"], {"flag": np.array([[True], [False], [True]]), "id": np.array([[1], [2], [3]], dtype=np.int64)})
        assert m_typed["flag"].dtype == np.bool_ and m_typed["id"].dtype == np.int64

        # Fail-Fast 校验
        with pytest.raises(ValueError, match="严格升序"):
            Matrix(np.array([dates[1], dates[0], dates[2]]), syms, {"close": close})
        with pytest.raises(ValueError, match="重复"):
            Matrix(dates, ["a", "a"], {"close": close})
        with pytest.raises(ValueError, match="不能为空"):
            Matrix(dates, [], {"close": np.empty((3, 0))})
        with pytest.raises(ValueError, match="非空字符串"):
            Matrix(dates, syms, {"  ": close})
        with pytest.raises(ValueError, match="二维"):
            Matrix(dates, ["only_one"], {"close": np.array([1.0, 2.0, 3.0])})
        with pytest.raises(ValueError, match="非空映射"):
            Matrix(dates, syms, {})
        with pytest.raises(TypeError, match="实数数值或布尔"):
            Matrix(dates, syms, {"s": np.full((3, 2), "a")})
        with pytest.raises(KeyError, match="下标格式"):
            mat[123]  # type: ignore[index]
        with pytest.raises(TypeError, match="str"):
            mat[(123,)]  # type: ignore[index]
        with pytest.raises(KeyError, match="不存在字段"):
            mat["missing"]
        with pytest.raises(KeyError, match="下标格式"):
            mat["close", 0, "us.aapl", 1]  # type: ignore[index]
        with pytest.raises(ValueError, match="非法 Matrix 切片区间"):
            mat.slice(1, start=2)
        with pytest.raises(ValueError, match="非法 Matrix 前缀长度"):
            mat._prefix_readonly_view(0)
        with pytest.raises(TypeError, match="不能直接传入单个 str"):
            Matrix(dates, "us.aapl", {"close": close[:, :1]})

    def test_panel_add_matrix_all_sources_and_errors(self):
        from cq.engine import Matrix

        cn_dates = (
            pl.Series(["2024-03-08 15:00:00", "2024-03-11 15:00:00", "2024-03-12 15:00:00"])
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", time_zone="Asia/Shanghai")
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .to_numpy()
        )
        ohlc = np.full((3, 2), 10.0)
        panel = Panel(cn_dates, ["sh.600000", "sz.000001"], ohlc, ohlc, ohlc, ohlc)

        # 1. MatrixData（多标的 M=3 != N=2 + fields 筛选）— 不可变浅克隆不污染 base
        us_dates = cn_dates - 16 * 3600_000
        us_close = np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]])
        us_vol = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        us_md = MockMatrixData(us_dates, ["AAPL", "MSFT", "NVDA"], {"close": us_close, "volume": us_vol})
        base = panel
        panel = base.add_matrix("us", us_md, offset="16h", fields=["close"])
        assert panel is not base
        assert "us" not in base.matrix
        assert panel.matrix["us"].shape == (3, 3)
        assert panel.matrix["us"].fields == ["close"]
        assert panel.matrix["us"]["close", 1, "NVDA"] == 31.0

        # 分支挂载互不污染
        pre = Matrix(cn_dates, ["A", "B"], {"x": us_close[:, :2], "y": us_vol[:, :2]})
        branch_a = panel.add_matrix("pre", pre, fields=["y"])
        branch_b = panel.add_matrix("gold", np.array([2100.0, 2150.0]), source_dates=cn_dates[:2])
        assert "pre" in branch_a.matrix and "gold" not in branch_a.matrix
        assert "gold" in branch_b.matrix and "pre" not in branch_b.matrix

        # 2. 已对齐 Matrix（直挂 + fields 筛选）
        panel = panel.add_matrix("pre", pre, fields=["y"])
        assert panel.matrix["pre"].fields == ["y"]
        assert panel.matrix["pre"]["y", 0, "B"] == 2.0

        # 3. Polars DataFrame 宽表（无 symbol 列 -> M=1）与 LazyFrame
        fred_df = pl.DataFrame({
            "timestamp": [int(us_dates[0]), int(us_dates[1])],
            "dgs10": [4.1, 4.2],
            "vix": [15.0, 14.0],
            "note": ["a", "b"],  # 非数值列在 fields=None 时自动跳过
        })
        panel = panel.add_matrix("fred", fred_df.lazy(), offset="16h")
        assert panel.matrix["fred"].shape == (3, 1)
        assert panel.matrix["fred"].symbols == ["fred"]
        assert panel.matrix["fred"].fields == ["dgs10", "vix"]
        assert panel.matrix["fred"]["dgs10", 2, "fred"] == 4.2

        # 无 symbol 列允许显式传单元素 symbols
        panel = panel.add_matrix("fred_named", fred_df, offset="16h", fields=["dgs10"], symbols=["US10Y"])
        assert panel.matrix["fred_named"].symbols == ["US10Y"]

        # 4. Polars DataFrame 长表（含 symbol 列，M=2，含 null 与乱序）
        long_df = pl.DataFrame({
            "timestamp": [int(cn_dates[1]), int(cn_dates[0]), int(cn_dates[0])],
            "symbol": ["HK.00700", "HK.00700", "HK.09988"],
            "close": [300.0, 290.0, None],
            "tag": ["t1", "t2", "t3"],
        })
        panel = panel.add_matrix("hk", long_df)
        assert panel.matrix["hk"].shape == (3, 2)
        assert panel.matrix["hk"]["close", 0, "HK.00700"] == 290.0
        assert np.isnan(panel.matrix["hk"]["close", 0, "HK.09988"])
        assert panel.matrix["hk"]["close", 2, "HK.00700"] == 300.0

        # 5. dict[str, ndarray]（1D 自动转 (T,1)）与多列 2D + symbols
        panel = panel.add_matrix("macro_dict", {"cpi": np.array([3.1, 3.2]), "ppi": np.array([[2.0], [2.1]])}, source_dates=cn_dates[:2])
        assert panel.matrix["macro_dict"].shape == (3, 1)
        assert panel.matrix["macro_dict"]["cpi", 2, "macro_dict"] == 3.2
        panel = panel.add_matrix("fx", {"mid": np.array([[7.1, 0.9], [7.2, 0.91]])}, source_dates=cn_dates[:2], symbols=["USDCNY", "EURUSD"])
        assert panel.matrix["fx"].shape == (3, 2)
        assert panel.matrix["fx"]["mid", 1, "EURUSD"] == 0.91

        # 6. 裸 ndarray（1D / 2D）
        panel = panel.add_matrix("gold", np.array([2100.0, 2150.0]), source_dates=cn_dates[:2])
        assert panel.matrix["gold"].shape == (3, 1)
        assert panel.matrix["gold"]["gold", 2, "gold"] == 2150.0
        panel = panel.add_matrix("oil", np.array([[78.0, 82.0]]), source_dates=cn_dates[:1], symbols=["WTI", "BRENT"])
        assert panel.matrix["oil"].shape == (3, 2)

        # Fail-Fast 边界校验
        with pytest.raises(ValueError, match="不支持 offset"):
            panel.add_matrix("bad_pre", pre, offset="1h")
        with pytest.raises(ValueError, match="dates 时间轴与主 Panel 不一致"):
            panel.add_matrix("bad_pre2", Matrix(cn_dates + 1, ["A"], {"x": np.ones((3, 1))}))
        with pytest.raises(ValueError, match="不应额外传 source_dates"):
            panel.add_matrix("bad_md", us_md, source_dates=cn_dates)
        with pytest.raises(ValueError, match="二维"):
            panel.add_matrix("bad_md1d", MockMatrixData(cn_dates, ["A"], {"x": np.ones(3)}))
        with pytest.raises(ValueError, match="重复"):
            panel.add_matrix("dup_long", pl.DataFrame({"timestamp": [int(cn_dates[0]), int(cn_dates[0])], "symbol": ["A", "A"], "v": [1.0, 2.0]}))
        with pytest.raises(ValueError, match="重复时间戳"):
            panel.add_matrix("dup_wide", pl.DataFrame({"timestamp": [int(cn_dates[0]), int(cn_dates[0])], "v": [1.0, 2.0]}))
        with pytest.raises(ValueError, match="请勿再传入 symbols"):
            panel.add_matrix("bad_syms", long_df, symbols=["X", "Y"])
        with pytest.raises(ValueError, match="长度必须为 1"):
            panel.add_matrix("bad_wsyms", fred_df, symbols=["X", "Y"])
        with pytest.raises(ValueError, match="非数值类型"):
            panel.add_matrix("bad_col", fred_df, fields=["note"])
        with pytest.raises(ValueError, match="不包含任何数值列"):
            panel.add_matrix("no_num", pl.DataFrame({"timestamp": [int(cn_dates[0])], "s": ["a"]}))
        with pytest.raises(ValueError, match="必须提供 source_dates"):
            panel.add_matrix("no_sd", np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="必须提供 source_dates"):
            panel.add_matrix("no_sd_d", {"a": np.array([1.0, 2.0])})
        with pytest.raises(ValueError, match="请显式传入 symbols"):
            panel.add_matrix("no_syms_arr", np.ones((2, 2)), source_dates=cn_dates[:2])
        with pytest.raises(ValueError, match="请显式传入 symbols"):
            panel.add_matrix("no_syms_dict", {"a": np.ones((2, 2))}, source_dates=cn_dates[:2])
        with pytest.raises(ValueError, match="列数必须一致"):
            panel.add_matrix("mis_cols", {"a": np.ones((2, 1)), "b": np.ones((2, 2))}, source_dates=cn_dates[:2])
        with pytest.raises(ValueError, match="不支持 fields"):
            panel.add_matrix("arr_fields", np.array([1.0, 2.0]), source_dates=cn_dates[:2], fields=["a"])
        with pytest.raises(ValueError, match="不支持 fields"):
            panel.add_matrix("arr_fields", np.array([1.0, 2.0]), source_dates=cn_dates[:2], fields=["a"])
        with pytest.raises(TypeError, match="实数数值或布尔"):
            panel.add_matrix("cplx_md", MockMatrixData(cn_dates, ["A"], {"x": np.ones((3, 1), dtype=np.complex128)}))
        with pytest.raises(TypeError, match="实数数值或布尔"):
            panel.add_matrix("str_md", MockMatrixData(cn_dates, ["A"], {"x": np.array([["1.0"], ["2.0"], ["3.0"]])}))
        with pytest.raises(ValueError, match="严格升序"):
            panel.add_matrix("unsorted_arr", np.array([1.0, 2.0]), source_dates=np.array([cn_dates[1], cn_dates[0]]))
        with pytest.raises(ValueError, match="长度"):
            panel.add_matrix("len_mis", np.array([1.0, 2.0, 3.0]), source_dates=cn_dates[:2])
        with pytest.raises(ValueError, match="1D 或 2D"):
            panel.add_matrix("nd3_arr", np.ones((2, 1, 1)), source_dates=cn_dates[:2])
        with pytest.raises(ValueError, match="1D 或 2D"):
            panel.add_matrix("nd3_dict", {"a": np.ones((2, 1, 1))}, source_dates=cn_dates[:2])
        with pytest.raises(ValueError, match="不能为空"):
            panel.add_matrix("empty_df", pl.DataFrame({"timestamp": pl.Series([], dtype=pl.Int64), "v": pl.Series([], dtype=pl.Float64)}))
        with pytest.raises(ValueError, match="时间列包含 null"):
            panel.add_matrix("null_ts", pl.DataFrame({"timestamp": [None], "v": [1.0]}))
        with pytest.raises(ValueError, match="'symbol' 列包含 null"):
            panel.add_matrix("null_sym", pl.DataFrame({"timestamp": [int(cn_dates[0])], "symbol": [None], "v": [1.0]}))
        with pytest.raises(ValueError, match="坐标列"):
            panel.add_matrix("coord_field", fred_df, fields=["timestamp"])
        with pytest.raises(ValueError, match="不包含任何字段"):
            panel.add_matrix("empty_dict", {}, source_dates=cn_dates[:1])
        with pytest.raises(KeyError, match="不存在字段"):
            panel.add_matrix("miss_dict", {"a": np.array([1.0])}, source_dates=cn_dates[:1], fields=["b"])
        with pytest.raises(TypeError, match="不能直接传入单个 str"):
            panel.add_matrix("str_fields", {"a": np.array([1.0])}, source_dates=cn_dates[:1], fields="a")  # type: ignore[arg-type]

        # Boolean 列 + Date 列 DataFrame 与覆盖同名槽位 + with_tradable 保留 matrix
        date_bool_df = pl.DataFrame({
            "datetime": ["2024-03-08", "2024-03-11"],
            "flag": [True, False],
        })
        panel = panel.add_matrix("flags", date_bool_df)
        assert panel.matrix["flags"]["flag", 0, "flags"] == 1.0
        assert panel.matrix["flags"]["flag", 1, "flags"] == 0.0
        panel = panel.add_matrix("gold", np.array([2200.0, 2250.0]), source_dates=cn_dates[:2])
        assert panel.matrix["gold"]["gold", 2, "gold"] == 2250.0
        p_trad = panel.with_tradable(can_buy=np.ones(panel.shape, dtype=np.bool_))
        assert "gold" in p_trad.matrix and p_trad.matrix["gold"] is panel.matrix["gold"]
        # slice(end, *, start=1) 同步对齐 matrix；禁止位置传 start
        p_mid = panel.slice(3, start=1)
        assert p_mid.matrix["us"].shape == (2, 3)
        assert np.array_equal(p_mid.matrix["us"].dates, cn_dates[1:3])
        with pytest.raises(TypeError):
            panel.slice(1, 3)  # type: ignore[misc]
        with pytest.raises(TypeError, match="不支持的数据源类型"):
            panel.add_matrix("bad_type", 123)
        with pytest.raises(TypeError, match="Panel\\(\\.\\.\\., matrix=\\.\\.\\.\\) 仅接受已对齐的 Matrix"):
            Panel(cn_dates, ["sh.600000"], ohlc[:, :1], ohlc[:, :1], ohlc[:, :1], ohlc[:, :1], matrix={"x": us_md})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="Panel\\(\\.\\.\\., events=\\.\\.\\.\\) 仅接受已对齐的 EventTable"):
            Panel(cn_dates, ["sh.600000"], ohlc[:, :1], ohlc[:, :1], ohlc[:, :1], ohlc[:, :1], events={"x": date_bool_df})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="Panel\\(\\.\\.\\., fields=\\.\\.\\.\\) 仅接受已对齐的 FieldTable"):
            Panel(cn_dates, ["sh.600000"], ohlc[:, :1], ohlc[:, :1], ohlc[:, :1], ohlc[:, :1], fields={"x": date_bool_df})  # type: ignore[dict-item]

        # 只读视图调用 add_* 返回新 Panel，不修改原只读视图
        ro = panel.readonly_view()
        ro_next = ro.add_matrix("extra_m", pre)
        assert ro_next is not ro and "extra_m" not in ro.matrix and "extra_m" in ro_next.matrix

        # add_field 不可变链式挂载与校验
        ind_df = pl.DataFrame({"symbol": ["sh.600000", "sz.000001"], "industry": ["银行", "银行"]})
        p_ind = panel.add_field("industry", ind_df)
        assert p_ind is not panel and "industry" not in panel.fields
        assert p_ind.fields["industry"].query(symbol="sh.600000")["industry"].to_list() == ["银行"]
        bad_ft = FieldTable.from_df(ind_df, ["other"])
        with pytest.raises(ValueError, match="标的列表与 Panel 不一致"):
            panel.add_field("bad_ind", bad_ft)

    def test_context_matrix_readonly_prefix_isolation(self):
        from cq.engine import BacktestConfig, BarContext, SignalContext, backtest, generate_signal

        dates = np.arange(6, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        ohlc = np.full((6, 2), 10.0)
        us_close = np.arange(12, dtype=np.float64).reshape(6, 2) + 100.0
        panel = Panel(dates, ["s0", "s1"], ohlc, ohlc, ohlc, ohlc).add_matrix(
            "us", {"close": us_close}, source_dates=dates, symbols=["AAPL", "MSFT"],
        )

        # SignalContext.matrix["us"] 严格只暴露 [:step+1] 只读视图，并支持完整 Mapping 协议
        def sig_fn(ctx: SignalContext) -> np.ndarray:
            assert "us" in ctx.matrix and len(ctx.matrix) == 1 and list(ctx.matrix) == ["us"]
            m = ctx.matrix["us"]
            assert m.shape == (ctx.step + 1, 2)
            assert not m["close"].flags.writeable
            assert not m["close", -1].flags.writeable
            with pytest.raises(TypeError):
                m.arrays["close"] = us_close[: ctx.step + 1]  # type: ignore[index]
            with pytest.raises(ValueError):
                m["close"][0, 0] = -999.0
            with pytest.raises(KeyError, match="Panel.matrix"):
                _ = ctx.matrix["missing"]
            return np.full(ctx.n_symbols, m["close", -1, "MSFT"])

        sig = generate_signal(sig_fn, panel)
        assert np.array_equal(sig[:, 0], us_close[:, 1])

        # BarContext.matrix["us"] 同样严格只读且截断至 [:step+1]
        seen_shapes = []

        def on_bar(ctx: BarContext) -> None:
            m = ctx.matrix["us"]
            seen_shapes.append(m.shape)
            assert not m["close"].flags.writeable
            assert m["close", -1, "AAPL"] == us_close[ctx.step, 0]

        backtest.strategy(
            on_bar,
            panel,
            config=EngineConfig(backtest=BacktestConfig(initial_cash=100_000.0)),
        )
        assert seen_shapes == [(t + 1, 2) for t in range(6)]
