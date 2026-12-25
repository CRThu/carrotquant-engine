"""
辅助模态表容器单元测试：EventTable 与 FieldTable (tests/unit/test_tables.py)
"""

import numpy as np
import polars as pl
import pytest

from cq.engine.panel import Panel
from cq.engine.tables import EventTable, FieldTable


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


class TestEventTableAndFieldTable:
    """EventTable 1:N 离散事件与 FieldTable 静态属性表完整闭环测试"""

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

        panel = Panel(dates, symbols, o, h, l, c).add_event(
            "lhb", ev_df, align_by="day", tz="UTC", filter_symbols=True,
        )
        ev = panel.events["lhb"]

        assert ev.total_events == 4
        assert "EventTable: T=4, N=2, events=4" in repr(ev)
        # 默认 filter_symbols=False 保留跨市场/池外标的，且不污染主标的池 to_matrix/to_mask
        panel_all = Panel(dates, symbols, o, h, l, c).add_event("lhb", ev_df, align_by="day", tz="UTC")
        assert panel_all.events["lhb"].total_events == 5
        assert panel_all.events["lhb"].at_symbol(1, "sz.999999")[0]["net_amount"] == 888.0
        assert panel_all.events["lhb"].to_matrix("net_amount", agg="sum").shape == (4, 2)
        assert panel_all.events["lhb"].to_mask().shape == (4, 2)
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

        # 默认 align_by="exact" 精确毫秒匹配（默认保留池外标的；传 filter_symbols=True 过滤）
        p_exact = Panel(dates, symbols, o, h, l, c).add_event("lhb", ev_df)
        assert p_exact.events["lhb"].total_events == 2
        p_exact_filtered = Panel(dates, symbols, o, h, l, c).add_event(
            "lhb", ev_df, filter_symbols=True,
        )
        assert p_exact_filtered.events["lhb"].total_events == 1
        assert p_exact_filtered.events["lhb"].at_symbol(2, "sh.600001")[0]["net_amount"] == -50.0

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

        panel = Panel(dates, symbols, p_arr, p_arr, p_arr, p_arr).add_event(
            "lhb", ev_df, align_by="day", tz="Asia/Shanghai",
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

        # 空表同样必须校验 tz 与 offset（含负 offset 告警）
        with pytest.raises(ValueError, match="无效的 IANA 时区"):
            EventTable.from_df(pl.DataFrame(), dates, symbols, tz="Mars/Phobos")
        with pytest.warns(UserWarning, match="负 offset") as rec_empty:
            EventTable.from_df(pl.DataFrame(), dates, symbols, offset="-1h")
        assert len(rec_empty) == 1
        assert "_align_asof" not in str(rec_empty[0].message)
        assert rec_empty[0].filename == __file__

        # panel.add_event 负 offset 告警覆盖 exact / day / asof 且指向调用方
        p_base = Panel(dates, symbols, o, h, l, c)
        ev_one = pl.DataFrame({"timestamp": [int(dates[1])], "symbol": ["sh.600000"], "val": [1.0]})
        for mode in ("exact", "day", "asof"):
            with pytest.warns(UserWarning, match="负 offset") as rec_ev:
                p_base.add_event("e", ev_one, align_by=mode, offset="-1h")
            assert len(rec_ev) == 1
            assert rec_ev[0].filename == __file__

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
        assert ev.at(-3) == ev.at(0)
        assert ev.at_symbol(-3, "sh.600000") == ev.at_symbol(0, "sh.600000")
        with pytest.raises(IndexError, match="超出 EventTable"):
            ev.at(5)
        with pytest.raises(IndexError, match="超出 EventTable"):
            ev.at(-4)
        with pytest.raises(TypeError, match="整数"):
            ev.at(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="非法事件切片区间"):
            ev.slice(2, start=2)
        with pytest.raises(TypeError):
            ev.slice(1, 2)  # type: ignore[misc]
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

        panel = Panel(dates, symbols, o, h, l, c).add_field("concept", df_concept)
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

    def test_event_table_asof_offset_and_cross_market_events(self):
        # A 股 1d 收盘 15:00 (+08:00)
        cn_dates = (
            pl.Series(["2024-03-08 15:00:00", "2024-03-11 15:00:00", "2024-03-12 15:00:00"])
            .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ms", time_zone="Asia/Shanghai")
            .dt.convert_time_zone("UTC")
            .cast(pl.Int64)
            .to_numpy()
        )
        # 龙虎榜记在 03-08 15:00，加 +3h 偏移（18:00 盘后公布）-> asof 自动顺延到 03-11 (step=1)
        # 美股宏观事件发生在 03-11 20:30 (+08:00) -> 落在 03-12 (step=2)，且跨市场 symbol 不被过滤
        ev_df = pl.DataFrame({
            "timestamp": [int(cn_dates[0]), int(cn_dates[1]) + 5 * 3600_000 + 1800_000],
            "symbol": ["sh.600000", "MACRO.US_CPI"],
            "val": [100.0, 3.2],
        })
        ohlc = np.full((3, 1), 10.0)
        panel = Panel(cn_dates, ["sh.600000"], ohlc, ohlc, ohlc, ohlc).add_event(
            "ev",
            ev_df,
            align_by="asof",
            tz="Asia/Shanghai",
            offset="3h",
        )
        ev = panel.events["ev"]
        assert ev.total_events == 2
        assert ev.at(0) == {}
        assert ev.at_symbol(1, "sh.600000")[0]["val"] == 100.0
        # MACRO.US_CPI (+3h -> 23:30) 顺延至 step=2，且 to_matrix 只投影主标的池不报错
        assert ev.at_symbol(2, "MACRO.US_CPI")[0]["val"] == 3.2
        mat = ev.to_matrix("val", agg="sum")
        assert mat.shape == (3, 1) and mat[1, 0] == 100.0 and np.isnan(mat[2, 0])

        # 已对齐 EventTable 传入冲突参数 Fail-Fast
        with pytest.raises(ValueError, match="不支持 align_by / offset"):
            panel.add_event("ev2", ev, offset="1h")

        # Panel.slice(2) 截断时 step=2 的跨市场事件同步被隔离
        sub = panel.slice(2)
        assert sub.events["ev"].total_events == 1
        assert sub.events["ev"].query(symbol="MACRO.US_CPI").is_empty()

        # 早于 dates[0] 的事件挂到 step=0；晚于 dates[-1] 的事件被丢弃；offset 逆转时序时 first/last 遵循有效时刻
        ev_edge = pl.DataFrame({
            "timestamp": [int(cn_dates[0]) - 86_400_000, int(cn_dates[0]) + 1000, int(cn_dates[0]) + 2000, int(cn_dates[2]) + 86_400_000],
            "symbol": ["sh.600000", "sh.600000", "sh.600000", "sh.600000"],
            "val": [1.0, 20.0, 10.0, 999.0],
        })
        p_edge = Panel(cn_dates, ["sh.600000"], ohlc, ohlc, ohlc, ohlc).add_event("e", ev_edge, align_by="asof")
        assert p_edge.events["e"].total_events == 3
        assert len(p_edge.events["e"].at_symbol(0, "sh.600000")) == 1
        assert p_edge.events["e"].to_matrix("val", agg="first")[1, 0] == 20.0
        assert p_edge.events["e"].to_matrix("val", agg="last")[1, 0] == 10.0

        # filter_symbols=True 过滤后为空表
        p_empty_ev = Panel(cn_dates, ["sh.600000"], ohlc, ohlc, ohlc, ohlc).add_event(
            "empty_ev",
            pl.DataFrame({"timestamp": [int(cn_dates[0])], "symbol": ["OTHER"], "val": [1.0]}),
            align_by="asof",
            filter_symbols=True,
        )
        assert p_empty_ev.events["empty_ev"].total_events == 0

        # 已对齐 EventTable 传小写 tz="utc" 不误报冲突，且返回新 Panel 不污染原对象
        p_lower = panel.add_event("ev_utc_lower", ev, tz="utc")
        assert "ev_utc_lower" in p_lower.events and "ev_utc_lower" not in panel.events
