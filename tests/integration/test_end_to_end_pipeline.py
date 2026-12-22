"""
端到端全链路集成测试 (tests/integration/test_end_to_end_pipeline.py)

纯内存构造、零外部磁盘依赖，串通完整研究闭环：
Panel.from_matrix (raw/adj/benchmark/extra/events/fields)
  -> infer_limit_masks (分板块 + 历史 ST 动态幅度表 + +inf 无限制)
  -> 向量化因子 (check_lookahead + cqe.factor.run)
  -> 状态机触发 (generate_signal + cqe.trigger.run)
  -> 双路线回测对拍 (cqe.backtest.weights vs cqe.backtest.strategy + order_target_weights)
  -> 绩效归因 (bt.metrics / bt.analyze + JSON 安全)
  -> 双受众报表 (to_markdown / export 离线落盘)
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import types
from typing import Any, Dict, List
import numpy as np
import polars as pl
import pytest

import cq.engine as cqe


@dataclass
class _MockMatrixData:
    """遵循 cq.data.MatrixData 鸭子类型协议的轻量内存对象"""

    dates: np.ndarray
    symbols: List[str]
    arrays: Dict[str, np.ndarray]


def _build_full_pipeline_panel(n_steps: int = 90, seed: int = 2026) -> cqe.Panel:
    rng = np.random.default_rng(seed)
    day_ms = 86_400_000
    # 跨年区间（覆盖 2023-11 ~ 2024-02），验证分年/分月收益表
    start_ms = 1_699_920_000_000  # 2023-11-14 UTC
    dates = start_ms + np.arange(n_steps, dtype=np.int64) * day_ms
    symbols = ["sh.600000", "sh.600001", "sz.000001", "sz.300001", "sh.688001", "bj.830001"]
    n_symbols = len(symbols)

    rets = rng.normal(0.001, 0.018, size=(n_steps, n_symbols))
    raw_close = 12.0 * np.cumprod(1.0 + rets, axis=0)
    raw_open = raw_close * (1.0 + rng.normal(0.0, 0.004, size=(n_steps, n_symbols)))
    raw_high = np.maximum(raw_open, raw_close) * 1.015
    raw_low = np.minimum(raw_open, raw_close) * 0.985
    volume = rng.uniform(400_000.0, 2_500_000.0, size=(n_steps, n_symbols))

    # 模拟除权因子（后复权价）
    adj_factor = np.ones((n_steps, n_symbols), dtype=np.float64)
    adj_factor[30:, 0] = 1.25

    # 注入 1 日一字涨停（主板 sh.600000 在 t=25）与 1 日停牌（sz.000001 在 t=40）
    raw_close[25, 0] = raw_close[24, 0] * 1.10
    raw_open[25, 0] = raw_close[25, 0]
    raw_high[25, 0] = raw_close[25, 0]
    raw_low[25, 0] = raw_close[25, 0]

    raw_open[40, 2] = np.nan
    raw_high[40, 2] = np.nan
    raw_low[40, 2] = np.nan
    raw_close[40, 2] = np.nan
    volume[40, 2] = 0.0

    m_raw = _MockMatrixData(
        dates=dates,
        symbols=symbols,
        arrays={
            "open": raw_open,
            "high": raw_high,
            "low": raw_low,
            "close": raw_close,
            "volume": volume,
        },
    )
    bench_close = (3000.0 * np.cumprod(1.0 + np.nanmean(rets, axis=1))).reshape(-1, 1)
    m_bench = _MockMatrixData(dates=dates, symbols=["sh.000300"], arrays={"close": bench_close})

    pe = rng.uniform(8.0, 32.0, size=(n_steps, n_symbols))
    is_st = np.zeros((n_steps, n_symbols), dtype=np.float64)
    is_st[45:, 1] = 1.0  # sh.600001 在后半段戴帽 ST

    ev_df = pl.DataFrame({
        "timestamp": [int(dates[15]), int(dates[35]), int(dates[60])],
        "symbol": ["sh.600000", "sz.300001", "sh.688001"],
        "net_buy": [2.0e7, 1.5e7, -8.0e6],
    })
    fld_df = pl.DataFrame({
        "symbol": symbols,
        "industry": ["银行", "银行", "银行", "科技", "科技", "制造"],
    })

    panel = (
        cqe.Panel.from_matrix(
            raw=m_raw,
            adj_factors=adj_factor,
            benchmark=m_bench,
            extra={"pe": pe, "is_st": is_st},
        )
        .add_event("lhb", ev_df)
        .add_field("info", fld_df)
    )

    # 动态幅度表：主板 10% / 主板 ST 5% / 双创 20% / 北交所 30% / 新股前 3 日无限制
    limit_mat = np.full(panel.shape, 0.098, dtype=np.float64)
    is_20 = np.array([s.startswith(("sh.688", "sz.300")) for s in panel.symbols])
    is_30 = np.array([s.startswith("bj.") for s in panel.symbols])
    limit_mat[:, is_20] = 0.198
    limit_mat[:, is_30] = 0.298
    limit_mat[(panel["is_st"] > 0) & (~is_20) & (~is_30)] = 0.048
    limit_mat[:3, 5] = np.inf

    can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=limit_mat)
    assert not can_buy[25, 0] and can_sell[25, 0]  # 一字涨停：不可买、可卖
    assert not can_buy[40, 2] and not can_sell[40, 2]  # 停牌：均不可交易
    return panel.with_tradable(can_buy=can_buy, can_sell=can_sell)


@pytest.mark.parametrize("matching_mode", ["open", "close"])
def test_full_research_pipeline_end_to_end(tmp_path: Path, matching_mode: str):
    panel = _build_full_pipeline_panel()

    # 1. 连续信号双路线对拍：向量化 (check_lookahead) vs 循环 (generate_signal)
    def momentum_5d(p: cqe.Panel) -> np.ndarray:
        out = np.full(p.shape, np.nan, dtype=np.float64)
        if p.n_steps > 5:
            out[5:] = p.adj_close[5:] / p.adj_close[:-5] - 1.0
        return out

    def momentum_5d_loop(ctx: cqe.SignalContext) -> np.ndarray:
        if ctx.step < 5:
            return np.full(ctx.n_symbols, np.nan, dtype=np.float64)
        return ctx.adj_close[-1] / ctx.adj_close[-6] - 1.0

    score_vec = cqe.check_lookahead(momentum_5d, panel, sample_steps=5)
    score_loop = cqe.generate_signal(momentum_5d_loop, panel, default_value=np.nan)
    np.testing.assert_allclose(score_loop, score_vec, rtol=0.0, atol=1e-12, equal_nan=True)

    mm_cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode=matching_mode))
    fac_vec_run = cqe.factor.run(
        score_vec, panel, config=mm_cfg, horizons=(1, 5, 10), quantiles=3
    )
    fac_loop_run = cqe.factor.run(
        score_loop, panel, config=mm_cfg, horizons=(1, 5, 10), quantiles=3
    )
    fac_vec = fac_vec_run.result
    assert isinstance(fac_vec_run, cqe.FactorRun) and isinstance(fac_vec, cqe.FactorResult)
    assert fac_vec.to_dict() == fac_loop_run.result.to_dict()
    assert json.loads(json.dumps(fac_vec.to_dict()))["quantiles"] == 3
    assert "## Factor Analysis Report" in fac_vec_run.to_markdown()

    # 2. 离散信号双路线对拍（向量化 vs generate_signal）+ 状态机冷却信号评估
    def breakout_vec_fn(p: cqe.Panel) -> np.ndarray:
        out = np.zeros(p.shape, dtype=np.float64)
        non_bank = ~p.fields["info"].mask("industry", "银行")
        for t in range(5, p.n_steps):
            prev_high = np.nanmax(p.adj_high[t - 5 : t], axis=0)
            hit = (p.adj_close[t] > prev_high) & (non_bank | (p["pe"][t] < 30.0))
            out[t, hit] = 1.0
        return out

    def breakout_loop_fn(ctx: cqe.SignalContext) -> np.ndarray:
        out = np.zeros(ctx.n_symbols, dtype=np.float64)
        if ctx.step >= 5:
            prev_high = np.nanmax(ctx.adj_high[-6:-1], axis=0)
            non_bank = ~ctx.fields["info"].mask("industry", "银行")
            hit = (ctx.adj_close[-1] > prev_high) & (non_bank | (ctx["pe", -1] < 30.0))
            out[hit] = 1.0
        return out

    disc_vec = cqe.check_lookahead(breakout_vec_fn, panel, sample_steps=4)
    disc_loop = cqe.generate_signal(breakout_loop_fn, panel, default_value=0.0)
    np.testing.assert_array_equal(disc_loop, disc_vec)
    trig_vec_run = cqe.trigger.run(disc_vec, panel, config=mm_cfg, horizons=(1, 5))
    trig_loop_run = cqe.trigger.run(disc_loop, panel, config=mm_cfg, horizons=(1, 5))
    trig_vec = trig_vec_run.result
    assert isinstance(trig_vec_run, cqe.TriggerRun) and isinstance(trig_vec, cqe.TriggerResult)
    assert trig_vec.total_triggers > 0
    assert trig_vec.to_dict() == trig_loop_run.result.to_dict()

    # 3. 回测三写法全链路对拍：cqe.backtest.weights vs order_target_weights vs 逐股 order_target_percent
    weights = cqe.backtest.top_k_weights(score_vec, k=3, rebalance_every=5)
    cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(
            initial_cash=1_000_000.0, matching_mode=matching_mode, tz="Asia/Shanghai"
        )
    )
    bt_w_run = cqe.backtest.weights(weights, panel, config=cfg)
    bt_s_batch_run = cqe.backtest.strategy(
        lambda ctx: ctx.order_target_weights(weights[ctx.step]),
        panel,
        config=cfg,
    )

    def _per_symbol_strat(ctx: cqe.BarContext) -> None:
        row = weights[ctx.step]
        if not np.any(np.isfinite(row)):
            return
        for i in range(ctx.n_symbols - 1, -1, -1):
            if np.isfinite(row[i]):
                ctx.order_target_percent(ctx.symbols[i], float(row[i]))

    bt_s_single_run = cqe.backtest.strategy(_per_symbol_strat, panel, config=cfg)
    bt_w = bt_w_run.result
    assert isinstance(bt_w_run, cqe.BacktestRun) and isinstance(bt_w, cqe.BacktestResult)

    for bt_s_run in (bt_s_batch_run, bt_s_single_run):
        bt_s = bt_s_run.result
        np.testing.assert_allclose(bt_s.equity_curve, bt_w.equity_curve, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(bt_s.cash_curve, bt_w.cash_curve, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(bt_s.turnover, bt_w.turnover, rtol=0.0, atol=1e-12)
        assert bt_s.positions_history is not None and bt_w.positions_history is not None
        np.testing.assert_allclose(bt_s.positions_history, bt_w.positions_history, rtol=0.0, atol=1e-12)
        assert bt_s.total_fees == pytest.approx(bt_w.total_fees, rel=0.0, abs=1e-9)
        assert bt_s.n_trades == bt_w.n_trades and bt_s.n_trades > 0
        assert bt_s.trades.equals(bt_w.trades)

    # 4. 绩效归因双路线全指标一致（浮点数允许 1e-11 累加舍入误差）+ JSON 序列化 + 跨年分年分月校验
    metrics_w = bt_w_run.metrics
    metrics_s = bt_s_batch_run.metrics

    def _assert_nested_equal(a, b):
        assert type(a) is type(b)
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k in a:
                _assert_nested_equal(a[k], b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                _assert_nested_equal(x, y)
        elif isinstance(a, float):
            assert a == pytest.approx(b, rel=0.0, abs=1e-11)
        else:
            assert a == b

    d_w = metrics_w.to_dict()
    d_s = metrics_s.to_dict()
    assert d_w["config"]["route"] == "weights"
    assert d_s["config"]["route"] == "strategy"
    d_w_cmp = {k: v for k, v in d_w.items() if k != "config"}
    d_s_cmp = {k: v for k, v in d_s.items() if k != "config"}
    _assert_nested_equal(d_w_cmp, d_s_cmp)

    metrics_json = json.loads(json.dumps(d_w, allow_nan=False))
    assert metrics_json["benchmark"]["benchmark_return"] is not None
    assert len(metrics_w.yearly_returns) >= 2
    assert len(metrics_w.monthly_returns) >= 3
    assert metrics_w.round_trips.height == metrics_w.n_closed_trades
    assert metrics_w.total_realized_pnl + metrics_w.unrealized_pnl == pytest.approx(
        metrics_w.final_equity - metrics_w.initial_cash, abs=1e-6
    )

    # 5. 双受众报表 + JSON/CSV Bundle 归档 + EngineConfig YAML 复现一致净值
    md = bt_w_run.to_markdown(title="E2E Pipeline")
    assert "## E2E Pipeline" in md and "基准归因" in md

    csv_r_cfg = cqe.EngineConfig(report=cqe.ReportConfig(data_format="csv"))
    json_r_cfg = cqe.EngineConfig(report=cqe.ReportConfig(data_format="json"))
    bt_bundle = bt_w_run.export(
        tmp_path / f"bt_bundle_{matching_mode}", config=csv_r_cfg, title="E2E Pipeline"
    )
    assert set(bt_bundle.keys()) == {
        "markdown",
        "json",
        "html",
        "equity",
        "trades",
        "round_trips",
        "positions",
    }
    for p in bt_bundle.values():
        assert p.exists()
    bt_html = bt_bundle["html"].read_text(encoding="utf-8")
    assert "<svg" in bt_html and "<link" not in bt_html and "http://" not in bt_html and "https://" not in bt_html
    bt_json_env = json.loads(bt_bundle["json"].read_text(encoding="utf-8"))
    assert bt_json_env["metadata"]["version"]["schema"] == "1.0"
    assert bt_json_env["metadata"]["type"] == "backtest"
    assert pl.read_csv(bt_bundle["equity"]).height == panel.n_steps
    assert pl.read_csv(bt_bundle["round_trips"]).height == metrics_w.n_closed_trades

    fac_bundle = fac_vec_run.export(
        tmp_path / f"fac_bundle_{matching_mode}", config=csv_r_cfg, title="E2E Factor"
    )
    assert set(fac_bundle.keys()) == {"markdown", "json", "html", "series", "raw_factor"}
    fac_no_raw = fac_vec_run.export(
        tmp_path / f"fac_noraw_{matching_mode}", config=csv_r_cfg, save_raw=False
    )
    assert set(fac_no_raw.keys()) == {"markdown", "json", "html", "series"}
    assert json.loads(fac_bundle["json"].read_text(encoding="utf-8"))["metadata"]["type"] == "factor"

    trig_bundle = trig_vec_run.export(
        tmp_path / f"trig_bundle_{matching_mode}", config=json_r_cfg, title="E2E Trigger"
    )
    assert set(trig_bundle.keys()) == {"markdown", "json", "html", "series", "triggers"}
    for p in trig_bundle.values():
        assert p.exists()
    trig_html = trig_bundle["html"].read_text(encoding="utf-8")
    assert "<svg" in trig_html and "<link" not in trig_html and "http://" not in trig_html and "https://" not in trig_html
    assert json.loads(trig_bundle["json"].read_text(encoding="utf-8"))["metadata"]["type"] == "trigger"
    assert pl.read_json(trig_bundle["triggers"]).height == trig_vec.total_triggers

    # 从 EngineConfig YAML 序列化并重建配置复现完全一致净值
    eng_cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig.from_dict(bt_w.config))
    eng_yaml = tmp_path / f"engine_{matching_mode}.yaml"
    eng_cfg.to_yaml(eng_yaml)
    reloaded = cqe.EngineConfig.from_file(eng_yaml)
    bt_replay = cqe.backtest.weights(weights, panel, config=reloaded).result
    np.testing.assert_allclose(bt_replay.equity_curve, bt_w.equity_curve, rtol=0.0, atol=1e-12)


def test_adjustment_modes_equivalence_and_split_scale_invariance():
    """举一反三：四形态复权输入端到端等价 + 拆股前后净值与盈亏物理守恒"""
    day_ms = 86_400_000
    dates = 1_704_067_200_000 + np.arange(8, dtype=np.int64) * day_ms
    symbols = ["sh.600000", "sz.000001"]

    # 基准未拆股价格轨迹（含第 4 日停牌）
    base_close = np.array(
        [
            [20.0, 10.0],
            [21.0, 10.2],
            [22.0, 10.1],
            [24.0, 10.5],  # t=3 发生 10 送 10 除权
            [np.nan, 10.6],  # t=4 标的 0 停牌
            [25.0, 10.4],
            [26.0, 10.8],
            [27.0, 11.0],
        ],
        dtype=np.float64,
    )
    base_open = base_close.copy()
    factors = np.ones_like(base_close)
    factors[3:, 0] = 2.0
    raw_close = base_close / factors
    raw_open = base_open / factors
    pre_close = np.vstack([raw_close[0:1], raw_close[:-1]])
    pre_close[3, 0] = 11.0  # t=2 收 22.0，10 送 10 除权参考价 11.0
    pre_close[4, 0] = 12.0  # 停牌日数据源填昨收 12.0
    pre_close[5, 0] = 12.0  # 复牌日参考价仍为停牌前 12.0

    # 4 种复权形态构造 Panel
    class _MockAF:
        def __init__(self, syms, mat):
            self.symbols = syms
            self._mat = mat

        def for_dates(self, d):
            return self._mat

    ev_df = pl.DataFrame(
        {"timestamp": [int(dates[3])], "symbol": ["sh.600000"], "back_adj_factor": [2.0]}
    )
    common = dict(dates=dates, symbols=symbols, open=raw_open, high=raw_close, low=raw_open, close=raw_close)
    p_ndarray = cqe.Panel(**common, adj_factors=factors)
    p_sparse = cqe.Panel(**common, adj_factors=ev_df)
    p_af = cqe.Panel(**common, adj_factors=_MockAF(symbols, factors))
    p_preclose = cqe.Panel(**common, pre_close=pre_close, adj_from_pre_close=True)
    # 对照组：未拆股原价 Panel（物理等价世界）
    p_unsplit = cqe.Panel(
        dates=dates, symbols=symbols, open=base_open, high=base_close, low=base_open, close=base_close
    )

    weights = np.full((8, 2), np.nan)
    weights[0] = [0.6, 0.4]
    weights[5] = [0.0, 0.5]
    cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(
            initial_cash=100_000.0,
            matching_mode="open",
            commission_rate=0.0,
            slippage=0.0,
            enable_t1=False,
        )
    )

    run_ref = cqe.backtest.weights(weights, p_ndarray, config=cfg)
    res_ref = run_ref.result
    m_ref = run_ref.metrics.to_dict()
    for p_other in (p_sparse, p_af, p_preclose):
        np.testing.assert_allclose(p_other.adj_close, p_ndarray.adj_close, equal_nan=True)
        np.testing.assert_allclose(p_other.ffill_close, p_ndarray.ffill_close, equal_nan=True)
        run_other = cqe.backtest.weights(weights, p_other, config=cfg)
        res_other = run_other.result
        np.testing.assert_allclose(res_other.equity_curve, res_ref.equity_curve, rtol=0.0, atol=1e-9)
        assert res_other.trades.equals(res_ref.trades)
        assert run_other.metrics.to_dict() == m_ref

    # 物理守恒：拆股除权世界 vs 未拆股等价世界，净值曲线与已实现盈亏完全一致
    run_unsplit = cqe.backtest.weights(weights, p_unsplit, config=cfg)
    np.testing.assert_allclose(res_ref.equity_curve, run_unsplit.result.equity_curve, rtol=0.0, atol=1e-9)
    assert run_ref.metrics.total_realized_pnl == pytest.approx(
        run_unsplit.metrics.total_realized_pnl, abs=1e-9
    )


def test_from_df_events_signals_to_weights_and_parquet_compact_e2e(tmp_path: Path):
    """补全端到端缺口：Panel.from_df(LazyFrame) + EventTable 策略消费 + signals_to_weights + 高级归因 + Parquet + compact 暗色报表"""
    rng = np.random.default_rng(77)
    n_steps = 80
    day_ms = 86_400_000
    start_ms = 1_704_067_200_000  # 2024-01-01 UTC
    dates = start_ms + np.arange(n_steps, dtype=np.int64) * day_ms
    symbols = ["sh.600000", "sz.000001", "sz.300001", "sh.688001"]

    rows = []
    for s_idx, sym in enumerate(symbols):
        px = 10.0 * np.cumprod(1.0 + rng.normal(0.0015, 0.016, size=n_steps))
        for t in range(n_steps):
            c = float(px[t])
            o = float(c * (1.0 + rng.normal(0.0, 0.003)))
            rows.append(
                {
                    "timestamp": int(dates[t]),
                    "symbol": sym,
                    "open": o,
                    "high": max(o, c) * 1.015,
                    "low": min(o, c) * 0.985,
                    "close": c,
                    "volume": float(rng.uniform(500_000.0, 2_000_000.0)),
                }
            )
    kline_lf = pl.DataFrame(rows).lazy()
    bench = 3000.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, size=n_steps))

    # 构造离散事件表，在多个时间步注入正向净买入事件
    ev_rows = [
        {"timestamp": int(dates[t]), "symbol": symbols[t % len(symbols)], "net_buy": 2.5e7}
        for t in range(8, n_steps - 12, 6)
    ]
    ev_df = pl.DataFrame(ev_rows)
    fld_df = pl.DataFrame({"symbol": symbols, "sector": ["金融", "金融", "科技", "科技"]})

    panel = (
        cqe.Panel.from_df(
            kline_lf,
            benchmark=bench,
        )
        .add_event("lhb", ev_df, align_by="day", tz="Asia/Shanghai")
        .add_field("info", fld_df)
    )
    assert panel.shape == (n_steps, len(symbols))

    # 1. EventTable 在 generate_signal 中消费（ctx.events['lhb'] 自动 [:step+1] 截断防未来），产出离散触发信号
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    def event_trigger_fn(ctx: cqe.SignalContext) -> np.ndarray:
        out = np.zeros(ctx.n_symbols, dtype=np.float64)
        hist_tbl = ctx.events["lhb"]
        cur_events = hist_tbl.at(-1)
        assert hist_tbl.df.height >= sum(len(v) for v in cur_events.values())
        for sym, recs in cur_events.items():
            if any(float(r["net_buy"]) > 1.0e7 for r in recs):
                out[sym_to_idx[sym]] = 1.0
        return out

    triggers = cqe.generate_signal(event_trigger_fn, panel, default_value=0.0)
    assert int(np.sum(triggers > 0)) == len(ev_rows)

    sig_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(matching_mode="open", tz="Asia/Shanghai")
    )
    trig_run = cqe.trigger.run(triggers, panel, config=sig_cfg, horizons=(1, 5, 10))
    trig_res = trig_run.result
    assert trig_res.total_triggers > 0

    # 2. signals_to_weights 离散触发 -> 权重 -> 双路线回测严格对拍
    weights = cqe.backtest.signals_to_weights(triggers, max_positions=2)
    bt_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(
            initial_cash=500_000.0, matching_mode="open", tz="Asia/Shanghai"
        ),
        report=cqe.ReportConfig(risk_free_rate=0.02, theme="dark", data_format="parquet"),
    )
    bt_w_run = cqe.backtest.weights(weights, panel, config=bt_cfg)
    bt_w = bt_w_run.result

    seen_event_steps: List[int] = []

    def event_strat(ctx: cqe.BarContext) -> None:
        if ctx.events["lhb"].at(-1):
            seen_event_steps.append(ctx.step)
        ctx.order_target_weights(weights[ctx.step])

    bt_s = cqe.backtest.strategy(event_strat, panel, config=bt_cfg).result
    assert len(seen_event_steps) == len(ev_rows)
    np.testing.assert_allclose(bt_s.equity_curve, bt_w.equity_curve, rtol=0.0, atol=1e-9)
    assert bt_s.trades.equals(bt_w.trades)

    # 3. ReportConfig 全量归因（含 MFE + ExitTiming + Symbol Attribution）
    metrics = bt_w_run.analyze(config=bt_cfg)
    assert metrics.avg_trade_efficiency is not None
    assert metrics.exit_timing is not None
    assert len(metrics.symbol_attribution) > 0
    m_json = json.loads(json.dumps(metrics.to_dict(), allow_nan=False))
    assert m_json["exit_timing"]["n_valid_trades"] > 0

    # 4. Parquet 归档 + factor.export(raw_factor=..., raw_dtype="float32")
    raw_factor = np.full(panel.shape, np.nan, dtype=np.float64)
    raw_factor[5:] = panel.adj_close[5:] / panel.adj_close[:-5] - 1.0
    fac_run = cqe.factor.run(raw_factor, panel, config=sig_cfg, horizons=(1, 5), quantiles=2)

    bt_bundle = bt_w_run.export(
        tmp_path / "bt_pq",
        config=bt_cfg,
        title="Dark BT",
    )
    fac_bundle = fac_run.export(
        tmp_path / "fac_pq",
        config=bt_cfg,
        raw_factor=raw_factor,
        raw_dtype="float32",
        title="Dark Fac",
    )
    trig_bundle = trig_run.export(
        tmp_path / "trig_pq",
        config=bt_cfg,
        title="Dark Trig",
    )

    assert pl.read_parquet(bt_bundle["equity"]).height == n_steps
    assert pl.read_parquet(bt_bundle["round_trips"]).height == metrics.n_closed_trades
    raw_fac_df = pl.read_parquet(fac_bundle["raw_factor"])
    assert raw_fac_df.schema["factor"] == pl.Float32
    assert raw_fac_df.height == int(np.sum(np.isfinite(raw_factor)))
    assert pl.read_parquet(trig_bundle["triggers"]).height == trig_res.total_triggers

    # 5. 三类 dark HTML 校验与 EngineConfig JSON 往返
    for bundle in (bt_bundle, fac_bundle, trig_bundle):
        html = bundle["html"].read_text(encoding="utf-8")
        assert 'class="theme-dark"' in html
        assert "<svg" in html and "http://" not in html and "https://" not in html

    eng_json = tmp_path / "engine.json"
    bt_cfg.to_json(eng_json)
    assert cqe.EngineConfig.from_file(eng_json) == bt_cfg


def test_end_to_end_yaml_multisource_sop(tmp_path: Path, monkeypatch):
    """验证完整 SOP 闭环：3 段 research.yaml -> load_config -> load_panel(cfg) -> Panel.tz 透传 -> export(config=cfg)"""
    out_root = tmp_path / "outputs"
    yaml_path = tmp_path / "research.yaml"
    yaml_path.write_text(
        f"""
data:
  source: qmt
  benchmark:
    table: aindex.kline.1d
    symbol: sh.000300
backtest:
  initial_cash: 500000.0
  start_date: 2024-01-01
  end_date: 2024-03-01
report:
  dir: "{out_root.as_posix()}"
  risk_free_rate: 0.02
""",
        encoding="utf-8",
    )

    rng = np.random.default_rng(7)
    n_steps, n_symbols = 40, 4
    day_ms = 86_400_000
    dates = 1_704_067_200_000 + np.arange(n_steps, dtype=np.int64) * day_ms
    symbols = ["sh.600000", "sz.000001", "sz.300001", "sh.688001"]
    rets = rng.normal(0.001, 0.015, size=(n_steps, n_symbols))
    base_close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    bench_close = (3000.0 * np.cumprod(1.0 + np.mean(rets, axis=1))).reshape(-1, 1)

    class _FakeMR:
        @staticmethod
        def get_timezone(table_id: str, format: str = "auto") -> str:
            return "Asia/Shanghai"

    class _FakeAdjFactors:
        def __init__(self, syms: List[str], mat: np.ndarray):
            self.symbols = syms
            self._mat = mat

        def for_dates(self, target_dates: np.ndarray) -> np.ndarray:
            assert len(target_dates) == self._mat.shape[0]
            return self._mat

    def _matrix(**kwargs: Any) -> _MockMatrixData:
        tid = kwargs["table_id"]
        scale = 1.02 if tid.endswith(".baostock") else 1.0
        if tid.startswith("aindex."):
            return _MockMatrixData(
                dates=dates,
                symbols=list(kwargs["symbols"]),
                arrays={"close": bench_close * scale},
            )
        c = base_close * scale
        return _MockMatrixData(
            dates=dates,
            symbols=symbols,
            arrays={
                "open": c,
                "high": c * 1.01,
                "low": c * 0.99,
                "close": c,
                "volume": np.full_like(c, 1_000_000.0),
                "amount": c * 1_000_000.0,
            },
        )

    def _resolve_modality_table(expected_category: str, **kwargs: Any):
        mkt = kwargs["market"]
        dom = kwargs["domain"]
        freq = kwargs.get("freq")
        src = kwargs.get("source") or "qmt"
        if dom == "adj_factor":
            return _FakeMR(), f"{mkt}.adj_factor.{src}", "parquet"
        return _FakeMR(), f"{mkt}.{dom}.{freq}.raw.{src}", "parquet"

    class _FakeTS:
        matrix = staticmethod(_matrix)

    class _FakeAdjuster:
        @staticmethod
        def load_factors(**kwargs: Any) -> _FakeAdjFactors:
            return _FakeAdjFactors(
                list(kwargs["symbols"]),
                np.ones((n_steps, n_symbols), dtype=np.float64),
            )

    fake_data = types.ModuleType("cq.data")
    fake_data.timeseries = _FakeTS()  # type: ignore[attr-defined]
    fake_data.DataAdjuster = _FakeAdjuster()  # type: ignore[attr-defined]
    fake_query = types.ModuleType("cq.data.service.query")
    fake_query.resolve_modality_table = _resolve_modality_table  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cq.data", fake_data)
    monkeypatch.setitem(sys.modules, "cq.data.service.query", fake_query)
    monkeypatch.setenv(cqe.ENGINE_CONFIG_ENV, str(yaml_path))

    strategy_name = "mom10_demo"

    def mom10(p: cqe.Panel) -> np.ndarray:
        out = np.full(p.shape, np.nan, dtype=np.float64)
        if p.n_steps > 10:
            out[10:] = p.adj_close[10:] / p.adj_close[:-10] - 1.0
        return out

    cfg = cqe.load_config()
    summaries: Dict[str, Dict[str, Any]] = {}
    for src_name in ("qmt", "baostock"):
        panel = cqe.load_panel(
            cfg,
            table="ashare.kline.1d",
            adj_factor="ashare.adj_factor",
            source=src_name,
        )
        assert panel.tz == "Asia/Shanghai"
        can_buy, can_sell = cqe.infer_limit_masks(panel)
        panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

        score = cqe.check_lookahead(mom10, panel, sample_steps=3)
        weights = cqe.backtest.top_k_weights(score, k=2, rebalance_every=5)

        bt = cqe.backtest.weights(
            weights, panel, config=cfg, name=f"{strategy_name}/{src_name}"
        )
        # 默认直写 cfg.report.dir；多源比对时显式指定分源子目录避免互相覆盖（首次 export 自动按 cfg.report 算指标）
        files = bt.export(out_root / src_name, config=cfg)
        assert bt.metrics.tz == "Asia/Shanghai"
        assert files["markdown"].parent == out_root / src_name
        assert files["equity"].suffix == ".parquet"
        payload = json.loads(files["json"].read_text(encoding="utf-8"))
        assert payload["metadata"]["version"]["schema"] == "1.0"
        assert payload["metadata"]["type"] == "backtest"
        assert payload["metadata"]["name"] == f"{strategy_name}/{src_name}"
        assert "mom10_demo/" in files["markdown"].read_text(encoding="utf-8")
        summaries[src_name] = payload["metadata"]

    assert set(summaries.keys()) == {"qmt", "baostock"}
    assert summaries["qmt"]["n_steps"] == n_steps
    assert summaries["baostock"]["n_steps"] == n_steps
    assert pl.read_parquet(out_root / "qmt" / "equity.parquet").height == n_steps
