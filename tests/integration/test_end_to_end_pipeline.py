"""
端到端全链路集成测试 (tests/integration/test_end_to_end_pipeline.py)

纯内存构造、零外部磁盘依赖，串通完整研究闭环：
Panel.from_matrix (raw/adj/benchmark/extra/events/fields)
  -> infer_limit_masks (分板块 + 历史 ST 动态幅度表 + +inf 无限制)
  -> 向量化信号 (check_lookahead + analyze_signal[continuous])
  -> 状态机信号 (generate_signal + analyze_signal[discrete])
  -> 双路线回测对拍 (backtest_weights vs backtest_strategy + order_target_weights)
  -> 绩效归因 (analyze_backtest + JSON 安全)
  -> 双受众报表 (backtest_to_markdown / backtest_to_html / signal_to_html 离线落盘)
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List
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

    panel = cqe.Panel.from_matrix(
        raw=m_raw,
        adj_factors=adj_factor,
        benchmark=m_bench,
        extra={"pe": pe, "is_st": is_st},
        events={"lhb": ev_df},
        fields={"info": fld_df},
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

    sig_cont_vec = cqe.analyze_signal(
        score_vec, panel, mode="continuous", horizons=(1, 5, 10), quantiles=3, entry=matching_mode
    )
    sig_cont_loop = cqe.analyze_signal(
        score_loop, panel, mode="continuous", horizons=(1, 5, 10), quantiles=3, entry=matching_mode
    )
    assert sig_cont_vec.mode == "continuous"
    assert sig_cont_vec.to_dict() == sig_cont_loop.to_dict()
    assert json.loads(json.dumps(sig_cont_vec.to_dict()))["mode"] == "continuous"
    assert "## Signal Analysis (continuous)" in sig_cont_vec.to_markdown()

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
            non_bank = ~ctx.field("info").mask("industry", "银行")
            hit = (ctx.adj_close[-1] > prev_high) & (non_bank | (ctx["pe", -1] < 30.0))
            out[hit] = 1.0
        return out

    disc_vec = cqe.check_lookahead(breakout_vec_fn, panel, sample_steps=4)
    disc_loop = cqe.generate_signal(breakout_loop_fn, panel, default_value=0.0)
    np.testing.assert_array_equal(disc_loop, disc_vec)
    sig_disc_vec = cqe.analyze_signal(disc_vec, panel, mode="discrete", horizons=(1, 5), entry=matching_mode)
    sig_disc_loop = cqe.analyze_signal(disc_loop, panel, mode="discrete", horizons=(1, 5), entry=matching_mode)
    assert sig_disc_vec.mode == "discrete" and sig_disc_vec.total_triggers > 0
    assert sig_disc_vec.to_dict() == sig_disc_loop.to_dict()

    # 3. 回测三写法全链路对拍：backtest_weights vs order_target_weights vs 逐股 order_target_percent
    weights = cqe.top_k_weights(score_vec, k=3, rebalance_every=5)
    cfg = cqe.BacktestConfig(initial_cash=1_000_000.0, matching_mode=matching_mode, tz="Asia/Shanghai")
    bt_w = cqe.backtest_weights(weights, panel, config=cfg)
    bt_s_batch = cqe.backtest_strategy(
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

    bt_s_single = cqe.backtest_strategy(_per_symbol_strat, panel, config=cfg)

    for bt_s in (bt_s_batch, bt_s_single):
        np.testing.assert_allclose(bt_s.equity_curve, bt_w.equity_curve, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(bt_s.cash_curve, bt_w.cash_curve, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(bt_s.turnover, bt_w.turnover, rtol=0.0, atol=1e-12)
        assert bt_s.positions_history is not None and bt_w.positions_history is not None
        np.testing.assert_allclose(bt_s.positions_history, bt_w.positions_history, rtol=0.0, atol=1e-12)
        assert bt_s.total_fees == pytest.approx(bt_w.total_fees, rel=0.0, abs=1e-9)
        assert bt_s.n_trades == bt_w.n_trades and bt_s.n_trades > 0
        assert bt_s.trades.equals(bt_w.trades)

    # 4. 绩效归因双路线全指标一致（浮点数允许 1e-11 累加舍入误差）+ JSON 序列化 + 跨年分年分月校验
    metrics_w = cqe.analyze_backtest(bt_w)
    metrics_s = cqe.analyze_backtest(bt_s_batch)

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

    _assert_nested_equal(metrics_w.to_dict(), metrics_s.to_dict())
    metrics_json = json.loads(json.dumps(metrics_w.to_dict()))
    assert metrics_json["benchmark"]["benchmark_return"] is not None
    assert len(metrics_w.yearly_returns) >= 2
    assert len(metrics_w.monthly_returns) >= 3

    # 5. 双受众报表（Markdown + 零外部 CDN 离线单文件 HTML）
    md = cqe.backtest_to_markdown(bt_w, metrics_w, title="E2E Pipeline")
    assert "## E2E Pipeline" in md and "基准归因" in md

    bt_html_path = tmp_path / f"e2e_backtest_{matching_mode}.html"
    sig_html_path = tmp_path / f"e2e_signal_{matching_mode}.html"
    bt_html = cqe.backtest_to_html(bt_w, metrics_w, path=bt_html_path, title="E2E Pipeline")
    sig_html = cqe.signal_to_html(sig_cont_vec, path=sig_html_path, title="E2E Momentum")

    assert bt_html_path.exists() and "<svg" in bt_html and "<script" not in bt_html and "<link" not in bt_html
    assert sig_html_path.exists() and "<svg" in sig_html and "<script" not in sig_html and "<link" not in sig_html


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
    cfg = cqe.BacktestConfig(
        initial_cash=100_000.0,
        matching_mode="open",
        commission_rate=0.0,
        min_commission=0.0,
        stamp_duty_rate=0.0,
        slippage=0.0,
        lot_size=1,
        enable_t1=False,
    )

    res_ref = cqe.backtest_weights(weights, p_ndarray, config=cfg)
    m_ref = cqe.analyze_backtest(res_ref).to_dict()
    for p_other in (p_sparse, p_af, p_preclose):
        np.testing.assert_allclose(p_other.adj_close, p_ndarray.adj_close, equal_nan=True)
        np.testing.assert_allclose(p_other.ffill_close, p_ndarray.ffill_close, equal_nan=True)
        res_other = cqe.backtest_weights(weights, p_other, config=cfg)
        np.testing.assert_allclose(res_other.equity_curve, res_ref.equity_curve, rtol=0.0, atol=1e-9)
        assert res_other.trades.equals(res_ref.trades)
        assert cqe.analyze_backtest(res_other).to_dict() == m_ref

    # 物理守恒：拆股除权世界 vs 未拆股等价世界，净值曲线与已实现盈亏完全一致
    res_unsplit = cqe.backtest_weights(weights, p_unsplit, config=cfg)
    np.testing.assert_allclose(res_ref.equity_curve, res_unsplit.equity_curve, rtol=0.0, atol=1e-9)
    m_unsplit = cqe.analyze_backtest(res_unsplit)
    assert cqe.analyze_backtest(res_ref).total_realized_pnl == pytest.approx(
        m_unsplit.total_realized_pnl, abs=1e-9
    )
