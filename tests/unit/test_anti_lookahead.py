"""
防未来函数混沌注入与只读隔离测试 (tests/unit/test_anti_lookahead.py)

通过将 t_cut 之后的所有价格、量额、掩码与特征数据替换为极端随机/NaN 混沌值，
验证 backtest_weights 与 backtest_strategy 在 t_cut 及之前的净值、现金、持仓与成交明细
均与原始未扰动面板逐位完全一致。
"""

import numpy as np
import polars as pl
import pytest

import cq.engine as cqe

DAY_MS = 86_400_000


def _build_base_panel(n_steps: int = 30, n_symbols: int = 4, seed: int = 7) -> cqe.Panel:
    rng = np.random.default_rng(seed)
    dates = np.arange(n_steps, dtype=np.int64) * DAY_MS + 1_704_067_200_000
    symbols = [f"s{i}" for i in range(n_symbols)]
    close = 20.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, size=(n_steps, n_symbols)), axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.005, size=(n_steps, n_symbols)))
    high = np.maximum(open_, close) * 1.02
    low = np.minimum(open_, close) * 0.98
    vol = rng.uniform(500_000.0, 2_000_000.0, size=(n_steps, n_symbols))
    feat = rng.standard_normal((n_steps, n_symbols))
    adj_factors = np.ones((n_steps, n_symbols), dtype=np.float64)
    if n_steps > 8:
        adj_factors[8:, 0] = 2.0
    ev_ts = [int(dates[min(5, n_steps - 1)])]
    ev_sym = ["s0"]
    ev_sc = [1.0]
    if n_steps > 20:
        ev_ts.append(int(dates[20]))
        ev_sym.append("s1")
        ev_sc.append(2.0)
    ev = pl.DataFrame({"timestamp": ev_ts, "symbol": ev_sym, "score": ev_sc})
    return (
        cqe.Panel(
            dates=dates,
            symbols=symbols,
            open=open_,
            high=high,
            low=low,
            close=close,
            adj_factors=adj_factors,
            volume=vol,
            extra={"alpha": feat},
        )
        .add_event("ev", ev)
        .add_matrix(
            "us",
            {"close": rng.uniform(100.0, 200.0, size=(n_steps, 2))},
            source_dates=dates,
            symbols=["AAPL", "MSFT"],
        )
    )


def _corrupt_future(panel: cqe.Panel, t_cut: int) -> cqe.Panel:
    """将 t_cut 之后（严格 > t_cut）的全部行情、复权因子、量额、掩码与 extra 注入混沌噪声"""
    open_ = panel.open.copy()
    high_ = panel.high.copy()
    low_ = panel.low.copy()
    close_ = panel.close.copy()
    adj_f = panel.adj_factors.copy() if panel.adj_factors is not None else None
    vol_ = panel.volume.copy() if panel.volume is not None else None
    can_buy = panel.can_buy.copy()
    can_sell = panel.can_sell.copy()
    alpha = panel.extra["alpha"].copy()

    open_[t_cut + 1 :] = 99999.0
    high_[t_cut + 1 :] = 99999.0
    low_[t_cut + 1 :] = 0.01
    close_[t_cut + 1 :] = np.nan
    if adj_f is not None:
        adj_f[t_cut + 1 :] = 99.0
    if vol_ is not None:
        vol_[t_cut + 1 :] = 0.0
    can_buy[t_cut + 1 :] = False
    can_sell[t_cut + 1 :] = False
    alpha[t_cut + 1 :] = -9999.0

    # 同步扰动 t_cut 之后的平行矩阵
    us_close = panel.matrix["us"]["close"].copy()
    us_close[t_cut + 1 :] = -88888.0

    # 同步扰动 t_cut 之后的未来事件表
    ev_chaos = pl.DataFrame({
        "timestamp": [int(panel.dates[min(5, panel.n_steps - 1)]), int(panel.dates[panel.n_steps - 1])],
        "symbol": ["s0", "s0"],
        "score": [1.0, 9999.0],
    })

    return (
        cqe.Panel(
            dates=panel.dates,
            symbols=panel.symbols,
            open=open_,
            high=high_,
            low=low_,
            close=close_,
            adj_factors=adj_f,
            volume=vol_,
            can_buy=can_buy,
            can_sell=can_sell,
            extra={"alpha": alpha},
        )
        .add_event("ev", ev_chaos)
        .add_matrix("us", {"close": us_close}, source_dates=panel.dates, symbols=["AAPL", "MSFT"])
    )


@pytest.mark.parametrize("matching_mode", ["open", "close"])
def test_strategy_chaos_anti_lookahead(matching_mode: str):
    panel = _build_base_panel()
    t_cut = 14
    chaos_panel = _corrupt_future(panel, t_cut)

    def strat(ctx: cqe.BarContext) -> None:
        # 使用历史均值 + extra + matrix + event 驱动调仓
        if ctx.step < 3:
            return
        hist = ctx.adj_close[-3:]
        mom = hist[-1] / hist[0] - 1.0
        alpha = ctx["alpha", -1]
        us_bias = 0.001 * float(np.mean(ctx.matrix["us"]["close", -1]))
        score = mom + 0.1 * alpha + us_bias
        best = int(np.argmax(score))
        for i in range(ctx.n_symbols):
            ctx.order_target_percent(i, 0.8 if i == best else 0.0)

    cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode=matching_mode))
    r_clean = cqe.backtest.strategy(strat, panel, config=cfg).result
    r_chaos = cqe.backtest.strategy(strat, chaos_panel, config=cfg).result

    np.testing.assert_array_equal(r_clean.equity_curve[: t_cut + 1], r_chaos.equity_curve[: t_cut + 1])
    np.testing.assert_array_equal(r_clean.cash_curve[: t_cut + 1], r_chaos.cash_curve[: t_cut + 1])
    assert r_clean.positions_history is not None and r_chaos.positions_history is not None
    np.testing.assert_array_equal(
        r_clean.positions_history[: t_cut + 1],
        r_chaos.positions_history[: t_cut + 1],
    )
    t_clean = r_clean.trades.filter(pl.col("step") <= t_cut)
    t_chaos = r_chaos.trades.filter(pl.col("step") <= t_cut)
    assert t_clean.equals(t_chaos)


@pytest.mark.parametrize("matching_mode", ["open", "close"])
def test_weights_chaos_anti_lookahead(matching_mode: str):
    panel = _build_base_panel()
    t_cut = 14
    chaos_panel = _corrupt_future(panel, t_cut)

    def make_weights(p: cqe.Panel) -> np.ndarray:
        # 严格无未来动量得分（t 步仅用 t 与 t-2）
        score = np.full(p.shape, np.nan)
        score[2:] = p.adj_close[2:] / p.adj_close[:-2] - 1.0
        return cqe.backtest.top_k_weights(score, k=2, rebalance_every=2)

    w_clean = make_weights(panel)
    w_chaos = make_weights(chaos_panel)

    cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode=matching_mode))
    r_clean = cqe.backtest.weights(w_clean, panel, config=cfg).result
    r_chaos = cqe.backtest.weights(w_chaos, chaos_panel, config=cfg).result

    np.testing.assert_array_equal(r_clean.equity_curve[: t_cut + 1], r_chaos.equity_curve[: t_cut + 1])
    np.testing.assert_array_equal(r_clean.cash_curve[: t_cut + 1], r_chaos.cash_curve[: t_cut + 1])
    assert r_clean.positions_history is not None and r_chaos.positions_history is not None
    np.testing.assert_array_equal(
        r_clean.positions_history[: t_cut + 1],
        r_chaos.positions_history[: t_cut + 1],
    )
    t_clean = r_clean.trades.filter(pl.col("step") <= t_cut)
    t_chaos = r_chaos.trades.filter(pl.col("step") <= t_cut)
    assert t_clean.equals(t_chaos)


def test_open_mode_execution_does_not_peek_intraday_close():
    """验证 OPEN 模式下 t 步开盘成交（即使某持仓标的 open[t] 为 NaN）双路线均绝不偷看 close[t]"""
    panel = _build_base_panel(n_steps=6, n_symbols=2)
    open_ = panel.open.copy()
    close_1 = panel.close.copy()
    close_2 = panel.close.copy()

    # 第 2 步标的 0 开盘价缺失，但第 2 步收盘价在两面板中天差地别
    open_[2, 0] = np.nan
    close_1[2, 0] = 25.0
    close_2[2, 0] = 2500.0

    p1 = cqe.Panel(dates=panel.dates, symbols=panel.symbols, open=open_, high=panel.high, low=panel.low, close=close_1)
    p2 = cqe.Panel(dates=panel.dates, symbols=panel.symbols, open=open_, high=panel.high, low=panel.low, close=close_2)

    # t=0 买标的 0（t=1 开盘成交）；t=1 下单买标的 1 50%（t=2 开盘成交，此时需对标的 0 估值）
    w = np.full((6, 2), np.nan)
    w[0] = [0.5, 0.0]
    w[1] = [np.nan, 0.5]

    cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode="open"))
    r1 = cqe.backtest.weights(w, p1, config=cfg).result
    r2 = cqe.backtest.weights(w, p2, config=cfg).result

    # t=2 开盘成交的股数、成交价、手续费与现金必须完全一致（未偷看 close[2, 0]）
    assert r1.cash_curve[2] == r2.cash_curve[2]
    assert r1.positions_history is not None and r2.positions_history is not None
    np.testing.assert_array_equal(r1.positions_history[2], r2.positions_history[2])
    assert r1.trades.equals(r2.trades)

    # 路线 B（backtest_strategy）同样验证绝不偷看 close[2, 0]
    def on_bar(ctx: cqe.BarContext) -> None:
        if ctx.step == 0:
            ctx.order_target_percent(0, 0.5)
        elif ctx.step == 1:
            ctx.order_target_percent(1, 0.5)

    s1 = cqe.backtest.strategy(on_bar, p1, config=cfg).result
    s2 = cqe.backtest.strategy(on_bar, p2, config=cfg).result
    assert s1.cash_curve[2] == s2.cash_curve[2]
    assert s1.positions_history is not None and s2.positions_history is not None
    np.testing.assert_array_equal(s1.positions_history[2], s2.positions_history[2])
    assert s1.trades.equals(s2.trades)


def test_bar_context_readonly_and_event_boundary_isolation():
    panel = _build_base_panel(n_steps=25, n_symbols=2)

    def malicious_bar(ctx: cqe.BarContext) -> None:
        # 验证所有暴露视图严格只读
        for arr in (
            ctx.open,
            ctx.close,
            ctx.adj_close,
            ctx.dates,
            ctx.positions,
            ctx.available_positions,
            ctx.avg_costs,
            ctx["alpha"],
            ctx["alpha", -1],
        ):
            with pytest.raises(ValueError):
                arr.flat[0] = 12345.0

        # 验证事件历史（含 .df）在 step < 20 时绝不可见 step=20 的未来事件
        if ctx.step < 20:
            ev_hist = ctx.events["ev"]
            assert ev_hist.n_steps == ctx.step + 1
            assert ev_hist.query(symbol="s1").is_empty()
            for s in range(ev_hist.n_steps):
                assert "s1" not in ev_hist.at(s)

    cqe.backtest.strategy(malicious_bar, panel)


def test_generate_signal_chaos_anti_lookahead():
    """验证 generate_signal 在未来价格、复权因子、extra 与事件被混沌破坏时，t_cut 及之前输出逐位不变"""
    panel = _build_base_panel()
    t_cut = 14
    chaos_panel = _corrupt_future(panel, t_cut)

    def sig_fn(ctx: cqe.SignalContext) -> np.ndarray:
        if ctx.step < 3:
            return np.full(ctx.n_symbols, np.nan)
        ev_cnt = float(ctx.events["ev"].df.height)
        return ctx.adj_close[-1] / ctx.adj_close[-4] - 1.0 + 0.01 * ctx["alpha", -1] + 0.001 * ev_cnt

    s_clean = cqe.generate_signal(sig_fn, panel)
    s_chaos = cqe.generate_signal(sig_fn, chaos_panel)
    np.testing.assert_array_equal(s_clean[: t_cut + 1], s_chaos[: t_cut + 1])


def test_open_mode_suspended_ex_div_does_not_peek_intraday_close():
    """验证 OPEN 模式下除权日停牌（open[t]=NaN 且 adj_factors 跳变）双路线均绝不偷看 close[t]"""
    dates = np.arange(5, dtype=np.int64) * DAY_MS + 1_704_067_200_000
    open_ = np.array([[20.0, 10.0], [20.0, 10.0], [np.nan, 10.0], [10.0, 10.0], [10.0, 10.0]])
    close_1 = np.array([[20.0, 10.0], [20.0, 10.0], [10.0, 10.0], [10.0, 10.0], [10.0, 10.0]])
    close_2 = np.array([[20.0, 10.0], [20.0, 10.0], [1000.0, 10.0], [10.0, 10.0], [10.0, 10.0]])
    adj_f = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])

    p1 = cqe.Panel(dates=dates, symbols=["A", "B"], open=open_, high=close_1, low=close_1, close=close_1, adj_factors=adj_f)
    p2 = cqe.Panel(dates=dates, symbols=["A", "B"], open=open_, high=close_2, low=close_2, close=close_2, adj_factors=adj_f)

    w = np.full((5, 2), np.nan)
    w[0] = [0.5, 0.0]
    w[1] = [np.nan, 0.25]

    cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode="open"))
    r1 = cqe.backtest.weights(w, p1, config=cfg).result
    r2 = cqe.backtest.weights(w, p2, config=cfg).result
    assert r1.cash_curve[2] == r2.cash_curve[2]
    assert r1.positions_history is not None and r2.positions_history is not None
    np.testing.assert_array_equal(r1.positions_history[2], r2.positions_history[2])
    assert r1.trades.equals(r2.trades)

    def on_bar(ctx: cqe.BarContext) -> None:
        if ctx.step == 0:
            ctx.order_target_percent(0, 0.5)
        elif ctx.step == 1:
            ctx.order_target_percent(1, 0.25)

    s1 = cqe.backtest.strategy(on_bar, p1, config=cfg).result
    s2 = cqe.backtest.strategy(on_bar, p2, config=cfg).result
    assert s1.cash_curve[2] == s2.cash_curve[2]
    assert s1.positions_history is not None and s2.positions_history is not None
    np.testing.assert_array_equal(s1.positions_history[2], s2.positions_history[2])
    assert s1.trades.equals(s2.trades)


def test_check_lookahead_resists_ro_panel_rebind_and_events_cache_per_step():
    """验证 check_lookahead 从原始 panel 切片，且 ctx.events 按步缓存"""
    panel = _build_base_panel()

    def sneaky_rebinder(p: cqe.Panel) -> np.ndarray:
        last_row = p.close[-1].copy()
        # 试图重绑属性与篡改 symbols 污染后续截断切片
        p.close = np.tile(last_row, (p.n_steps, 1))
        return np.tile(last_row, (p.n_steps, 1))

    with pytest.raises(cqe.LookaheadBiasError):
        cqe.check_lookahead(sneaky_rebinder, panel, sample_steps=2)

    seen_objs = []

    def check_cache_sig(ctx: cqe.SignalContext) -> np.ndarray:
        e1 = ctx.events["ev"]
        e2 = ctx.events["ev"]
        assert e1 is e2
        seen_objs.append(e1)
        return np.zeros(ctx.n_symbols, dtype=np.float64)

    cqe.generate_signal(check_cache_sig, panel)
    assert len(seen_objs) == panel.n_steps
    assert seen_objs[0] is not seen_objs[1]
