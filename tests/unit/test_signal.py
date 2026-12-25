"""
阶段 2 信号生成、防未来守卫与统计评估单元测试 (tests/unit/test_signal.py)
"""

import json
import numpy as np
import polars as pl
import pytest

from cq.engine import (
    BacktestConfig,
    EngineConfig,
    EventTable,
    FactorResult,
    FieldTable,
    LookaheadBiasError,
    Panel,
    ReportConfig,
    SignalContext,
    TriggerResult,
    backtest,
    check_lookahead,
    factor,
    generate_signal,
    trigger,
)
from cq.engine.time_utils import parse_date_to_ms


def _make_panel(
    n_steps: int = 30,
    n_symbols: int = 6,
    *,
    seed: int = 42,
    with_volume: bool = True,
    with_adj: bool = False,
) -> Panel:
    rng = np.random.default_rng(seed)
    dates = np.arange(n_steps, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
    symbols = [f"s{i}" for i in range(n_symbols)]

    rets = rng.normal(0.001, 0.02, size=(n_steps, n_symbols))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(n_steps, n_symbols)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    volume = np.full((n_steps, n_symbols), 1000.0) if with_volume else None
    amount = volume * close if with_volume else None

    adj_kwargs = {}
    if with_adj:
        # 在一半位置模拟 2:1 拆股：原始价腰斩，后复权价保持连续
        factor = np.ones((n_steps, n_symbols), dtype=np.float64)
        mid = n_steps // 2
        factor[mid:] = 2.0
        raw_open = open_ / factor
        raw_high = high / factor
        raw_low = low / factor
        raw_close = close / factor
        adj_kwargs = {"adj_factors": factor}
        open_, high, low, close = raw_open, raw_high, raw_low, raw_close

    return Panel(
        dates=dates,
        symbols=symbols,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        amount=amount,
        **adj_kwargs,
    )


# =====================================================================
# 1. check_lookahead 防未来守卫测试
# =====================================================================


class TestCheckLookahead:
    def test_causal_momentum_passes_and_returns_full(self):
        panel = _make_panel(n_steps=25, n_symbols=4)

        def mom_3d(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan, dtype=np.float64)
            if p.n_steps > 3:
                out[3:] = p.adj_close[3:] / p.adj_close[:-3] - 1.0
            return out

        res = check_lookahead(mom_3d, panel, sample_steps=5)
        expected = mom_3d(panel)
        assert res.shape == panel.shape
        np.testing.assert_allclose(res, expected, equal_nan=True)

    def test_catches_shift_minus_one_leak(self):
        panel = _make_panel(n_steps=20, n_symbols=3)

        def leaky_fn(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan, dtype=np.float64)
            if p.n_steps > 1:
                out[:-1] = p.adj_close[1:] / p.adj_close[:-1] - 1.0
            return out

        with pytest.raises(LookaheadBiasError) as exc_info:
            check_lookahead(leaky_fn, panel, sample_steps=4)

        err = exc_info.value
        assert err.cutoff >= 1
        assert err.step == err.cutoff - 1
        assert err.symbol == "s0"
        assert np.isfinite(err.full_value)
        assert np.isnan(err.truncated_value)

    def test_catches_global_zscore_leak(self):
        panel = _make_panel(n_steps=20, n_symbols=4)

        def global_zscore(p: Panel) -> np.ndarray:
            mean = np.mean(p.adj_close, axis=0, keepdims=True)
            std = np.std(p.adj_close, axis=0, keepdims=True) + 1e-8
            return (p.adj_close - mean) / std

        with pytest.raises(LookaheadBiasError) as exc_info:
            check_lookahead(global_zscore, panel, sample_steps=3, min_step=2)

        assert exc_info.value.step == 0

    def test_bool_output_supported(self):
        panel = _make_panel(n_steps=10, n_symbols=3)
        res = check_lookahead(lambda p: p.adj_close > p.adj_open, panel, sample_steps=3)
        assert res.dtype == np.float64
        np.testing.assert_array_equal(res, (panel.adj_close > panel.adj_open).astype(np.float64))

    def test_validation_errors(self):
        p1 = _make_panel(n_steps=1, n_symbols=2)
        with pytest.raises(ValueError, match="至少需要 2 个时间步"):
            check_lookahead(lambda p: p.close, p1)

        p10 = _make_panel(n_steps=10, n_symbols=2)
        with pytest.raises(ValueError, match="sample_steps"):
            check_lookahead(lambda p: p.close, p10, sample_steps=0)
        with pytest.raises(ValueError, match="sample_steps"):
            check_lookahead(lambda p: p.close, p10, sample_steps=True)
        with pytest.raises(ValueError, match="min_step"):
            check_lookahead(lambda p: p.close, p10, min_step=10)
        with pytest.raises(ValueError, match="atol"):
            check_lookahead(lambda p: p.close, p10, atol=-1.0)
        with pytest.raises(ValueError, match="rtol"):
            check_lookahead(lambda p: p.close, p10, rtol=np.nan)
        with pytest.raises(ValueError, match="形状必须为"):
            check_lookahead(lambda p: np.zeros((p.n_steps, 1)), p10)
        with pytest.raises(TypeError, match="实数或布尔类型"):
            check_lookahead(lambda p: np.full(p.shape, "bad"), p10)
        with pytest.raises(TypeError, match="实数或布尔类型"):
            check_lookahead(lambda p: np.ones(p.shape, dtype=np.complex128), p10)

    def test_inplace_mutation_blocked_and_panel_preserved(self):
        panel = _make_panel(n_steps=15, n_symbols=3)
        orig_close = panel.adj_close.copy()

        def inplace_leaky(p: Panel) -> np.ndarray:
            p.adj_close[:] -= np.mean(p.adj_close, axis=0, keepdims=True)
            return p.adj_close

        with pytest.raises(ValueError, match="read-only"):
            check_lookahead(inplace_leaky, panel, sample_steps=3)
        np.testing.assert_array_equal(panel.adj_close, orig_close)

    def test_sample_steps_one_still_tests_t_minus_one(self):
        panel = _make_panel(n_steps=12, n_symbols=3)

        def delayed_shift_leak(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan, dtype=np.float64)
            if p.n_steps > 6:
                out[5:-1] = p.adj_close[6:] / p.adj_close[5:-1] - 1.0
            return out

        with pytest.raises(LookaheadBiasError) as exc_info:
            check_lookahead(delayed_shift_leak, panel, sample_steps=1)
        assert exc_info.value.cutoff == panel.n_steps - 1

    def test_catches_extra_and_event_lookahead(self):
        base = _make_panel(n_steps=10, n_symbols=3)
        ev_df = pl.DataFrame(
            {"timestamp": [base.dates[8]], "symbol": ["s0"], "val": [99.0]}
        )
        panel = Panel(
            dates=base.dates,
            symbols=base.symbols,
            open=base.open,
            high=base.high,
            low=base.low,
            close=base.close,
            extra={"f": np.arange(30, dtype=np.float64).reshape(10, 3)},
        ).add_event("ev", ev_df)

        # 利用未来事件总数作为全期特征 -> 截断后事件数变化，被拦截
        def leaky_event_fn(p: Panel) -> np.ndarray:
            total = float(p.events["ev"].to_mask().sum())
            return np.full(p.shape, total, dtype=np.float64)

        with pytest.raises(LookaheadBiasError):
            check_lookahead(leaky_event_fn, panel, sample_steps=3)


# =====================================================================
# 2. generate_signal 与 SignalContext 循环状态机测试
# =====================================================================


class TestGenerateSignal:
    def test_physical_isolation_and_readonly_views(self):
        base = _make_panel(n_steps=8, n_symbols=3, with_volume=True, with_adj=True)
        macro = np.arange(8, dtype=np.float64) * 10.0
        factor2d = np.arange(24, dtype=np.float64).reshape(8, 3)
        ev_df = pl.DataFrame(
            {
                "timestamp": [base.dates[2], base.dates[5]],
                "symbol": ["s0", "s1"],
                "score": [100.0, 200.0],
            }
        )
        fld_df = pl.DataFrame({"symbol": ["s0", "s1", "s2"], "industry": ["银行", "科技", "银行"]})
        panel = Panel(
            dates=base.dates,
            symbols=base.symbols,
            open=base.open,
            high=base.high,
            low=base.low,
            close=base.close,
            adj_factors=base.adj_factors,
            volume=base.volume,
            amount=base.amount,
            extra={"macro": macro, "f2d": factor2d},
        ).add_event("lhb", ev_df).add_field("ind", fld_df)

        def step_fn(ctx: SignalContext):
            t = ctx.step
            assert ctx.timestamp == int(panel.dates[t])
            assert ctx.symbols == ("s0", "s1", "s2")
            assert ctx.dates.shape == (t + 1,)
            assert ctx.open.shape == (t + 1, 3)
            assert ctx.high.shape == (t + 1, 3)
            assert ctx.low.shape == (t + 1, 3)
            assert ctx.close.shape == (t + 1, 3)
            assert ctx.adj_open.shape == (t + 1, 3)
            assert ctx.adj_high.shape == (t + 1, 3)
            assert ctx.adj_low.shape == (t + 1, 3)
            assert ctx.adj_close.shape == (t + 1, 3)
            assert ctx.volume is not None and ctx.volume.shape == (t + 1, 3)
            assert ctx.amount is not None and ctx.amount.shape == (t + 1, 3)
            assert ctx.can_buy.shape == (t + 1, 3) and ctx.can_sell.shape == (t + 1, 3)

            # 只读视图防篡改
            with pytest.raises(ValueError, match="read-only"):
                ctx.close[-1, 0] = -999.0
            with pytest.raises(ValueError, match="read-only"):
                ctx.adj_close[0, 0] = -999.0
            with pytest.raises(ValueError, match="read-only"):
                ctx[("f2d",)][0, 0] = -999.0

            # extra / event / field 访问与 [:t+1] 隔离
            assert ctx["macro", -1] == float(t * 10)
            assert ctx["macro"].shape == (t + 1,)
            assert ctx["f2d", -1].shape == (3,)
            assert ctx["f2d"].shape == (t + 1, 3)
            assert ctx["f2d", -1, "s0"] == float(panel.extra["f2d"][t, 0])
            assert ctx.events["lhb"].n_steps == t + 1
            assert ctx.fields["ind"].query(symbol="s1")["industry"].to_list() == ["科技"]

            if t == 2:
                ev_all = ctx.events["lhb"].at(-1)
                assert list(ev_all.keys()) == ["s0"]
                assert ctx.events["lhb"].at_symbol(-1, "s0")[0]["score"] == 100.0
                assert ctx.events["lhb"].at_symbol(-1, "s1") == []
                ctx.emit("s0", 1.0)
            elif t == 5:
                ctx.emit_all(np.array([0.0, 1.0, 0.0]))

        sig = generate_signal(step_fn, panel, default_value=0.0)
        assert sig.shape == (8, 3)
        assert sig[2, 0] == 1.0
        assert sig[5, 1] == 1.0
        assert np.sum(sig) == 2.0

    def test_stateful_cooldown_and_return_mode(self):
        panel = _make_panel(n_steps=10, n_symbols=2, with_volume=False)

        def cooldown_fn(ctx: SignalContext):
            assert ctx.volume is None and ctx.amount is None
            cd = ctx.state.setdefault("cd", np.zeros(ctx.n_symbols, dtype=np.int64))
            out = np.zeros(ctx.n_symbols, dtype=np.float64)
            # 每步都试图触发，但冷却期 2 步 -> 仅在 t=0, 3, 6, 9 触发
            ready = cd == 0
            out[ready] = 1.0
            ctx.state["cd"] = np.where(ready, 2, cd - 1)
            return out

        sig = generate_signal(cooldown_fn, panel)
        expected_steps = [0, 3, 6, 9]
        for t in range(10):
            val = 1.0 if t in expected_steps else 0.0
            np.testing.assert_array_equal(sig[t], [val, val])

    def test_generate_signal_error_guards(self):
        panel = _make_panel(n_steps=4, n_symbols=3)

        # 同时 emit 与 return 报错
        def both_fn(ctx: SignalContext):
            ctx.emit("s0", 1.0)
            return np.zeros(3)

        with pytest.raises(ValueError, match="同时调用了"):
            generate_signal(both_fn, panel)

        # 错误返回形状
        with pytest.raises(ValueError, match="返回数组形状"):
            generate_signal(lambda ctx: np.zeros(2), panel)

        # 错误返回类型（含复数拒绝）
        with pytest.raises(TypeError, match="实数或布尔类型"):
            generate_signal(lambda ctx: np.array(["a", "b", "c"]), panel)
        with pytest.raises(TypeError, match="实数或布尔类型"):
            generate_signal(lambda ctx: np.ones(3, dtype=np.complex128), panel)

        # emit_all 形状与类型校验
        with pytest.raises(ValueError, match="emit_all"):
            generate_signal(lambda ctx: ctx.emit_all(np.zeros(2)), panel)
        with pytest.raises(TypeError, match="emit_all"):
            generate_signal(lambda ctx: ctx.emit_all(np.array(["a", "b", "c"])), panel)

        # 循环结束后保留的 ctx 闭包无法再篡改 out[-1]
        captured: list[SignalContext] = []

        def capture_fn(ctx: SignalContext):
            captured.append(ctx)
            return np.zeros(3)

        generate_signal(capture_fn, panel)
        with pytest.raises(RuntimeError, match="未绑定"):
            captured[-1].emit("s0", 99.0)

        # 缺失字段 / event / field 键
        with pytest.raises(KeyError, match="不存在或未提供字段"):
            generate_signal(lambda ctx: ctx["nope"], panel)
        with pytest.raises(KeyError, match="events"):
            generate_signal(lambda ctx: ctx.events["nope"], panel)
        with pytest.raises(KeyError, match="fields"):
            generate_signal(lambda ctx: ctx.fields["nope"], panel)
        with pytest.raises(KeyError, match="matrix"):
            generate_signal(lambda ctx: ctx.matrix["nope"], panel)

        # 未绑定时间步直接调用 emit/emit_all
        orphan = SignalContext(panel)
        with pytest.raises(RuntimeError, match="未绑定"):
            orphan.emit("s0", 1.0)
        with pytest.raises(RuntimeError, match="未绑定"):
            orphan.emit_all(np.zeros(3))


# =====================================================================
# 3. analyze_factor 连续横截面因子评估测试
# =====================================================================


class TestAnalyzeFactor:
    def test_perfect_oracle_factor_metrics(self):
        panel = _make_panel(n_steps=35, n_symbols=10, seed=7)
        # 构造完美预测 t+1 -> t+2 开盘收益的连续因子（h=1 应得 IC=1, RankIC=1, Mono=1）
        sig = np.full(panel.shape, np.nan, dtype=np.float64)
        sig[:-2] = panel.adj_open[2:] / panel.adj_open[1:-1] - 1.0

        run = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(1, 5),
            quantiles=5,
        )
        res = run.result
        assert isinstance(res, FactorResult)
        assert not hasattr(res, "triggers")
        assert res.horizons == (1, 5)
        ic1 = res.ic_summary[1]
        assert ic1["n_obs"] == 33.0
        assert ic1["ic_mean"] == pytest.approx(1.0, abs=1e-12)
        assert ic1["rank_ic_mean"] == pytest.approx(1.0, abs=1e-12)
        assert ic1["ic_win_rate"] == pytest.approx(1.0)
        assert ic1["rank_ic_win_rate"] == pytest.approx(1.0)
        assert res.quantile_monotonicity[1] == pytest.approx(1.0, abs=1e-12)
        assert res.long_short_summary[1]["mean"] > 0.0
        assert res.long_short_summary[1]["sharpe"] > 0.0
        assert res.quantile_cum_returns.shape == (35, 5)
        assert res.quantile_cum_returns[-1, -1] > res.quantile_cum_returns[-1, 0]
        assert res.long_short_cum_returns[-1] > 1.0

        # JSON 序列化严格禁 NaN/Inf，Markdown 输出完整
        d = res.to_dict()
        serialized = json.dumps(d, allow_nan=False)
        assert '"quantiles": 5' in serialized
        md = run.to_markdown()
        assert "## Factor Analysis Report" in md
        assert "| Horizon |" in md

    def test_entry_open_vs_close_and_adj_prices(self):
        # 构造开盘价与收盘价完全不同的小面板，精确校验 entry='open' 与 'close' 以及拆股复权
        dates = np.arange(5, dtype=np.int64) * 86_400_000
        symbols = ["a", "b", "c", "d"]
        # 后复权 open 每次上涨比例不同；后复权 close 与 open 反向
        adj_open = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],
                [10.0, 10.0, 10.0, 10.0],  # t=1 open
                [11.0, 12.0, 13.0, 14.0],  # t=2 open -> t=0 open fwd1 = [0.1, 0.2, 0.3, 0.4]
                [11.0, 12.0, 13.0, 14.0],
                [11.0, 12.0, 13.0, 14.0],
            ]
        )
        adj_close = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],  # t=0 close
                [14.0, 13.0, 12.0, 11.0],  # t=1 close -> t=0 close fwd1 = [0.4, 0.3, 0.2, 0.1]
                [14.0, 13.0, 12.0, 11.0],
                [14.0, 13.0, 12.0, 11.0],
                [14.0, 13.0, 12.0, 11.0],
            ]
        )
        # 原始价在 t=2 人为腰斩模拟拆股，验证 factor.run 严格使用 adj 价而非 raw 价
        adj_f = np.tile(np.array([[1.0], [1.0], [2.0], [2.0], [2.0]]), (1, 4))
        panel = Panel(
            dates=dates,
            symbols=symbols,
            open=adj_open / adj_f,
            high=np.maximum(adj_open, adj_close) / adj_f,
            low=np.minimum(adj_open, adj_close) / adj_f,
            close=adj_close / adj_f,
            adj_factors=adj_f,
        )
        sig = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (5, 1))

        res_open = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(1,),
            quantiles=2,
        ).result
        res_close = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
            quantiles=2,
        ).result

        assert res_open.ic_series[1][0] == pytest.approx(1.0, abs=1e-12)
        assert res_close.ic_series[1][0] == pytest.approx(-1.0, abs=1e-12)
        # 静态排名 -> rank_autocorr == 1.0, top_quantile_turnover == 0.0
        assert res_close.rank_autocorr == pytest.approx(1.0, abs=1e-12)
        assert res_close.top_quantile_turnover == pytest.approx(0.0, abs=1e-12)

    def test_factor_and_trigger_run_accept_callable_with_lookahead_guard(self):
        panel = _make_panel(n_steps=25, n_symbols=6, seed=11)

        def mom3(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan, dtype=np.float64)
            if p.n_steps > 3:
                out[3:] = p.adj_close[3:] / p.adj_close[:-3] - 1.0
            return out

        def leaky_factor(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan, dtype=np.float64)
            if p.n_steps > 1:
                out[:-1] = p.adj_close[1:] / p.adj_close[:-1] - 1.0
            return out

        def breakout_fn(p: Panel) -> np.ndarray:
            out = np.zeros(p.shape, dtype=np.float64)
            if p.n_steps > 2:
                out[2:] = (p.adj_close[2:] > p.adj_close[1:-1]).astype(np.float64)
            return out

        # 合法向量化函数：与先算矩阵再传完全等价
        mat = mom3(panel)
        r_fn = factor.run(mom3, panel, horizons=(1, 3), quantiles=2, sample_steps=3)
        r_mat = factor.run(mat, panel, horizons=(1, 3), quantiles=2)
        assert r_fn.result.to_dict() == r_mat.result.to_dict()

        # 未来泄漏默认拦截；显式 check_lookahead=False 可跳过校验
        with pytest.raises(LookaheadBiasError):
            factor.run(leaky_factor, panel, horizons=(1,), quantiles=2)
        r_skip = factor.run(
            leaky_factor, panel, horizons=(1,), quantiles=2, check_lookahead=False
        )
        assert isinstance(r_skip.result, FactorResult)

        # trigger.run 对称支持向量化函数与防未来校验
        t_fn = trigger.run(breakout_fn, panel, horizons=(1, 3), sample_steps=3)
        t_mat = trigger.run(breakout_fn(panel), panel, horizons=(1, 3))
        assert t_fn.result.to_dict() == t_mat.result.to_dict()
        with pytest.raises(LookaheadBiasError):
            trigger.run(lambda p: leaky_factor(p) > 0, panel, horizons=(1,))
        with pytest.raises(TypeError, match="Panel"):
            factor.run(mom3, "bad")  # type: ignore[arg-type]

        # backtest.weights 对称支持向量化权重函数与防未来校验
        def weights_fn(p: Panel) -> np.ndarray:
            return backtest.top_k_weights(mom3(p), k=2, rebalance_every=5)

        b_fn = backtest.weights(weights_fn, panel, sample_steps=3)
        b_mat = backtest.weights(weights_fn(panel), panel)
        np.testing.assert_array_equal(b_fn.result.equity_curve, b_mat.result.equity_curve)
        with pytest.raises(LookaheadBiasError):
            backtest.weights(
                lambda p: backtest.top_k_weights(leaky_factor(p), k=2, rebalance_every=5),
                panel,
            )
        b_skip = backtest.weights(
            lambda p: backtest.top_k_weights(leaky_factor(p), k=2, rebalance_every=5),
            panel,
            check_lookahead=False,
        )
        assert b_skip.result.equity_curve.shape == (panel.n_steps,)

    def test_respect_tradable_filters_unbuyable_entry(self):
        dates = np.arange(4, dtype=np.int64) * 86_400_000
        symbols = ["a", "b", "c", "d"]
        # t=1 -> t=2: s3 暴涨 +100%，但在 t=1 不可买（一字涨停）
        open_ = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],
                [10.0, 10.0, 10.0, 10.0],
                [13.0, 12.0, 11.0, 20.0],
                [13.0, 12.0, 11.0, 20.0],
            ]
        )
        can_buy = np.ones((4, 4), dtype=np.bool_)
        can_buy[1, 3] = False  # t=1 时 d 不可买
        panel = Panel(
            dates=dates,
            symbols=symbols,
            open=open_,
            high=open_,
            low=open_,
            close=open_,
            can_buy=can_buy,
            can_sell=np.ones((4, 4), dtype=np.bool_),
        )
        sig = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (4, 1))

        # 过滤不可买后，仅剩 a/b/c，其收益 [0.3, 0.2, 0.1] 与信号 [1, 2, 3] 严格负相关 (-1.0)
        res_filtered = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(1,),
            quantiles=2,
            respect_tradable=True,
        ).result
        assert res_filtered.ic_series[1][0] == pytest.approx(-1.0, abs=1e-12)

        # 关闭过滤时，d 的 +100% 拉正相关性
        res_raw = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(1,),
            quantiles=2,
            respect_tradable=False,
        ).result
        assert res_raw.ic_series[1][0] > 0.5

    def test_tie_ranks_turnover_and_degenerate_cases(self):
        dates = np.arange(6, dtype=np.int64) * 86_400_000
        symbols = ["a", "b", "c", "d"]
        prices = np.ones((6, 4), dtype=np.float64) * 10.0
        for t in range(1, 6):
            prices[t] = prices[t - 1] * np.array([1.01, 1.02, 1.03, 1.04])
        panel = Panel(dates=dates, symbols=symbols, open=prices, high=prices, low=prices, close=prices)

        # 交替翻转排名（含并列值），验证高换手告警、低样本告警与常截面跳过
        sig = np.array(
            [
                [1.0, 2.0, 2.0, 4.0],
                [4.0, 2.0, 2.0, 1.0],
                [1.0, 2.0, 2.0, 4.0],
                [4.0, 2.0, 2.0, 1.0],
                [5.0, 5.0, 5.0, 5.0],  # 常截面 -> IC 应为 NaN
                [1.0, 2.0, 3.0, 4.0],
            ]
        )
        res = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1, 10),
            quantiles=2,
        ).result
        assert np.isnan(res.ic_series[1][4])
        # h=10 >= T=6 -> 无有效截面
        assert res.ic_summary[10]["n_obs"] == 0.0
        assert np.isnan(res.ic_summary[10]["ic_mean"])
        # 交替翻转 -> rank_autocorr == -1.0, top_quantile_turnover == 1.0
        assert res.rank_autocorr == pytest.approx(-1.0, abs=1e-12)
        assert res.top_quantile_turnover == pytest.approx(1.0, abs=1e-12)
        assert any("换手率偏高" in w for w in res.warnings)
        assert any("有效截面样本" in w for w in res.warnings)

    def test_empty_bucket_warning_single_obs_and_cum_floor(self):
        # 测试：大量并列零值触发空桶告警、horizons 自动排序、负净值归零保护、n_obs==1 退化
        dates = np.arange(5, dtype=np.int64) * 86_400_000
        symbols = ["a", "b", "c", "d", "e"]
        # a 暴涨 +300%，e 跌 -50%，使 Top(e) - Bottom(a) 单日收益 = -3.5 < -1.0 -> 净值归零不翻正
        prices = np.array(
            [
                [10.0, 10.0, 10.0, 10.0, 10.0],
                [40.0, 10.0, 10.0, 10.0, 5.0],
                [40.0, 10.0, 10.0, 10.0, 5.0],
                [40.0, 10.0, 10.0, 10.0, 5.0],
                [40.0, 10.0, 10.0, 10.0, 5.0],
            ]
        )
        panel = Panel(dates=dates, symbols=symbols, open=prices, high=prices, low=prices, close=prices)

        # 5 个标的中 4 个并列 0.0 -> 5 分桶必然出现空桶并触发诊断告警
        sig_ties = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 2.0]), (5, 1))
        res_ties = factor.run(
            sig_ties,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(3, 1),
            quantiles=5,
        ).result
        assert res_ties.horizons == (1, 3)
        assert any("空分组桶" in w for w in res_ties.warnings)
        # h=3 仅有 t=0,1 两步，其中 t=1 全平零方差 -> 仅 1 期有效 IC
        assert res_ties.ic_summary[3]["n_obs"] == 1.0
        assert np.isnan(res_ties.ic_summary[3]["icir"])
        json.dumps(res_ties.to_dict(), allow_nan=False)

        # 严格单调排名下 Top(e) - Bottom(a) = -3.5 < -1.0 -> 净值归零不翻正
        sig_ls = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), (5, 1))
        res_ls = factor.run(
            sig_ls,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
            quantiles=5,
        ).result
        assert np.all(res_ls.long_short_cum_returns >= 0.0)
        assert res_ls.long_short_cum_returns[-1] == 0.0

    def test_ternary_score_evaluated_as_factor_without_auto_misrouting(self):
        # 显式拆分为 analyze_factor 后，{-1, 0, 1} 三档打分因子不会被误判为离散触发
        panel = _make_panel(n_steps=10, n_symbols=6, seed=11)
        ternary = np.tile(np.array([-1.0, -1.0, 0.0, 0.0, 1.0, 1.0]), (10, 1))
        res = factor.run(
            ternary,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
            quantiles=3,
        ).result
        assert isinstance(res, FactorResult)
        assert res.ic_summary[1]["n_obs"] == 9.0


# =====================================================================
# 4. analyze_triggers 离散事件触发评估测试
# =====================================================================


class TestAnalyzeTriggers:
    def test_trigger_long_short_mae_mfe(self):
        dates = np.arange(5, dtype=np.int64) * 86_400_000
        symbols = ["s0", "s1"]
        # s0: t=1 open=10, t=1..2 high=12, low=9, t=3 open=11 -> h=2 Long ret=+0.10, MFE=+0.20, MAE=-0.10
        # s1: t=1 open=20, t=1..2 high=22, low=16, t=3 open=18 -> h=2 Short ret=+0.10, MFE=+0.20, MAE=-0.10
        adj_open = np.array(
            [
                [10.0, 20.0],
                [10.0, 20.0],  # t=1 入场
                [10.5, 19.0],
                [11.0, 18.0],  # t=3 离场 (h=2)
                [11.0, 18.0],
            ]
        )
        adj_high = np.array(
            [
                [10.0, 20.0],
                [12.0, 21.0],
                [11.5, 22.0],
                [11.0, 18.0],
                [11.0, 18.0],
            ]
        )
        adj_low = np.array(
            [
                [10.0, 20.0],
                [9.5, 18.0],
                [9.0, 16.0],
                [11.0, 18.0],
                [11.0, 18.0],
            ]
        )
        panel = Panel(
            dates=dates,
            symbols=symbols,
            open=adj_open,
            high=adj_high,
            low=adj_low,
            close=adj_open,
        )

        sig = np.zeros((5, 2), dtype=np.float64)
        sig[0, 0] = 1.0   # Long s0
        sig[0, 1] = -1.0  # Short s1

        run = trigger.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(2,),
        )
        res = run.result
        assert isinstance(res, TriggerResult)
        assert not hasattr(res, "ic_summary")
        assert res.total_triggers == 2
        assert res.total_long == 1
        assert res.total_short == 1
        assert res.active_days == 1

        st = res.horizon_stats[2]
        assert st["n_triggers"] == 2.0
        assert st["mean_return"] == pytest.approx(0.10, abs=1e-12)
        assert st["median_return"] == pytest.approx(0.10, abs=1e-12)
        assert st["win_rate"] == pytest.approx(1.0)
        assert np.isinf(st["profit_factor"])
        assert st["avg_mfe"] == pytest.approx(0.20, abs=1e-12)
        assert st["avg_mae"] == pytest.approx(-0.10, abs=1e-12)

        # to_dict 将 inf 转为 None，保证严格 JSON 合法；to_markdown 显式渲染 inf 而非 N/A
        d = res.to_dict()
        assert d["horizon_stats"]["2"]["profit_factor"] is None
        json.dumps(d, allow_nan=False)
        md = run.to_markdown()
        assert "## Trigger Signal Report" in md
        assert "| inf |" in md

    def test_discrete_asymmetric_tradable_and_zero_triggers(self):
        dates = np.arange(4, dtype=np.int64) * 86_400_000
        symbols = ["s0", "s1"]
        prices = np.array(
            [
                [10.0, 10.0],
                [10.0, 10.0],
                [12.0, 8.0],
                [12.0, 8.0],
            ]
        )
        # t=1: s0 不可买可卖（涨停），s1 可买不可卖（跌停）
        can_buy = np.array([[True, True], [False, True], [True, True], [True, True]])
        can_sell = np.array([[True, True], [True, False], [True, True], [True, True]])
        panel = Panel(
            dates=dates,
            symbols=symbols,
            open=prices,
            high=prices,
            low=prices,
            close=prices,
            can_buy=can_buy,
            can_sell=can_sell,
        )

        # t=0 试图做多 s0（不可买）且做空 s1（不可卖）-> 开启 respect_tradable 全部被过滤
        sig = np.zeros((4, 2), dtype=np.float64)
        sig[0, 0] = 1.0
        sig[0, 1] = -1.0
        sig[3, 0] = 1.0  # 末步无 t+1 开盘

        res_filtered = trigger.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(1,),
            respect_tradable=True,
        ).result
        assert res_filtered.total_triggers == 0
        assert res_filtered.triggers.height == 0
        assert res_filtered.horizon_stats[1]["n_triggers"] == 0.0
        assert any("无有效离散触发信号" in w for w in res_filtered.warnings)

        # 关闭过滤时，t=0 两条触发均有效，末步 t=3 仍被正确排除
        res_unfiltered = trigger.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="open")),
            horizons=(1,),
            respect_tradable=False,
        ).result
        assert res_unfiltered.total_triggers == 2
        assert res_unfiltered.horizon_stats[1]["mean_return"] == pytest.approx(0.20, abs=1e-12)

    def test_discrete_close_entry_and_profit_factor(self):
        dates = np.arange(4, dtype=np.int64) * 86_400_000
        symbols = ["s0", "s1"]
        prices = np.array(
            [
                [10.0, 10.0],
                [12.0, 9.0],  # s0 +20%, s1 -10%
                [12.0, 9.0],
                [12.0, 9.0],
            ]
        )
        panel = Panel(dates=dates, symbols=symbols, open=prices, high=prices, low=prices, close=prices)
        sig = np.array([[True, True], [False, False], [False, False], [False, False]])

        res = trigger.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
        ).result
        assert isinstance(res, TriggerResult)
        st = res.horizon_stats[1]
        assert st["win_rate"] == pytest.approx(0.5)
        assert st["profit_factor"] == pytest.approx(2.0, abs=1e-12)

    def test_discrete_gap_mae_mfe_bounds_and_flat_profit_factor(self):
        # 校验 entry='close' 跳空高开/低开下 MAE <= min(0, dir_ret) <= max(0, dir_ret) <= MFE
        dates = np.arange(4, dtype=np.int64) * 86_400_000
        symbols = ["gap_up", "gap_down", "flat"]
        close = np.array(
            [
                [10.0, 10.0, 10.0],
                [11.5, 8.5, 10.0],
                [11.5, 8.5, 10.0],
                [11.5, 8.5, 10.0],
            ]
        )
        high = np.array(
            [
                [10.0, 10.0, 10.0],
                [12.0, 9.0, 10.0],   # gap_up 全程 > p_in(10); gap_down 全程 < p_in(10)
                [12.0, 9.0, 10.0],
                [12.0, 9.0, 10.0],
            ]
        )
        low = np.array(
            [
                [10.0, 10.0, 10.0],
                [11.0, 8.0, 10.0],
                [11.0, 8.0, 10.0],
                [11.0, 8.0, 10.0],
            ]
        )
        panel = Panel(dates=dates, symbols=symbols, open=close, high=high, low=low, close=close)

        # 仅做多 gap_up -> MAE 必须为 0.0（不能为 +0.10），MFE=+0.20
        sig_up = np.zeros((4, 3))
        sig_up[0, 0] = 1.0
        res_up = trigger.run(
            sig_up,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
        ).result
        assert res_up.horizon_stats[1]["avg_mae"] == pytest.approx(0.0, abs=1e-12)
        assert res_up.horizon_stats[1]["avg_mfe"] == pytest.approx(0.20, abs=1e-12)

        # 仅做多 gap_down -> MFE 必须为 0.0（不能为 -0.10），MAE=-0.20，全亏 profit_factor=0.0
        sig_dn = np.zeros((4, 3))
        sig_dn[0, 1] = 1.0
        res_dn = trigger.run(
            sig_dn,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
        ).result
        assert res_dn.horizon_stats[1]["avg_mfe"] == pytest.approx(0.0, abs=1e-12)
        assert res_dn.horizon_stats[1]["avg_mae"] == pytest.approx(-0.20, abs=1e-12)
        assert res_dn.horizon_stats[1]["profit_factor"] == pytest.approx(0.0, abs=1e-12)

        # 全平（收益为 0）-> profit_factor 为 NaN，Markdown 渲染 N/A
        sig_flat = np.zeros((4, 3))
        sig_flat[0, 2] = 1.0
        run_flat = trigger.run(
            sig_flat,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
        )
        assert np.isnan(run_flat.result.horizon_stats[1]["profit_factor"])
        assert "| N/A |" in run_flat.to_markdown()

    def test_analyze_factor_and_triggers_validation_errors(self):
        panel = _make_panel(n_steps=6, n_symbols=3)
        ok_sig = np.ones(panel.shape)

        with pytest.raises(TypeError, match="Panel"):
            factor.run(ok_sig, "bad_panel")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Panel"):
            trigger.run(ok_sig, "bad_panel")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="形状必须与"):
            factor.run(np.ones((6, 2)), panel)
        with pytest.raises(ValueError, match="形状必须与"):
            trigger.run(np.ones((6, 2)), panel)
        with pytest.raises(TypeError, match="实数或布尔类型"):
            factor.run(np.full(panel.shape, "x"), panel)
        with pytest.raises(TypeError, match="实数或布尔类型"):
            trigger.run(np.ones(panel.shape, dtype=np.complex128), panel)
        with pytest.raises(ValueError, match="matching_mode"):
            factor.run(
                ok_sig,
                panel,
                config=EngineConfig(backtest=BacktestConfig(matching_mode="mid")),  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="matching_mode"):
            trigger.run(
                ok_sig,
                panel,
                config=EngineConfig(backtest=BacktestConfig(matching_mode="mid")),  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="quantiles"):
            factor.run(ok_sig, panel, quantiles=1)
        with pytest.raises(ValueError, match="horizons 不能为空"):
            factor.run(ok_sig, panel, horizons=())
        with pytest.raises(ValueError, match="正整数"):
            trigger.run(ok_sig, panel, horizons=(0,))
        with pytest.raises(ValueError, match="-1、0、1"):
            trigger.run(np.full(panel.shape, 2.5), panel)


class TestLookaheadPeriodicAndSignalEdgeFixes:
    """P1-1 定期调仓防未来补盲、P1-6 空顶桶换手修复与显式 freq 非退化指标测试"""

    def test_check_lookahead_catches_periodic_rebalance_shift_neg1(self):
        # T=100, min_step=20, sample_steps=5 时旧等距截断点 [20,39,59,79,99] 会 100% 漏检每 20 步调仓的 shift(-1)
        panel = _make_panel(n_steps=100, n_symbols=6)

        def leaky_periodic(p: Panel) -> np.ndarray:
            out = np.full(p.shape, np.nan, dtype=np.float64)
            for t in range(0, p.n_steps, 20):
                if t + 1 < p.n_steps:
                    out[t] = p.adj_close[t + 1] / p.adj_close[t] - 1.0
            return out

        with pytest.raises(LookaheadBiasError):
            check_lookahead(leaky_periodic, panel, sample_steps=5, min_step=20)

    def test_top_quantile_turnover_skips_empty_tied_top_bucket(self):
        # P1-6: 10 只标的中 9 只并列最大值（5 分组平均秩落入中间桶导致顶桶为空），不得计入虚假 100% 换手
        panel = _make_panel(n_steps=6, n_symbols=10)
        sig = np.zeros((6, 10), dtype=np.float64)
        sig[0] = np.arange(10, dtype=np.float64)  # 正常有顶桶
        sig[1] = np.array([0.0] + [10.0] * 9)  # 9 只并列最大，顶桶为空
        sig[2:] = np.arange(10, dtype=np.float64)  # 与 step 0 相同但跳过 step 1，不跨空桶误算
        res = factor.run(sig, panel, horizons=(1,), quantiles=5).result
        assert res.top_quantile_turnover == pytest.approx(0.0)

    def test_continuous_non_degenerate_icir_tstat_and_explicit_freq(self):
        panel = _make_panel(n_steps=20, n_symbols=8, seed=7)
        rng = np.random.default_rng(123)
        # 含噪声的前瞻相关因子：保证 ic_std > 0，icir 与 ic_t_stat 为有限非 NaN
        fwd1 = np.full(panel.shape, np.nan)
        fwd1[:-1] = panel.adj_close[1:] / panel.adj_close[:-1] - 1.0
        sig = fwd1 + rng.normal(0.0, 0.02, size=panel.shape)

        res_d = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(freq="1d")),
            horizons=(1, 2),
            quantiles=4,
        ).result
        res_w = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(freq="1w")),
            horizons=(1, 2),
            quantiles=4,
        ).result
        assert np.isfinite(res_d.ic_summary[1]["icir"])
        assert np.isfinite(res_d.ic_summary[1]["ic_t_stat"])
        # 周频夏普与日频夏普之比应精确等于 sqrt(52 / 252)
        s_d = res_d.long_short_summary[2]["sharpe"]
        s_w = res_w.long_short_summary[2]["sharpe"]
        assert np.isfinite(s_d) and np.isfinite(s_w)
        assert s_w / s_d == pytest.approx(np.sqrt(52.0 / 252.0), rel=1e-12)

    def test_continuous_top_excess_ls_mdd_and_series_frame(self):
        panel = _make_panel(n_steps=30, n_symbols=6, seed=19)
        sig = np.full(panel.shape, np.nan)
        sig[2:] = panel.adj_close[2:] / panel.adj_close[:-2] - 1.0
        res = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(tz="Asia/Shanghai")),
            horizons=(1, 5),
            quantiles=3,
        ).result

        assert 1 in res.top_excess_summary and 5 in res.top_excess_summary
        assert np.isfinite(res.top_excess_summary[1]["mean"])
        assert np.isfinite(res.top_excess_summary[1]["win_rate"])
        assert res.top_excess_cum_returns.size == 30
        assert res.long_short_summary[1]["max_drawdown"] <= 0.0

        sf = res.series_frame
        assert sf.height == 30
        assert "datetime" in sf.columns and "ic_1" in sf.columns and "top_excess_cum_return" in sf.columns
        json.dumps(res.to_dict(), allow_nan=False)

    def test_discrete_time_weighted_peak_horizon_triggers_and_heatmap(self):
        # 构造跨两个自然月（2024-01 与 2024-02）的离散信号，验证月度时间等权 != 样本等权
        # 1 月 4 次触发收益均为 +10%，2 月 1 次触发收益为 -10%：
        # 样本等权均值 = (4*0.10 - 0.10)/5 = +6%，月度时间等权均值 = (0.10 + (-0.10))/2 = 0%
        dates = np.array(
            [
                parse_date_to_ms("2024-01-02"),
                parse_date_to_ms("2024-01-03"),
                parse_date_to_ms("2024-01-04"),
                parse_date_to_ms("2024-01-05"),
                parse_date_to_ms("2024-01-08"),
                parse_date_to_ms("2024-01-09"),
                parse_date_to_ms("2024-02-01"),
                parse_date_to_ms("2024-02-02"),
                parse_date_to_ms("2024-02-05"),
            ],
            dtype=np.int64,
        )
        # close 模式下 h=1 收益 = close[t+1]/close[t] - 1
        close = np.array(
            [
                [10.0],
                [11.0],
                [12.1],
                [13.31],
                [14.641],
                [14.641],
                [10.0],
                [9.0],
                [9.0],
            ],
            dtype=np.float64,
        )
        panel = Panel(dates=dates, symbols=["A"], open=close, high=close, low=close, close=close)
        sig = np.zeros((9, 1), dtype=np.float64)
        sig[[0, 1, 2, 3, 6], 0] = 1.0

        run = trigger.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close", tz="UTC")),
            horizons=(1, 2),
        )
        res = run.result
        st1 = res.horizon_stats[1]
        assert st1["mean_return"] == pytest.approx(0.06, abs=1e-12)
        assert st1["time_weighted_mean_return"] == pytest.approx(0.0, abs=1e-12)
        assert st1["time_weighted_win_rate"] == pytest.approx(0.5, abs=1e-12)
        assert st1["n_active_months"] == 2.0
        assert st1["payoff_ratio"] == pytest.approx(1.0, abs=1e-12)
        assert st1["long_mean_return"] == pytest.approx(0.06, abs=1e-12)
        assert np.isnan(st1["short_mean_return"])
        assert res.peak_horizon in (1, 2)

        # triggers 与 series_frame 契约校验
        tr = res.triggers
        assert tr.height == 5
        assert tr.columns == [
            "step",
            "timestamp",
            "datetime",
            "symbol",
            "direction",
            "entry_price",
            "ret_1",
            "mae_1",
            "mfe_1",
            "ret_2",
            "mae_2",
            "mfe_2",
        ]
        assert res.series_frame.height == 9
        assert "trigger_count" in res.series_frame.columns

        # 离散信号 HTML 含月度收益热力图与触发频率分布
        html = run.to_html()
        assert "离散信号月度收益热力图" in html
        assert "heatmap" in html
        assert "触发频率时序分布" in html
        json.dumps(res.to_dict(), allow_nan=False)

    def test_continuous_long_short_step0_drawdown(self):
        # P1-2: 首步多空收益即亏损 -20% 时，long_short_summary[1]["max_drawdown"] 必须反映 -0.20 而非 0.0
        dates = np.arange(4, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        # close 模式下 h=1：step 0 -> step 1，s0(低因子)涨 20%，s1(高因子)持平 -> ls_ret[0] = -0.20
        close = np.array(
            [
                [10.0, 10.0],
                [12.0, 10.0],
                [12.0, 10.0],
                [12.0, 10.0],
            ],
            dtype=np.float64,
        )
        panel = Panel(dates=dates, symbols=["s0", "s1"], open=close, high=close, low=close, close=close)
        sig = np.tile(np.array([1.0, 2.0]), (4, 1))
        res = factor.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
            quantiles=2,
        ).result
        assert res.long_short_summary[1]["max_drawdown"] == pytest.approx(-0.20, abs=1e-12)

    def test_discrete_cross_sectional_clustering(self):
        # 4 只高相关标的在 2 个活跃步同步触发：池化 N=8，独立活跃步 N_eff=2；
        # 步 0 四标的收益均为 +10%，步 1 四标的收益均为 +2%：
        # 池化 std 被人为压小，按步等权聚类 daily_mean=+6%、daily_t 严格低于池化 t_stat
        dates = np.arange(4, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        close = np.array(
            [
                [10.0, 10.0, 10.0, 10.0],
                [11.0, 11.0, 11.0, 11.0],
                [11.22, 11.22, 11.22, 11.22],
                [11.22, 11.22, 11.22, 11.22],
            ],
            dtype=np.float64,
        )
        panel = Panel(
            dates=dates,
            symbols=["s0", "s1", "s2", "s3"],
            open=close,
            high=close,
            low=close,
            close=close,
        )
        sig = np.zeros((4, 4), dtype=np.float64)
        sig[0, :] = 1.0
        sig[1, :] = 1.0
        run = trigger.run(
            sig,
            panel,
            config=EngineConfig(backtest=BacktestConfig(matching_mode="close")),
            horizons=(1,),
        )
        res = run.result
        st1 = res.horizon_stats[1]
        assert st1["n_triggers"] == 8.0
        assert st1["n_active_days"] == 2.0
        assert st1["daily_mean_return"] == pytest.approx(0.06, abs=1e-12)
        expected_daily_std = np.std([0.10, 0.02], ddof=1)
        expected_daily_t = 0.06 / (expected_daily_std / np.sqrt(2.0))
        assert st1["daily_t_stat"] == pytest.approx(expected_daily_t, abs=1e-10)
        assert st1["daily_t_stat"] < st1["t_stat"]
        json_data = json.loads(run.to_json())
        h1_json = json_data["tables"]["horizons"]["1"]
        assert h1_json["active_days"] == 2
        assert h1_json["daily_mean"] == pytest.approx(0.06, abs=1e-12)
        assert h1_json["daily_t"] == pytest.approx(expected_daily_t, abs=1e-10)
        md = run.to_markdown()
        assert "Active Steps" in md and "Step t" in md
        assert "按步聚类 t" in run.to_html()
