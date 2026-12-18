"""
双路线回测引擎与共享撮合内核单元测试 (tests/unit/test_backtest.py)
"""

import numpy as np
import polars as pl
import pytest

import cq.engine as cqe
from cq.engine.kernel import execute_bar_orders_jit, execute_trade_jit

DAY_MS = 86_400_000


def _make_panel(
    n_steps: int = 12,
    n_symbols: int = 3,
    *,
    with_volume: bool = True,
    with_amount: bool = False,
    with_benchmark: bool = False,
    seed: int = 42,
) -> cqe.Panel:
    rng = np.random.default_rng(seed)
    dates = np.arange(n_steps, dtype=np.int64) * DAY_MS + 1_704_067_200_000
    symbols = [f"sh.{600000 + i}" for i in range(n_symbols)]

    rets = rng.normal(0.002, 0.015, size=(n_steps, n_symbols))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(n_steps, n_symbols)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99

    volume = np.full((n_steps, n_symbols), 1_000_000.0) if with_volume else None
    amount = (close * volume) if (with_amount and volume is not None) else None
    benchmark = np.linspace(3000.0, 3300.0, n_steps) if with_benchmark else None

    return cqe.Panel(
        dates=dates,
        symbols=symbols,
        open=open_,
        high=high,
        low=low,
        close=close,
        adj_factors=np.full((n_steps, n_symbols), 1.5, dtype=np.float64),
        volume=volume,
        amount=amount,
        benchmark=benchmark,
    )


class TestExecuteTradeJit:
    """共享单笔撮合内核物理规则与边界分支验证"""

    def test_buy_and_sell_fees_slippage_lot_size_and_odd_lot_liquidation(self):
        pos = np.zeros(2, dtype=np.float64)
        avail = np.zeros(2, dtype=np.float64)
        avg = np.zeros(2, dtype=np.float64)

        # 买入：价格 10.0，滑点 1% -> 成交价 10.1；请求 250 股 -> 整手 200 股；佣金 2020*0.0003=0.606 < 5 -> 5.0
        filled, price, fee, cash = execute_trade_jit(
            10_000.0, pos, avail, avg, 0, 1, 250.0, 10.0,
            True, True, 100_000.0, 0.0003, 5.0, 0.0005, 0.01, 100, 0.1, True,
        )
        assert filled == 200.0
        assert price == pytest.approx(10.1)
        assert fee == pytest.approx(5.0)
        assert cash == pytest.approx(10_000.0 - 200.0 * 10.1 - 5.0)
        assert pos[0] == 200.0
        assert avail[0] == 0.0  # T+1 当日不可卖
        assert avg[0] == pytest.approx(10.1)

        # T+1 同日尝试卖出应被拦截
        f2, _, _, cash2 = execute_trade_jit(
            cash, pos, avail, avg, 0, -1, 200.0, 10.0,
            True, True, 100_000.0, 0.0003, 5.0, 0.0005, 0.01, 100, 0.1, True,
        )
        assert f2 == 0.0
        assert cash2 == cash

        # 模拟次日解冻，并人为制造零股 150 股验证零股整笔清仓
        pos[0] = 150.0
        avail[0] = 150.0
        # 部分卖出 120 股 -> 向下取整为 100 股
        f3, p3, fee3, cash3 = execute_trade_jit(
            cash, pos, avail, avg, 0, -1, 120.0, 10.0,
            True, True, 100_000.0, 0.0003, 5.0, 0.0005, 0.01, 100, 0.1, True,
        )
        assert f3 == 100.0
        assert p3 == pytest.approx(9.9)
        assert fee3 == pytest.approx(5.0 + 100.0 * 9.9 * 0.0005)
        assert pos[0] == 50.0
        assert avail[0] == 50.0

        # 剩余 50 股零股全卖 -> 允许整笔卖清并重置 avg_costs
        f4, p4, fee4, cash4 = execute_trade_jit(
            cash3, pos, avail, avg, 0, -1, 50.0, 10.0,
            True, True, 100_000.0, 0.0003, 5.0, 0.0005, 0.01, 100, 0.1, True,
        )
        assert f4 == 50.0
        assert p4 == pytest.approx(9.9)
        assert fee4 == pytest.approx(5.0 + 50.0 * 9.9 * 0.0005)
        assert pos[0] == 0.0
        assert avail[0] == 0.0
        assert avg[0] == 0.0
        assert cash4 == pytest.approx(cash3 + 50.0 * 9.9 - fee4)

    def test_edge_cases_and_rejection_guards(self):
        pos = np.array([100.0], dtype=np.float64)
        avail = np.array([100.0], dtype=np.float64)
        avg = np.array([10.0], dtype=np.float64)

        # 非法请求量 / 非法价格 / 无效 side
        assert execute_trade_jit(1000.0, pos, avail, avg, 0, 1, 0.0, 10.0, True, True, np.nan, 0.0, 0.0, 0.0, 0.0, 1, 0.0, False)[0] == 0.0
        assert execute_trade_jit(1000.0, pos, avail, avg, 0, 1, 10.0, np.nan, True, True, np.nan, 0.0, 0.0, 0.0, 0.0, 1, 0.0, False)[0] == 0.0
        assert execute_trade_jit(1000.0, pos, avail, avg, 0, 0, 10.0, 10.0, True, True, np.nan, 0.0, 0.0, 0.0, 0.0, 1, 0.0, False)[0] == 0.0

        # 不可买 / 不可卖 / 现金不足 min_commission / 现金不足一手
        assert execute_trade_jit(1000.0, pos, avail, avg, 0, 1, 10.0, 10.0, False, True, np.nan, 0.0, 0.0, 0.0, 0.0, 1, 0.0, False)[0] == 0.0
        assert execute_trade_jit(1000.0, pos, avail, avg, 0, -1, 10.0, 10.0, True, False, np.nan, 0.0, 0.0, 0.0, 0.0, 1, 0.0, False)[0] == 0.0
        assert execute_trade_jit(5.0, pos, avail, avg, 0, 1, 10.0, 10.0, True, True, np.nan, 0.0003, 5.0, 0.0, 0.0, 1, 0.0, False)[0] == 0.0
        assert execute_trade_jit(500.0, pos, avail, avg, 0, 1, 100.0, 10.0, True, True, np.nan, 0.0, 0.0, 0.0, 0.0, 100, 0.0, False)[0] == 0.0

        # 成交量上限截断（买 & 卖）
        f_buy, _, _, _ = execute_trade_jit(
            100_000.0, pos, avail, avg, 0, 1, 500.0, 10.0,
            True, True, 2000.0, 0.0, 0.0, 0.0, 0.0, 100, 0.1, False,
        )
        assert f_buy == 200.0  # 2000 * 0.1 = 200

        # 卖出量上限截断至不足一手（50 股 < 100，且 < avail=300），应向下取整为 0
        f_sell, _, _, _ = execute_trade_jit(
            100_000.0, pos, avail, avg, 0, -1, 300.0, 10.0,
            True, True, 500.0, 0.0, 0.0, 0.0, 0.0, 100, 0.1, False,
        )
        assert f_sell == 0.0

        # 成交量 == 0.0 且 max_volume_ratio > 0 时必须拦截买与卖
        f_buy_zero_vol, _, _, _ = execute_trade_jit(
            100_000.0, pos, avail, avg, 0, 1, 500.0, 10.0,
            True, True, 0.0, 0.0, 0.0, 0.0, 0.0, 100, 0.1, False,
        )
        assert f_buy_zero_vol == 0.0
        f_sell_zero_vol, _, _, _ = execute_trade_jit(
            100_000.0, pos, avail, avg, 0, -1, 100.0, 10.0,
            True, True, 0.0, 0.0, 0.0, 0.0, 0.0, 100, 0.1, False,
        )
        assert f_sell_zero_vol == 0.0

        # 空挂单直接返回空数组
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_f64 = np.empty(0, dtype=np.float64)
        res = execute_bar_orders_jit(
            1000.0, pos, avail, avg, empty_i8, empty_i32, empty_f64,
            np.array([10.0]), np.array([10.0]), np.array([True]), np.array([True]),
            empty_f64, False, 0.0, 0.0, 0.0, 0.0, 1, 0.0, False,
        )
        assert res[0] == 1000.0 and res[3].size == 0


class TestBacktestWeights:
    """路线 A（目标权重矩阵）核心行为与边界验证"""

    def test_nan_hold_vs_zero_liquidate_and_sell_before_buy(self):
        dates = np.arange(5, dtype=np.int64) * DAY_MS
        prices = np.full((5, 2), 10.0)
        panel = cqe.Panel(
            dates=dates,
            symbols=["A", "B"],
            open=prices,
            high=prices,
            low=prices,
            close=prices,
        )
        # t=0: 全仓买 A; t=1: 全 NaN(Hold); t=2: 清仓 A 并全仓买 B（验证先卖后买）; t=3: 清仓 B
        w = np.full((5, 2), np.nan)
        w[0] = [1.0, 0.0]
        w[2] = [0.0, 1.0]
        w[3] = [0.0, 0.0]

        res = cqe.backtest.weights(
            w, panel,
            config=cqe.BacktestConfig(
                initial_cash=100_000.0,
                matching_mode="open",
                commission_rate=0.0,
                min_commission=0.0,
                stamp_duty_rate=0.0,
                slippage=0.0,
                lot_size=100,
                max_volume_ratio=0.0,
                enable_t1=True,
            ),
        ).result
        # t=0: 无交易；t=1: 执行 w[0] 买 A 10000 股；t=2: w[1] 全 NaN 维持持仓；
        # t=3: 执行 w[2] 先卖 A 得 100000 再买 B 10000 股；t=4: 执行 w[3] 清仓 B
        assert res.positions_history is not None
        np.testing.assert_allclose(res.positions_history[0], [0.0, 0.0])
        np.testing.assert_allclose(res.positions_history[1], [10000.0, 0.0])
        np.testing.assert_allclose(res.positions_history[2], [10000.0, 0.0])
        np.testing.assert_allclose(res.positions_history[3], [0.0, 10000.0])
        np.testing.assert_allclose(res.positions_history[4], [0.0, 0.0])
        assert res.turnover[1] == pytest.approx(0.5)
        assert res.turnover[2] == pytest.approx(0.0)
        assert res.turnover[3] == pytest.approx(1.0)
        assert res.turnover[4] == pytest.approx(0.5)
        assert res.n_trades == 4
        assert res.trades.height == 4
        assert list(res.trades["side"]) == [1, -1, 1, -1]
        assert res.total_return == pytest.approx(0.0)

    def test_normalize_guard_and_validation_errors(self):
        panel = _make_panel(n_steps=4, n_symbols=2)
        over_w = np.full((4, 2), 0.8)

        with pytest.raises(ValueError, match="normalize=True"):
            cqe.backtest.weights(over_w, panel, normalize=False)

        over_w_copy = over_w.copy()
        cfg_no_pos = cqe.BacktestConfig(record_positions=False)
        res = cqe.backtest.weights(over_w, panel, config=cfg_no_pos, normalize=True).result
        assert res.positions_history is None
        assert res.config["normalize"] is True
        # 验证 normalize=True 不篡改调用方原数组，且与显式归一化 [0.5, 0.5] 结果完全一致
        np.testing.assert_array_equal(over_w, over_w_copy)
        res_ref = cqe.backtest.weights(np.full((4, 2), 0.5), panel, config=cfg_no_pos, normalize=False).result
        np.testing.assert_allclose(res.equity_curve, res_ref.equity_curve, rtol=0.0, atol=1e-9)
        assert res.trades.equals(res_ref.trades)

        # 各类非法输入 Fail-Fast
        with pytest.raises(TypeError, match="Panel"):
            cqe.backtest.weights(over_w, "not_panel")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BacktestConfig"):
            cqe.backtest.weights(over_w, panel, config="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="initial_cash"):
            cqe.BacktestConfig(initial_cash=0.0)
        with pytest.raises(ValueError, match="matching_mode"):
            cqe.BacktestConfig(matching_mode="vwap")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="commission_rate"):
            cqe.BacktestConfig(commission_rate=-0.01)
        with pytest.raises(ValueError, match="min_commission"):
            cqe.BacktestConfig(min_commission=-1.0)
        with pytest.raises(ValueError, match="stamp_duty_rate"):
            cqe.BacktestConfig(stamp_duty_rate=-0.01)
        with pytest.raises(ValueError, match="slippage"):
            cqe.BacktestConfig(slippage=1.0)
        with pytest.raises(ValueError, match="lot_size"):
            cqe.BacktestConfig(lot_size=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_volume_ratio"):
            cqe.BacktestConfig(max_volume_ratio=-0.1)
        with pytest.raises(TypeError, match="enable_t1"):
            cqe.BacktestConfig(enable_t1=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="形状"):
            cqe.backtest.weights(np.zeros((3, 2)), panel)
        with pytest.raises(TypeError, match="实数"):
            cqe.backtest.weights(np.zeros((4, 2), dtype=np.complex128), panel)
        with pytest.raises(ValueError, match="inf"):
            bad = np.zeros((4, 2))
            bad[0, 0] = np.inf
            cqe.backtest.weights(bad, panel)
        with pytest.raises(ValueError, match="负权重"):
            bad = np.zeros((4, 2))
            bad[0, 0] = -0.1
            cqe.backtest.weights(bad, panel)

    def test_asymmetric_masks_suspended_valuation_and_dynamic_buffer_growth(self):
        # 40 个时间步 * 10 标的交替全换仓 -> 超过初始 256 缓冲，触发 _grow_trade_buffers
        panel = _make_panel(n_steps=45, n_symbols=10, with_volume=False, with_benchmark=True)
        w = np.zeros(panel.shape, dtype=np.float64)
        for t in range(panel.n_steps):
            if t % 2 == 0:
                w[t, :5] = 0.2
            else:
                w[t, 5:] = 0.2

        res = cqe.backtest.weights(w, panel, config=cqe.BacktestConfig(lot_size=1, enable_t1=True)).result
        assert res.n_trades > 320
        assert res.benchmark is not None
        assert res.trades.height == res.n_trades

        # 非对称涨跌停掩码：涨停不可买但可卖；跌停不可卖但可买
        dates = np.arange(4, dtype=np.int64) * DAY_MS
        px = np.full((4, 1), 10.0)
        can_buy = np.array([[True], [False], [True], [True]])
        can_sell = np.array([[True], [True], [False], [True]])
        p2 = cqe.Panel(dates=dates, symbols=["A"], open=px, high=px, low=px, close=px, can_buy=can_buy, can_sell=can_sell)
        w2 = np.array([[1.0], [1.0], [0.0], [0.0]])
        # close 模式：t=0 买成功；t=2 尝试清仓但 can_sell[2]=False 被拦；t=3 清仓成功
        r2 = cqe.backtest.weights(
            w2, p2,
            config=cqe.BacktestConfig(
                matching_mode="close", commission_rate=0.0, min_commission=0.0, stamp_duty_rate=0.0, slippage=0.0
            ),
        ).result
        assert r2.positions_history is not None
        assert r2.positions_history[0, 0] > 0.0
        assert r2.positions_history[2, 0] == r2.positions_history[0, 0]
        assert r2.positions_history[3, 0] == 0.0

        # 全零权重空交易明细表与逐 Bar 净值表 schema 验证
        r_empty = cqe.backtest.weights(np.zeros((4, 1)), p2).result
        assert r_empty.n_trades == 0
        assert r_empty.trades.height == 0
        assert r_empty.trades.columns == [
            "step",
            "timestamp",
            "datetime",
            "symbol",
            "side",
            "shares",
            "price",
            "fee",
            "value",
        ]
        ef = r_empty.equity_frame
        assert ef.height == 4
        assert ef.columns == [
            "step",
            "timestamp",
            "datetime",
            "equity",
            "cash",
            "exposure",
            "turnover",
            "holding_count",
            "top5_weight",
            "benchmark",
        ]
        assert ef["benchmark"].null_count() == 4
        assert r2.trades["datetime"].dtype == pl.String and r2.trades.height == 2

        # 持仓标的 close 全为 NaN 时（ffill_close 为 NaN），净值应回退至 avg_costs 而非归零
        open_nan_c = np.full((3, 1), 10.0)
        close_nan_c = np.full((3, 1), np.nan)
        p_nan_c = cqe.Panel(
            dates=np.arange(3, dtype=np.int64) * DAY_MS,
            symbols=["A"],
            open=open_nan_c,
            high=open_nan_c,
            low=open_nan_c,
            close=close_nan_c,
            can_buy=np.ones((3, 1), dtype=np.bool_),
            can_sell=np.ones((3, 1), dtype=np.bool_),
        )
        r_nan_c = cqe.backtest.weights(
            np.array([[1.0], [1.0], [1.0]]),
            p_nan_c,
            config=cqe.BacktestConfig(
                initial_cash=100_000.0,
                matching_mode="open",
                commission_rate=0.0,
                min_commission=0.0,
                stamp_duty_rate=0.0,
                slippage=0.0,
            ),
        ).result
        np.testing.assert_allclose(r_nan_c.equity_curve, [100_000.0, 100_000.0, 100_000.0])

        # enable_t1=False 允许买入后立即卖出（无次日解冻限制）
        r_t0 = cqe.backtest.weights(
            np.array([[1.0], [0.0], [1.0], [0.0]]),
            p2,
            config=cqe.BacktestConfig(
                matching_mode="close",
                enable_t1=False,
                commission_rate=0.0,
                min_commission=0.0,
                stamp_duty_rate=0.0,
                slippage=0.0,
            ),
        ).result
        assert r_t0.positions_history is not None
        assert r_t0.positions_history[0, 0] > 0.0
        assert r_t0.positions_history[1, 0] == 0.0


class TestWeightHelpers:
    """top_k_weights 与 signals_to_weights 工具函数测试"""

    def test_top_k_weights(self):
        score = np.array([
            [1.0, 3.0, 2.0, np.nan],
            [4.0, 1.0, 2.0, 3.0],
            [np.nan, np.nan, np.nan, np.nan],
            [2.0, 2.0, 1.0, 0.0],
        ])
        w = cqe.backtest.top_k_weights(score, k=2, rebalance_every=2, ascending=False)
        np.testing.assert_allclose(w[0], [0.0, 0.5, 0.5, 0.0])
        assert np.all(np.isnan(w[1]))  # 非调仓日 Hold
        np.testing.assert_allclose(w[2], [0.0, 0.0, 0.0, 0.0])  # 全 NaN 调仓日清仓
        assert np.all(np.isnan(w[3]))

        # ascending=True + 并列稳定排序
        w_asc = cqe.backtest.top_k_weights(score, k=2, rebalance_every=1, ascending=True)
        np.testing.assert_allclose(w_asc[0], [0.5, 0.0, 0.5, 0.0])
        np.testing.assert_allclose(w_asc[3], [0.0, 0.0, 0.5, 0.5])

        with pytest.raises(ValueError):
            cqe.backtest.top_k_weights(np.array([1.0, 2.0]), k=1)
        with pytest.raises(TypeError):
            cqe.backtest.top_k_weights(np.array([["a"]]), k=1)
        with pytest.raises(ValueError):
            cqe.backtest.top_k_weights(score, k=0)
        with pytest.raises(ValueError):
            cqe.backtest.top_k_weights(score, k=1, rebalance_every=0)
        with pytest.raises(ValueError, match="inf"):
            bad_s = score.copy()
            bad_s[0, 0] = np.inf
            cqe.backtest.top_k_weights(bad_s, k=1)

    def test_signals_to_weights(self):
        sig = np.array([
            [1.0, 0.0, 2.0, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 3.0, 2.0, 4.0],
        ])
        w = cqe.backtest.signals_to_weights(sig, max_positions=2)
        # 第 0 行：index 0(1.0) 与 2(2.0) 入选等权；index 1 -> 0.0；index 3 保持 NaN
        assert w[0, 0] == pytest.approx(0.5)
        assert w[0, 1] == pytest.approx(0.0)
        assert w[0, 2] == pytest.approx(0.5)
        assert np.isnan(w[0, 3])
        assert np.all(np.isnan(w[1]))
        np.testing.assert_allclose(w[2], [0.0, 0.0, 0.0, 0.0])
        # 第 3 行：max_positions=2 选最大的 index 3(4.0) 与 index 1(3.0)
        np.testing.assert_allclose(w[3], [0.0, 0.5, 0.0, 0.5])

        # 布尔信号支持
        w_bool = cqe.backtest.signals_to_weights(np.array([[True, False], [False, True]]))
        np.testing.assert_allclose(w_bool, [[1.0, 0.0], [0.0, 1.0]])

        with pytest.raises(ValueError):
            cqe.backtest.signals_to_weights(np.array([1, 0]))
        with pytest.raises(TypeError):
            cqe.backtest.signals_to_weights(np.array([["x"]]))
        with pytest.raises(ValueError):
            cqe.backtest.signals_to_weights(sig, max_positions=0)
        with pytest.raises(ValueError, match="inf"):
            bad_sig = sig.copy()
            bad_sig[0, 0] = -np.inf
            cqe.backtest.signals_to_weights(bad_sig)


class TestDualRouteParityAndBarContext:
    """双路线 100% 一致性对拍测试与 BarContext 完整覆盖"""

    @pytest.mark.parametrize("matching_mode", ["open", "close"])
    def test_weights_and_strategy_exact_bit_for_bit_parity(self, matching_mode: str):
        panel = _make_panel(n_steps=25, n_symbols=5, with_volume=True, seed=123)
        # 注入停牌缺口，验证两路线在停牌回退估值与跳过交易上也 100% 一致
        open_ = panel.open.copy()
        close_ = panel.close.copy()
        can_buy = panel.can_buy.copy()
        can_sell = panel.can_sell.copy()
        open_[7, 2] = np.nan
        close_[7, 2] = np.nan
        can_buy[7, 2] = False
        can_sell[7, 2] = False
        panel = cqe.Panel(
            dates=panel.dates,
            symbols=panel.symbols,
            open=open_,
            high=panel.high,
            low=panel.low,
            close=close_,
            volume=panel.volume,
            can_buy=can_buy,
            can_sell=can_sell,
        )

        # 构造周期性轮动权重（含全 NaN Hold 行、局部 NaN、0.0 清仓、现金竞争买入）
        rng = np.random.default_rng(99)
        scores = rng.standard_normal(panel.shape)
        weights = cqe.backtest.top_k_weights(scores, k=3, rebalance_every=3)
        weights[15, :] = 0.0  # 强制全清仓

        common_cfg = cqe.BacktestConfig(
            initial_cash=500_000.0,
            matching_mode=matching_mode,
            commission_rate=0.0003,
            min_commission=5.0,
            stamp_duty_rate=0.0005,
            slippage=0.0005,
            lot_size=100,
            max_volume_ratio=0.1,
            enable_t1=True,
        )

        res_w = cqe.backtest.weights(weights, panel, config=common_cfg).result

        def on_bar(ctx: cqe.BarContext) -> None:
            row = weights[ctx.step]
            if not np.any(np.isfinite(row)):
                return
            # 故意逆序提交，验证 _pack_pending_orders 按 sym_idx 升序对齐
            for i in range(ctx.n_symbols - 1, -1, -1):
                if np.isfinite(row[i]):
                    ctx.order_target_percent(ctx.symbols[i], float(row[i]))

        res_s = cqe.backtest.strategy(on_bar, panel, config=common_cfg).result

        np.testing.assert_allclose(res_s.equity_curve, res_w.equity_curve, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(res_s.cash_curve, res_w.cash_curve, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(res_s.turnover, res_w.turnover, rtol=0.0, atol=1e-12)
        assert res_s.positions_history is not None and res_w.positions_history is not None
        np.testing.assert_allclose(res_s.positions_history, res_w.positions_history, rtol=0.0, atol=1e-12)
        assert res_s.total_fees == pytest.approx(res_w.total_fees, rel=0.0, abs=1e-9)
        assert res_s.n_trades == res_w.n_trades
        assert res_s.trades.equals(res_w.trades)

    def test_bar_context_orders_properties_and_tri_modal_access(self):
        base = _make_panel(n_steps=6, n_symbols=2, with_volume=True, with_amount=True)
        ev_df = pl.DataFrame({
            "timestamp": [int(base.dates[1]), int(base.dates[3])],
            "symbol": ["sh.600000", "sh.600001"],
            "tag": ["e1", "e2"],
        })
        fld_df = pl.DataFrame({
            "symbol": ["sh.600000", "sh.600001"],
            "industry": ["bank", "tech"],
        })
        panel = cqe.Panel(
            dates=base.dates,
            symbols=base.symbols,
            open=base.open,
            high=base.high,
            low=base.low,
            close=base.close,
            adj_factors=base.adj_factors,
            volume=base.volume,
            amount=base.amount,
            extra={
                "pe": np.ones(base.shape),
                "regime": np.arange(base.n_steps, dtype=np.float64),
            },
        ).add_event("news", ev_df).add_field("info", fld_df)

        observed = {}

        def on_bar(ctx: cqe.BarContext) -> None:
            # 验证基础与 matrix/events/fields 容器属性访问（所有行情/掩码视图统一为 [:step+1] 只读切片）
            t1 = ctx.step + 1
            assert ctx.dates.shape == (t1,)
            assert ctx.symbol_idx("sh.600000") == 0
            assert ctx.open.shape == (t1, 2) and ctx.high.shape == (t1, 2) and ctx.low.shape == (t1, 2)
            assert ctx.close.shape == (t1, 2)
            assert ctx.adj_open.shape == (t1, 2) and ctx.adj_high.shape == (t1, 2) and ctx.adj_low.shape == (t1, 2)
            assert ctx.adj_close.shape == (t1, 2)
            assert ctx.volume is not None and ctx.volume.shape == (t1, 2)
            assert ctx.amount is not None and ctx.amount.shape == (t1, 2)
            assert ctx.can_buy.shape == (t1, 2) and ctx.can_sell.shape == (t1, 2)
            assert ctx["pe"].shape == (t1, 2)
            assert ctx["pe", -1].shape == (2,)
            assert ctx["pe", -1, "sh.600000"] == 1.0
            assert ctx["regime", -1] == float(ctx.step)
            assert ctx["close", -1, "sh.600000"] == float(panel.close[ctx.step, 0])
            assert ctx.fields["info"].query(symbol="sh.600000")["industry"].to_list() == ["bank"]
            assert ctx.fields["info"].query(industry="tech")["symbol"].to_list() == ["sh.600001"]
            assert ctx.events["news"].n_steps == t1

            if ctx.step == 1:
                observed["ev_all"] = ctx.events["news"].at(-1)
                observed["ev_sym"] = ctx.events["news"].at_symbol(-1, "sh.600000")
                # 同 Bar 连续 buy 累加 + buy(0) 忽略
                ctx.buy("sh.600000", 100)
                ctx.buy(0, 200)
                ctx.buy(0, 0)
            elif ctx.step == 2:
                # 观察上一 Bar 挂单已成交（open 模式在 step=2 开盘成交）
                observed["pos_s2"] = ctx.position("sh.600000")
                observed["avail_s2"] = ctx.available_position(0)
                observed["avg_s2"] = float(ctx.avg_costs[0])
                ctx.order_target_value("sh.600001", 20_000.0)
            elif ctx.step == 3:
                # 同 Bar sell 累加
                ctx.sell("sh.600000", 100)
                ctx.sell(0, 100)
                ctx.sell(0, 0)
            elif ctx.step == 4:
                ctx.order_target_amount(0, 0.0)
                ctx.order_target_value(1, 0.0)

        res = cqe.backtest.strategy(
            on_bar, panel, config=cqe.BacktestConfig(initial_cash=100_000.0, matching_mode="open", enable_t1=True)
        ).result
        assert "sh.600000" in observed["ev_all"]
        assert len(observed["ev_sym"]) == 1
        assert observed["pos_s2"] == 300.0
        assert observed["avail_s2"] == 0.0
        assert observed["avg_s2"] > 0.0
        assert res.positions_history is not None
        assert res.positions_history[-1, 0] == 0.0
        assert res.positions_history[-1, 1] == 0.0

    def test_strategy_error_handling_and_no_volume_panel(self):
        panel = _make_panel(n_steps=3, n_symbols=2, with_volume=False, with_amount=False)

        with pytest.raises(TypeError, match="可调用"):
            cqe.backtest.strategy("not_callable", panel)  # type: ignore[arg-type]

        def check_errors(ctx: cqe.BarContext) -> None:
            assert ctx.volume is None and ctx.amount is None
            with pytest.raises(KeyError):
                _ = ctx["missing"]
            with pytest.raises(KeyError):
                _ = ctx["volume"]
            with pytest.raises(KeyError):
                _ = ctx[123]
            with pytest.raises(KeyError):
                _ = ctx.events["missing"]
            with pytest.raises(KeyError):
                _ = ctx.fields["missing"]
            with pytest.raises(KeyError):
                _ = ctx.matrix["missing"]
            with pytest.raises(TypeError):
                ctx.buy(True, 100)  # type: ignore[arg-type]
            with pytest.raises(IndexError):
                ctx.buy(99, 100)
            with pytest.raises(KeyError):
                ctx.buy("unknown", 100)
            with pytest.raises(TypeError):
                ctx.buy(1.5, 100)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                ctx.buy(0, -10)
            with pytest.raises(ValueError):
                ctx.sell(0, -10)
            with pytest.raises(ValueError):
                ctx.order_target_amount(0, -1)
            with pytest.raises(ValueError):
                ctx.order_target_value(0, -1)
            with pytest.raises(ValueError):
                ctx.order_target_percent(0, -0.1)

        res = cqe.backtest.strategy(check_errors, panel, config=cqe.BacktestConfig(record_positions=False)).result
        assert res.positions_history is None
        assert res.n_trades == 0
        assert res.total_return == pytest.approx(0.0)

        # 同 Bar 冲突/抵消挂单语义验证：buy(100) + sell(100) 自动撤销，order_target_* 后接 buy 覆盖
        def cancel_and_override(ctx: cqe.BarContext) -> None:
            if ctx.step == 0:
                ctx.buy(0, 100)
                ctx.sell(0, 100)  # 抵消为 0，撤销挂单
                ctx.order_target_percent(1, 0.5)
                ctx.buy(1, 200)  # 覆盖先前的 order_target_percent
            elif ctx.step == 1:
                ctx.sell(1, 100)
                ctx.buy(1, 100)  # 反向抵消为 0

        res_co = cqe.backtest.strategy(cancel_and_override, panel, config=cqe.BacktestConfig(matching_mode="open")).result
        assert res_co.positions_history is not None
        assert res_co.positions_history[1, 0] == 0.0
        assert res_co.positions_history[1, 1] == 200.0
        assert res_co.positions_history[2, 1] == 200.0

    def test_intraday_minute_bars_t1_calendar_day_rollover(self):
        """回归测试：日内分钟线在同自然日内严格受 T+1 限制，仅在跨自然日后解冻可卖"""
        day1_0930 = 1_704_072_600_000  # 2024-01-01 01:30:00 UTC (09:30 CST)
        min_ms = 60_000
        dates = np.array([
            day1_0930,
            day1_0930 + min_ms,
            day1_0930 + 2 * min_ms,
            day1_0930 + DAY_MS,  # 次日 09:30
        ], dtype=np.int64)
        px = np.full((4, 1), 10.0)
        panel = cqe.Panel(dates=dates, symbols=["A"], open=px, high=px, low=px, close=px)

        # close 模式：t=0(Day1 09:30) 买；t=1(Day1 09:31) 尝试清仓 -> 同日 T+1 拦截；
        # t=2(Day1 09:32) 仍同日 -> 拦截；t=3(Day2 09:30) 跨日解冻 -> 清仓成功
        w = np.array([[1.0], [0.0], [0.0], [0.0]])
        cfg_t1 = cqe.BacktestConfig(
            matching_mode="close", enable_t1=True,
            commission_rate=0.0, min_commission=0.0, stamp_duty_rate=0.0, slippage=0.0,
        )
        r_w = cqe.backtest.weights(w, panel, config=cfg_t1).result
        assert r_w.positions_history is not None
        assert r_w.positions_history[0, 0] > 0.0
        assert r_w.positions_history[1, 0] == r_w.positions_history[0, 0]
        assert r_w.positions_history[2, 0] == r_w.positions_history[0, 0]
        assert r_w.positions_history[3, 0] == 0.0

        # 路线 B 同样严格一致
        def on_bar(ctx: cqe.BarContext) -> None:
            ctx.order_target_percent(0, float(w[ctx.step, 0]))

        r_s = cqe.backtest.strategy(on_bar, panel, config=cfg_t1).result
        assert r_s.positions_history is not None
        np.testing.assert_array_equal(r_s.positions_history, r_w.positions_history)
        assert r_s.trades.equals(r_w.trades)

    def test_minimal_1x1_panel_and_extra_with_nan(self):
        """回归测试：T=1, N=1 最小维度双路线回测 + BarContext 读取含 NaN 的 extra 字段"""
        px = np.array([[10.0]])
        panel = cqe.Panel(
            dates=np.array([1_704_067_200_000], dtype=np.int64),
            symbols=["A"],
            open=px,
            high=px,
            low=px,
            close=px,
            extra={"factor": np.array([[np.nan]])},
        )
        w = np.array([[0.5]])
        for mode in ("open", "close"):
            cfg_m = cqe.BacktestConfig(matching_mode=mode)
            rw = cqe.backtest.weights(w, panel, config=cfg_m).result
            seen_nan = []

            def on_bar(ctx: cqe.BarContext) -> None:
                seen_nan.append(bool(np.isnan(ctx["factor", -1, 0])))
                seen_nan.append(bool(np.isnan(ctx["factor"][0, 0])))
                ctx.order_target_percent(0, 0.5)

            rs = cqe.backtest.strategy(on_bar, panel, config=cfg_m).result
            assert seen_nan == [True, True]
            np.testing.assert_allclose(rs.equity_curve, rw.equity_curve, rtol=0.0, atol=1e-9)
            assert rs.trades.equals(rw.trades)

    def test_order_target_weights_parity_and_hybrid_override(self):
        """验证 BarContext.order_target_weights 与 backtest_weights 100% 一致及混合覆盖语义"""
        panel = _make_panel(n_steps=15, n_symbols=4, with_volume=True, seed=77)
        rng = np.random.default_rng(77)
        weights = cqe.backtest.top_k_weights(rng.standard_normal(panel.shape), k=2, rebalance_every=3)
        weights[9, :] = 0.0

        cfg_open = cqe.BacktestConfig(matching_mode="open")
        res_w = cqe.backtest.weights(weights, panel, config=cfg_open).result
        res_s = cqe.backtest.strategy(
            lambda ctx: ctx.order_target_weights(weights[ctx.step]),
            panel,
            config=cfg_open,
        ).result
        np.testing.assert_allclose(res_s.equity_curve, res_w.equity_curve, rtol=0.0, atol=1e-9)
        assert res_s.trades.equals(res_w.trades)

        # 混合挂单覆盖语义与参数校验
        def hybrid_bar(ctx: cqe.BarContext) -> None:
            if ctx.step == 0:
                # 先零散下单，再被批量权重覆盖其中一只，再用零散单覆盖另一只
                ctx.buy(0, 100)
                ctx.buy(1, 200)
                ctx.order_target_weights(np.array([0.4, np.nan, 0.3, np.nan]))
                ctx.order_target_weights(np.array([np.nan, np.nan, 0.25, np.nan]))
                ctx.order_target_amount(2, 500.0)
                # 全 NaN 跳过无副作用
                ctx.order_target_weights(np.full(4, np.nan))
            elif ctx.step == 1:
                with pytest.raises(ValueError, match="1D"):
                    ctx.order_target_weights(np.zeros((2, 2)))
                with pytest.raises(ValueError, match="inf"):
                    ctx.order_target_weights(np.array([np.inf, 0.0, 0.0, 0.0]))
                with pytest.raises(ValueError, match="负数"):
                    ctx.order_target_weights(np.array([-0.1, 0.0, 0.0, 0.0]))

        res_h = cqe.backtest.strategy(hybrid_bar, panel, config=cfg_open).result
        assert res_h.positions_history is not None
        assert res_h.positions_history[1, 1] == 200.0
        assert res_h.positions_history[1, 2] == 500.0
        assert res_h.positions_history[1, 0] > 0.0


class TestCorporateActionConfigAndGuards:
    """P0-1 除权权益调整与 FIFO 归一化、P1-7 零股防负现金、BacktestConfig SSOT 与双路线校验对齐"""

    def test_corporate_action_split_continuity_and_fifo_pnl_both_routes(self):
        # 构造 10 送 10 除权场景：t=0..2 原始价 20（factor=1），t=3..4 原始价 10 -> 11（factor=2，后复权 20 -> 22）
        dates = np.arange(5, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        raw_p = np.array([[20.0], [20.0], [20.0], [10.0], [11.0]])
        factors = np.array([[1.0], [1.0], [1.0], [2.0], [2.0]])
        panel = cqe.Panel(
            dates=dates,
            symbols=["sh.600000"],
            open=raw_p,
            high=raw_p,
            low=raw_p,
            close=raw_p,
            adj_factors=factors,
        )
        cfg = cqe.BacktestConfig(
            initial_cash=20_000.0,
            matching_mode="open",
            commission_rate=0.0,
            min_commission=0.0,
            stamp_duty_rate=0.0,
            slippage=0.0,
            lot_size=100,
            enable_t1=True,
        )
        # t=0 发出满仓信号 -> t=1 开盘以 20 元买 1000 股 -> t=3 除权自动扩股至 2000 股（净值仍为 20,000）
        # -> t=3 发出清仓信号 -> t=4 开盘以 11 元卖 2000 股得 22,000（真实盈利 +2,000）
        w = np.full((5, 1), np.nan)
        w[0, 0] = 1.0
        w[3, 0] = 0.0

        run_w = cqe.backtest.weights(w, panel, config=cfg)
        res_w = run_w.result
        assert res_w.equity_curve[1] == pytest.approx(20_000.0)
        assert res_w.equity_curve[3] == pytest.approx(20_000.0)  # 除权日净值连续，绝不腰斩
        assert res_w.equity_curve[4] == pytest.approx(22_000.0)
        assert res_w.positions_history is not None
        assert res_w.positions_history[2, 0] == pytest.approx(1000.0)
        assert res_w.positions_history[3, 0] == pytest.approx(2000.0)
        assert res_w.positions_history[4, 0] == pytest.approx(0.0)

        m_w = run_w.metrics
        assert m_w.n_closed_trades == 1
        assert m_w.win_rate == pytest.approx(1.0)
        assert m_w.total_realized_pnl == pytest.approx(2_000.0)

        # 路线 B 事件策略必须 100% 一致
        def on_bar(ctx: cqe.BarContext) -> None:
            if ctx.step == 0:
                ctx.order_target_percent("sh.600000", 1.0)
            elif ctx.step == 3:
                ctx.order_target_percent("sh.600000", 0.0)

        run_s = cqe.backtest.strategy(on_bar, panel, config=cfg)
        np.testing.assert_allclose(run_s.result.equity_curve, res_w.equity_curve)
        assert run_s.metrics.total_realized_pnl == pytest.approx(2_000.0)

    def test_sell_tiny_odd_lot_clamps_fee_to_prevent_negative_cash(self):
        # P1-7: cash=0 卖出极小额零股（成交额 2.0 < min_commission=5.0），实收费用封顶为 2.0，new_cash == 0.0
        pos = np.array([10.0])
        avail = np.array([10.0])
        avg = np.array([0.2])
        filled, fprice, fee, new_cash = execute_trade_jit(
            0.0, pos, avail, avg, 0, -1, 10.0, 0.2,
            True, True, np.nan, 0.0003, 5.0, 0.0005, 0.0, 100, 0.0, True,
        )
        assert filled == pytest.approx(10.0)
        assert fprice == pytest.approx(0.2)
        assert fee == pytest.approx(2.0)
        assert new_cash == pytest.approx(0.0)
        assert pos[0] == 0.0

    def test_backtest_config_ssot_and_strategy_overweight_guards(self):
        cfg = cqe.BacktestConfig.from_dict(
            {"initial_cash": 500_000.0, "freq": "1w", "tz": "Asia/Shanghai", "enable_t1": False}
        )
        assert cfg.to_dict()["freq"] == "1w"
        with pytest.raises(ValueError, match="未知配置键"):
            cqe.BacktestConfig.from_dict({"unknown_param": 1})

        panel = _make_panel(n_steps=6, n_symbols=3)
        # BarContext.cash / portfolio_value 在 open 与 close 模式下均准确暴露
        observed = []

        def on_bar_obs(ctx: cqe.BarContext) -> None:
            observed.append((ctx.step, ctx.cash, ctx.portfolio_value))
            if ctx.step == 0:
                ctx.order_target_percent(0, 0.5)

        res_open = cqe.backtest.strategy(on_bar_obs, panel, config=cfg).result
        assert observed[0][1] == pytest.approx(500_000.0)
        assert observed[0][2] == pytest.approx(500_000.0)
        assert observed[1][1] == pytest.approx(res_open.cash_curve[1])
        assert observed[1][2] == pytest.approx(res_open.equity_curve[1])

        # 双路线一致性：strategy 超仓单股/多股/复数数组均立即抛错
        with pytest.raises(ValueError, match="不能超过 1.0"):
            cqe.backtest.strategy(lambda ctx: ctx.order_target_percent(0, 1.2), panel, config=cfg)
        with pytest.raises(ValueError, match="目标权重之和"):
            cqe.backtest.strategy(
                lambda ctx: ctx.order_target_weights(np.array([0.6, 0.6, 0.0])), panel, config=cfg
            )
        with pytest.raises(TypeError, match="实数数值数组"):
            cqe.backtest.strategy(
                lambda ctx: ctx.order_target_weights(np.array([0.2 + 1j, 0.0, 0.0])),
                panel,
                config=cfg,
            )

        def multi_overweight(ctx: cqe.BarContext) -> None:
            ctx.order_target_percent(0, 0.6)
            ctx.order_target_percent(1, 0.6)

        cfg_close = cqe.BacktestConfig.from_dict({**cfg.to_dict(), "matching_mode": "close"})
        with pytest.raises(ValueError, match="目标权重总和"):
            cqe.backtest.strategy(multi_overweight, panel, config=cfg_close)

    def test_suspended_ex_dividend_day_maintains_exact_equity_continuity(self):
        # P0 回归：t=2 为 10 送 10 除权日（adj_factor 1.0 -> 2.0）且标的停牌（open/close 均 NaN），
        # t=3 复牌于 10.5（相对除权参考价 10.0 涨 5%）。验证停牌除权日净值严格守恒（零 +100% 虚增）
        dates = np.arange(4, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        raw_open = np.array([[20.0, 10.0], [20.0, 10.0], [np.nan, 10.0], [10.5, 10.0]])
        raw_close = np.array([[20.0, 10.0], [20.0, 10.0], [np.nan, 10.0], [10.5, 10.0]])
        adj_factors = np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
        panel = cqe.Panel(
            dates=dates,
            symbols=["SPLIT", "CASH_LIKE"],
            open=raw_open,
            high=raw_close,
            low=raw_open,
            close=raw_close,
            adj_factors=adj_factors,
        )
        # ffill_close 在停牌除权日已折算为 10.0
        assert panel.ffill_close[2, 0] == pytest.approx(10.0)

        # t=0 发出 50% 买 SPLIT 信号 -> t=1 开盘以 20.0 买入 2500 股（市值 50k，现金 50k）；
        # t=1 发出买 CASH_LIKE 25% 信号（SPLIT Hold）-> t=2 开盘 SPLIT 停牌除权，exec_equity 必须仍为 100k
        weights = np.full((4, 2), np.nan)
        weights[0] = [0.5, 0.0]
        weights[1] = [np.nan, 0.25]
        cfg = cqe.BacktestConfig(
            initial_cash=100_000.0,
            matching_mode="open",
            commission_rate=0.0,
            min_commission=0.0,
            stamp_duty_rate=0.0,
            slippage=0.0,
            lot_size=100,
            enable_t1=False,
        )
        res_w = cqe.backtest.weights(weights, panel, config=cfg).result
        # t=0: 100k, t=1: 100k, t=2 (停牌除权): 严格 100k, t=3 (复牌 10.5, 5000股=52.5k + 25k + 25k = 102.5k)
        np.testing.assert_allclose(res_w.equity_curve, [100_000.0, 100_000.0, 100_000.0, 102_500.0])

        def on_bar(ctx: cqe.BarContext) -> None:
            if ctx.step == 0:
                ctx.order_target_percent("SPLIT", 0.5)
            elif ctx.step == 1:
                ctx.order_target_percent("CASH_LIKE", 0.25)

        res_s = cqe.backtest.strategy(on_bar, panel, config=cfg).result
        np.testing.assert_allclose(res_s.equity_curve, res_w.equity_curve)

    def test_t1_unlock_respects_non_utc_timezone(self):
        # 2024-01-01 23:30 UTC (北京 2024-01-02 07:30) 买入，
        # 2024-01-02 00:30 UTC (北京 2024-01-02 08:30) 尝试卖出：
        # UTC 下已跨自然日可卖；Asia/Shanghai 下仍属同日被 T+1 冻结；
        # 2024-01-02 16:30 UTC (北京 2024-01-03 00:30) 跨北京自然日后成功卖出。
        t0 = 1_704_151_800_000  # 2024-01-01 23:30:00 UTC
        t1 = t0 + 3_600_000     # 2024-01-02 00:30:00 UTC
        t2 = t0 + 17 * 3_600_000  # 2024-01-02 16:30:00 UTC (2024-01-03 00:30 CST)
        dates = np.array([t0, t1, t2], dtype=np.int64)
        p = np.full((3, 1), 10.0)
        panel = cqe.Panel(dates=dates, symbols=["A"], open=p, high=p, low=p, close=p)
        weights = np.array([[0.5], [0.0], [0.0]])
        base = dict(
            initial_cash=100_000.0,
            matching_mode="close",
            commission_rate=0.0,
            min_commission=0.0,
            stamp_duty_rate=0.0,
            slippage=0.0,
            enable_t1=True,
        )
        res_utc = cqe.backtest.weights(weights, panel, config=cqe.BacktestConfig(**base, tz="UTC")).result
        res_cst = cqe.backtest.weights(
            weights, panel, config=cqe.BacktestConfig(**base, tz="Asia/Shanghai")
        ).result
        # UTC 在 step=1 已清仓；Asia/Shanghai 在 step=1 仍持仓，step=2 才清仓
        assert res_utc.positions_history[1, 0] == 0.0
        assert res_cst.positions_history[1, 0] == pytest.approx(5_000.0)
        assert res_cst.positions_history[2, 0] == 0.0

    def test_backtest_config_and_bar_context_strict_validation(self):
        with pytest.raises(ValueError, match="initial_cash"):
            cqe.BacktestConfig(initial_cash=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="无效的 IANA 时区"):
            cqe.BacktestConfig(tz="Invalid/Timezone")
        with pytest.raises(TypeError, match="Mapping"):
            cqe.BacktestConfig.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

        panel = _make_panel(n_steps=4, n_symbols=2)
        with pytest.raises(TypeError, match="BacktestConfig"):
            cqe.backtest.weights(np.full((4, 2), np.nan), panel, config={"freq": "1d"})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BacktestConfig"):
            cqe.backtest.strategy(lambda ctx: None, panel, config={"freq": "1d"})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="有限非负实数"):
            cqe.backtest.strategy(lambda ctx: ctx.buy(0, True), panel)  # type: ignore[arg-type]
