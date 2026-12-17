"""
绩效指标、Numba FIFO 交易统计与双受众报表单元测试 (tests/unit/test_metrics_and_report.py)
"""

import json
import numpy as np
import pytest

import cq.engine as cqe
from cq.engine.metrics import (
    compute_drawdown_series,
    fifo_trade_stats_jit,
)
from cq.engine.time_utils import resolve_annualization_factor

DAY_MS = 86_400_000


def _make_panel(n_steps: int = 80, n_symbols: int = 4, seed: int = 11) -> cqe.Panel:
    rng = np.random.default_rng(seed)
    dates = np.arange(n_steps, dtype=np.int64) * DAY_MS + 1_704_067_200_000  # 2024-01-01
    symbols = [f"sh.{600000 + i}" for i in range(n_symbols)]
    rets = rng.normal(0.001, 0.015, size=(n_steps, n_symbols))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.003, size=(n_steps, n_symbols)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    benchmark = 3000.0 * np.cumprod(1.0 + np.mean(rets, axis=1) * 0.8)
    return cqe.Panel(
        dates=dates,
        symbols=symbols,
        open=open_,
        high=high,
        low=low,
        close=close,
        benchmark=benchmark,
    )


class TestAnnualizationAndFifo:
    """显式频率年化因子与 Numba FIFO 双边费用配对测试"""

    def test_resolve_annualization_factor_all_frequencies(self):
        assert resolve_annualization_factor("1d") == 252.0
        assert resolve_annualization_factor("1w") == 52.0
        assert resolve_annualization_factor("1M") == 12.0
        assert resolve_annualization_factor("1m") == 252.0 * 240.0
        assert resolve_annualization_factor("5m") == 252.0 * 48.0
        assert resolve_annualization_factor("15m") == 252.0 * 16.0
        assert resolve_annualization_factor("30m") == 252.0 * 8.0
        assert resolve_annualization_factor("60m") == 252.0 * 4.0
        assert resolve_annualization_factor("1h") == 252.0 * 4.0

    def test_fifo_partial_close_dual_fee_and_consecutive_losses(self):
        # 标的 0：
        # 买 100 @ 10.0 (fee 10 -> 0.1/股)
        # 买 100 @ 12.0 (fee 10 -> 0.1/股)
        # 卖 150 @ 14.0 (fee 15 -> 0.1/股)
        #   FIFO 核销：100*(14-10-0.1-0.1)=380 + 50*(14-12-0.1-0.1)=90 -> 净盈亏 470 (胜)
        # 卖 50 @ 10.0 (fee 5 -> 0.1/股)
        #   FIFO 核销：50*(10-12-0.1-0.1)=-110 (亏，连亏 1)
        # 标的 1：买 100 @ 10 (fee 0)，卖 100 @ 9 (fee 0) -> -100 (亏，连亏 2)
        # 标的 1：买 100 @ 10 (fee 0)，卖 100 @ 10 (fee 0) -> 0 (平，重置连亏)
        sym_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        side = np.array([1, 1, -1, -1, 1, -1, 1, -1], dtype=np.int8)
        shares = np.array([100.0, 100.0, 150.0, 50.0, 100.0, 100.0, 100.0, 100.0])
        price = np.array([10.0, 12.0, 14.0, 10.0, 10.0, 9.0, 10.0, 10.0])
        fee = np.array([10.0, 10.0, 15.0, 5.0, 0.0, 0.0, 0.0, 0.0])

        n_closed, n_wins, n_losses, gp, gl, max_cl, total_pnl = fifo_trade_stats_jit(
            sym_idx, side, shares, price, fee, 2
        )
        assert n_closed == 4
        assert n_wins == 1
        assert n_losses == 2
        assert gp == pytest.approx(470.0)
        assert gl == pytest.approx(210.0)
        assert max_cl == 2
        assert total_pnl == pytest.approx(260.0)

        # 空成交与仅有开仓（无平仓）
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)
        assert fifo_trade_stats_jit(empty_i32, empty_i8, empty_f64, empty_f64, empty_f64, 2)[0] == 0

        open_only = fifo_trade_stats_jit(
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int8),
            np.array([100.0]),
            np.array([10.0]),
            np.array([5.0]),
            1,
        )
        assert open_only[0] == 0


class TestMetricsAndEdgeCases:
    """绩效指标、回撤、破产保护、零交易与基准归因测试"""

    def test_drawdown_recovery_and_bankruptcy_protection(self):
        # 正常回撤并修复：100 -> 120(peak=1) -> 90(trough=2, -25%) -> 110 -> 125(recovery=2步)
        dd, mdd, pk, tr, rec = compute_drawdown_series(np.array([100.0, 120.0, 90.0, 110.0, 125.0]))
        assert mdd == pytest.approx(-0.25)
        assert pk == 1 and tr == 2 and rec == 2
        assert dd[4] == pytest.approx(0.0)

        # 空序列与单调上升（无回撤）
        assert compute_drawdown_series(np.empty(0))[1] == 0.0
        assert compute_drawdown_series(np.array([100.0, 110.0, 120.0]))[1] == 0.0

        # 含 NaN 的净值曲线：NaN 之后的真实回撤不得被静默归零
        dd_nan, mdd_nan, pk_nan, tr_nan, rec_nan = compute_drawdown_series(
            np.array([100.0, 120.0, np.nan, 90.0, 125.0])
        )
        assert mdd_nan == pytest.approx(-0.25)
        assert pk_nan == 1 and tr_nan == 3 and rec_nan == 1
        assert dd_nan[2] == 0.0

        # 破产/负净值保护：不产生复数、除零或符号翻转
        dates = np.arange(4, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        res_bankrupt = cqe.BacktestResult(
            dates=dates,
            symbols=("A",),
            equity_curve=np.array([100.0, 50.0, 0.0, -5.0]),
            cash_curve=np.array([100.0, 50.0, 0.0, -5.0]),
            turnover=np.zeros(4),
            total_fees=5.0,
            initial_cash=100.0,
            matching_mode="open",
        )
        m = cqe.analyze_backtest(res_bankrupt)
        assert m.annualized_return == pytest.approx(-1.0)
        assert m.max_drawdown == pytest.approx(-1.0)
        assert m.max_drawdown_recovery_steps is None
        assert any("破产" in w for w in m.warnings)
        # 严格 JSON 可序列化
        json.dumps(m.to_dict(), allow_nan=False)

    def test_zero_trades_single_bar_and_benchmark_degradation(self):
        # 单 Bar + 零交易
        res_1 = cqe.BacktestResult(
            dates=np.array([1_704_067_200_000], dtype=np.int64),
            symbols=("A",),
            equity_curve=np.array([100_000.0]),
            cash_curve=np.array([100_000.0]),
            turnover=np.array([0.0]),
            total_fees=0.0,
            initial_cash=100_000.0,
            matching_mode="open",
            benchmark=np.array([3000.0]),
        )
        m1 = cqe.analyze_backtest(res_1)
        assert m1.sharpe_ratio == 0.0
        assert m1.annualized_return == 0.0
        assert m1.profit_factor == 0.0
        assert m1.benchmark_metrics is not None
        assert np.isnan(m1.benchmark_metrics["beta"])
        json.dumps(m1.to_dict(), allow_nan=False)

        # 常数基准 + 纯盈利无回撤（sortino=inf, profit_factor=inf）
        dates = np.arange(5, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        res_up = cqe.BacktestResult(
            dates=dates,
            symbols=("A",),
            equity_curve=np.array([100.0, 102.0, 104.0, 106.0, 108.0]),
            cash_curve=np.array([100.0, 102.0, 104.0, 106.0, 108.0]),
            turnover=np.full(5, 0.8),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
            benchmark=np.full(5, 3000.0),
            _trade_steps=np.array([0, 2], dtype=np.int64),
            _trade_sym_idx=np.array([0, 0], dtype=np.int32),
            _trade_side=np.array([1, -1], dtype=np.int8),
            _trade_shares=np.array([10.0, 10.0]),
            _trade_price=np.array([10.0, 11.0]),
            _trade_fee=np.array([0.0, 0.0]),
        )
        m_up = cqe.analyze_backtest(res_up, annualization_factor=252.0, tz="Asia/Shanghai")
        assert np.isinf(m_up.sortino_ratio)
        assert np.isinf(m_up.profit_factor)
        assert m_up.benchmark_metrics is not None
        assert np.isnan(m_up.benchmark_metrics["beta"])
        assert any("换手率" in w for w in m_up.warnings)
        # to_dict 将 inf 转为 None，保证 JSON 合法
        d = m_up.to_dict()
        assert d["sortino_ratio"] is None and d["profit_factor"] is None
        json.dumps(d, allow_nan=False)

        # 非法参数校验
        with pytest.raises(TypeError, match="BacktestResult"):
            cqe.analyze_backtest("bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="risk_free_rate"):
            cqe.analyze_backtest(res_up, risk_free_rate=np.nan)
        with pytest.raises(ValueError, match="annualization_factor"):
            cqe.analyze_backtest(res_up, annualization_factor=0.0)
        with pytest.raises(ValueError, match="benchmark"):
            cqe.analyze_backtest(res_up, benchmark=np.ones(2))

        # 基准含首部与内部 NaN 时，年化收益与超额回撤不得失真
        dates_b = np.arange(6, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        res_b = cqe.BacktestResult(
            dates=dates_b,
            symbols=("A",),
            equity_curve=np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
            cash_curve=np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0]),
            turnover=np.zeros(6),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
        )
        bench_gap = np.array([np.nan, 100.0, np.nan, 125.0, 125.0, 125.0])
        m_gap = cqe.analyze_backtest(res_b, benchmark=bench_gap, annualization_factor=252.0)
        assert m_gap.benchmark_metrics is not None
        assert m_gap.benchmark_metrics["benchmark_return"] == pytest.approx(0.25)
        # 策略净值不变、基准从 100 涨至 125 -> 相对净值从 1.0 跌至 0.8 -> 超额回撤 -20%
        assert m_gap.benchmark_metrics["excess_max_drawdown"] == pytest.approx(-0.20)
        # 显式传入 benchmark 时（即使 result.benchmark 为 None），HTML 净值图也必须绘制基准曲线
        html_gap = cqe.backtest_to_html(res_b, m_gap)
        assert "基准净值" in html_gap
        assert "基准归因" in html_gap


class TestReportsMarkdownAndHtml:
    """Markdown 与离线内联 SVG HTML 报表生成测试"""

    def test_backtest_markdown_and_html_with_benchmark_and_heatmap(self, tmp_path):
        panel = _make_panel(n_steps=75, n_symbols=4)
        score = np.full(panel.shape, np.nan)
        score[5:] = panel.adj_close[5:] / panel.adj_close[:-5] - 1.0
        w = cqe.top_k_weights(score, k=2, rebalance_every=5)
        res = cqe.backtest_weights(w, panel, initial_cash=500_000.0)
        metrics = cqe.analyze_backtest(res)

        md = cqe.backtest_to_markdown(res, metrics, title="Momentum <Test>")
        assert "## Momentum <Test>" in md
        assert "### 核心绩效" in md
        assert "### 交易配对统计 (FIFO)" in md
        assert "### 基准归因" in md
        assert "### 分年绩效" in md

        out_file = tmp_path / "sub" / "bt.html"
        html = cqe.backtest_to_html(res, metrics, path=out_file, title="Momentum <Test>")
        assert out_file.exists()
        assert out_file.read_text(encoding="utf-8") == html
        assert "Momentum &lt;Test&gt;" in html
        assert "<svg " in html and "<polyline " in html and "<polygon " in html
        assert "月度收益热力图" in html
        assert "基准归因" in html
        # 零外部 CDN / script 依赖
        assert "http://" not in html and "https://" not in html and "<script" not in html

    def test_signal_html_continuous_and_discrete_modes(self, tmp_path):
        panel = _make_panel(n_steps=40, n_symbols=5)
        # 连续因子 HTML
        cont_sig = np.full(panel.shape, np.nan)
        cont_sig[3:] = panel.adj_close[3:] / panel.adj_close[:-3] - 1.0
        sig_cont = cqe.analyze_signal(cont_sig, panel, mode="continuous", horizons=(1, 5), quantiles=3)
        p_cont = tmp_path / "sig_cont.html"
        html_cont = cqe.signal_to_html(sig_cont, path=p_cont, title="Cont Factor")
        assert p_cont.exists()
        assert "IC / RankIC 衰减统计" in html_cont
        assert "多空累计净值" in html_cont
        assert "<svg " in html_cont

        # 离散事件 HTML
        disc_sig = np.zeros(panel.shape, dtype=np.float64)
        disc_sig[5, 0] = 1.0
        disc_sig[12, 1] = -1.0
        sig_disc = cqe.analyze_signal(disc_sig, panel, mode="discrete", horizons=(1, 5))
        html_disc = cqe.signal_to_html(sig_disc, title="Disc Event")
        assert "离散事件远期收益与 MAE/MFE" in html_disc
        assert "http://" not in html_disc and "https://" not in html_disc

        with pytest.raises(TypeError, match="SignalResult"):
            cqe.signal_to_html("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BacktestResult"):
            cqe.backtest_to_markdown("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="PerformanceMetrics"):
            cqe.backtest_to_markdown(
                cqe.BacktestResult(
                    dates=np.array([1_704_067_200_000], dtype=np.int64),
                    symbols=("A",),
                    equity_curve=np.array([100.0]),
                    cash_curve=np.array([100.0]),
                    turnover=np.array([0.0]),
                    total_fees=0.0,
                    initial_cash=100.0,
                    matching_mode="open",
                ),
                metrics="bad",  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="BacktestResult"):
            cqe.backtest_to_html("bad")  # type: ignore[arg-type]

        # T=1 单点 SVG 渲染为 <circle>；T=600 长序列降采样正常渲染
        res_t1 = cqe.BacktestResult(
            dates=np.array([1_704_067_200_000], dtype=np.int64),
            symbols=("A",),
            equity_curve=np.array([100.0]),
            cash_curve=np.array([100.0]),
            turnover=np.array([0.0]),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
        )
        assert "<circle " in cqe.backtest_to_html(res_t1)

        dates_600 = np.arange(600, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        eq_600 = np.linspace(100.0, 150.0, 600)
        eq_600[301] = 80.0
        res_600 = cqe.BacktestResult(
            dates=dates_600,
            symbols=("A",),
            equity_curve=eq_600,
            cash_curve=eq_600,
            turnover=np.zeros(600),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
        )
        html_600 = cqe.backtest_to_html(res_600)
        assert "<polyline " in html_600


class TestExactFinancialFormulasAndTimezone:
    """P0-5 / P1-2 / P1-3 / P1-4: 精确金融公式数值校验、跨年首日回撤、时区一致与 close 首步回撤"""

    def test_exact_ratios_capm_and_risk_free_rate(self):
        # 构造解析可算的策略与基准收益率序列：rb = [0.02, -0.01, 0.03, -0.02, 0.01]，rs = 2*rb + 0.005
        rb = np.array([0.02, -0.01, 0.03, -0.02, 0.01], dtype=np.float64)
        rs = 2.0 * rb + 0.005
        equity = 100.0 * np.concatenate(([1.0], np.cumprod(1.0 + rs)))
        bench = 1000.0 * np.concatenate(([1.0], np.cumprod(1.0 + rb)))
        dates = np.arange(equity.size, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        rf = 0.02
        ann = 252.0
        rf_step = rf / ann

        res = cqe.BacktestResult(
            dates=dates,
            symbols=("A",),
            equity_curve=equity,
            cash_curve=equity,
            turnover=np.zeros(equity.size),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
            benchmark=bench,
            config={"freq": "1d", "tz": "UTC"},
        )
        m = cqe.analyze_backtest(res, risk_free_rate=rf)

        # 手工解析真值
        exp_std = float(np.std(rs, ddof=1))
        exp_ann_vol = exp_std * np.sqrt(ann)
        excess_r = rs - rf_step
        exp_sharpe = float(np.mean(excess_r) / exp_std * np.sqrt(ann))
        downside = np.minimum(excess_r, 0.0)
        exp_sortino = float(np.mean(excess_r) / np.sqrt(np.mean(downside * downside)) * np.sqrt(ann))
        exp_total_ret = float(equity[-1] / 100.0 - 1.0)
        exp_ann_ret = float((1.0 + exp_total_ret) ** (ann / 5.0) - 1.0)
        exp_mdd = float(compute_drawdown_series(equity)[1])
        exp_calmar = exp_ann_ret / abs(exp_mdd)
        exp_beta = 2.0
        exp_alpha = float(((np.mean(rs) - rf_step) - exp_beta * (np.mean(rb) - rf_step)) * ann)
        diff_r = rs - rb
        exp_ir = float(np.mean(diff_r) / np.std(diff_r, ddof=1) * np.sqrt(ann))

        assert m.annualized_volatility == pytest.approx(exp_ann_vol, abs=1e-12)
        assert m.sharpe_ratio == pytest.approx(exp_sharpe, abs=1e-12)
        assert m.sortino_ratio == pytest.approx(exp_sortino, abs=1e-12)
        assert m.calmar_ratio == pytest.approx(exp_calmar, abs=1e-12)
        assert m.benchmark_metrics is not None
        assert m.benchmark_metrics["beta"] == pytest.approx(exp_beta, abs=1e-12)
        assert m.benchmark_metrics["alpha"] == pytest.approx(exp_alpha, abs=1e-12)
        assert m.benchmark_metrics["information_ratio"] == pytest.approx(exp_ir, abs=1e-12)

    def test_cross_year_first_day_drawdown_and_tz_consistent_dates(self):
        # Asia/Shanghai 零点对应 UTC 前一天 16:00：2023-12-29 00:00+08 与 2024-01-01 00:00+08
        from cq.engine.time_utils import parse_date_to_ms

        dates = np.array(
            [
                parse_date_to_ms("2023-12-29T00:00:00+08:00"),
                parse_date_to_ms("2024-01-01T00:00:00+08:00"),
                parse_date_to_ms("2024-01-02T00:00:00+08:00"),
            ],
            dtype=np.int64,
        )
        res = cqe.BacktestResult(
            dates=dates,
            symbols=("A",),
            equity_curve=np.array([100.0, 90.0, 90.0]),
            cash_curve=np.array([100.0, 90.0, 90.0]),
            turnover=np.zeros(3),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
            config={"freq": "1d", "tz": "Asia/Shanghai"},
        )
        m = cqe.analyze_backtest(res)
        # 日期展示与分年归属严格一致（均按 Asia/Shanghai）
        assert m.start_date == "2023-12-29"
        assert m.end_date == "2024-01-02"
        assert m.max_drawdown_end == "2024-01-01"
        assert len(m.yearly_returns) == 2
        assert m.yearly_returns[1]["year"] == 2024
        assert m.yearly_returns[1]["return"] == pytest.approx(-0.10)
        # P1-2: 2024 年首日跳空下跌 -10% 不得漏算为 0% 回撤
        assert m.yearly_returns[1]["max_drawdown"] == pytest.approx(-0.10)

        # 非法 tz 包装为 ValueError
        with pytest.raises(ValueError, match="时区"):
            cqe.analyze_backtest(res, tz="Bad/Timezone")

    def test_close_mode_day0_drawdown_and_signal_to_markdown(self):
        # P1-4: close 模式首根 Bar 成交扣费导致 equity[0] < initial_cash，应计入最大回撤
        dates = np.arange(3, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        res = cqe.BacktestResult(
            dates=dates,
            symbols=("A",),
            equity_curve=np.array([98.0, 99.0, 100.0]),
            cash_curve=np.array([98.0, 99.0, 100.0]),
            turnover=np.zeros(3),
            total_fees=2.0,
            initial_cash=100.0,
            matching_mode="close",
        )
        m = cqe.analyze_backtest(res)
        assert m.max_drawdown == pytest.approx(-0.02)
        assert m.drawdown_series.size == 3
        assert m.drawdown_series[0] == pytest.approx(-0.02)

        # P2-1: signal_to_markdown 顶层报表入口（自定义标题替换首行，不产生双 ## 标题）
        panel = _make_panel(n_steps=20, n_symbols=4)
        sig = np.zeros(panel.shape)
        sig[5, 0] = 1.0
        sig_res = cqe.analyze_signal(sig, panel, mode="discrete", horizons=(1, 5))
        md_custom = cqe.signal_to_markdown(sig_res, title="Custom Signal")
        assert md_custom.startswith("## Custom Signal\n")
        assert "## Signal Analysis" not in md_custom
        md_default = cqe.signal_to_markdown(sig_res)
        assert md_default.startswith("## Signal Analysis (discrete)\n")
        with pytest.raises(TypeError, match="SignalResult"):
            cqe.signal_to_markdown({"not": "signal"})  # type: ignore[arg-type]
