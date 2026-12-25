"""
绩效指标、Numba FIFO 交易统计与双受众报表单元测试 (tests/unit/test_metrics_and_report.py)
"""

import json
import numpy as np
import polars as pl
import pytest

import cq.engine as cqe
from cq.engine.metrics import (
    analyze_backtest,
    compute_drawdown_series,
    fifo_trade_stats_jit,
)
from cq.engine.metrics.core import _compute_fifo_and_trade_stats
from cq.engine.report import (
    backtest_to_html,
    backtest_to_markdown,
    factor_to_html,
    factor_to_json,
    factor_to_markdown,
    trigger_to_html,
    trigger_to_json,
    trigger_to_markdown,
)
from cq.engine.time_utils import parse_date_to_ms, resolve_annualization_factor, ts_to_iso_str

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
        trade_steps = np.array([0, 1, 3, 5, 1, 4, 6, 8], dtype=np.int64)
        sym_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        side = np.array([1, 1, -1, -1, 1, -1, 1, -1], dtype=np.int8)
        shares = np.array([100.0, 100.0, 150.0, 50.0, 100.0, 100.0, 100.0, 100.0])
        price = np.array([10.0, 12.0, 14.0, 10.0, 10.0, 9.0, 10.0, 10.0])
        fee = np.array([10.0, 10.0, 15.0, 5.0, 0.0, 0.0, 0.0, 0.0])

        (
            n_closed,
            n_wins,
            n_losses,
            n_be,
            gp,
            gl,
            max_cw,
            max_cl,
            total_pnl,
            rt_sym,
            rt_entry_step,
            rt_exit_step,
            rt_shares,
            rt_entry_price,
            rt_exit_price,
            rt_fee,
            rt_pnl,
            rt_ret,
        ) = fifo_trade_stats_jit(trade_steps, sym_idx, side, shares, price, fee, 2)
        assert n_closed == 4
        assert n_wins == 1
        assert n_losses == 2
        assert n_be == 1
        assert gp == pytest.approx(470.0)
        assert gl == pytest.approx(210.0)
        assert max_cw == 1
        assert max_cl == 2
        assert total_pnl == pytest.approx(260.0)
        assert rt_sym.size == n_closed
        assert rt_pnl[0] == pytest.approx(470.0)
        # 首笔平仓核销 100@step0 + 50@step1 -> 加权平均 entry_step = round(50/150) = 0
        assert rt_entry_step[0] == 0 and rt_exit_step[0] == 3
        assert rt_fee[0] == pytest.approx(30.0)
        # entry_cost = 100*10 + 50*12 + 15 = 1615 -> return_pct = 470 / 1615
        assert rt_ret[0] == pytest.approx(470.0 / 1615.0)

        # 空成交与仅有开仓（无平仓）
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)
        assert (
            fifo_trade_stats_jit(
                empty_i64, empty_i32, empty_i8, empty_f64, empty_f64, empty_f64, 2
            )[0]
            == 0
        )

        open_only = fifo_trade_stats_jit(
            np.array([0], dtype=np.int64),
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
        m = analyze_backtest(res_bankrupt)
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
        m1 = analyze_backtest(res_1)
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
        m_up = analyze_backtest(res_up)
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
            analyze_backtest("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="ReportConfig"):
            analyze_backtest(res_up, config="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="risk_free_rate"):
            analyze_backtest(res_up, risk_free_rate=np.nan)
        with pytest.raises(ValueError, match="benchmark"):
            analyze_backtest(res_up, benchmark=np.ones(2))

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
        m_gap = analyze_backtest(res_b, benchmark=bench_gap)
        assert m_gap.benchmark_metrics is not None
        assert m_gap.benchmark_metrics["benchmark_return"] == pytest.approx(0.25)
        # 策略净值不变、基准从 100 涨至 125 -> 相对净值从 1.0 跌至 0.8 -> 超额回撤 -20%
        assert m_gap.benchmark_metrics["excess_max_drawdown"] == pytest.approx(-0.20)
        # 显式传入 benchmark 时（即使 result.benchmark 为 None），HTML 净值图也必须绘制基准曲线
        html_gap = backtest_to_html(res_b, m_gap)
        assert "基准净值" in html_gap
        assert "基准归因" in html_gap


class TestReportsMarkdownAndHtml:
    """Markdown 与离线内联 SVG HTML 报表生成测试"""

    def test_backtest_markdown_and_html_with_benchmark_and_heatmap(self, tmp_path):
        panel = _make_panel(n_steps=75, n_symbols=4)
        score = np.full(panel.shape, np.nan)
        score[5:] = panel.adj_close[5:] / panel.adj_close[:-5] - 1.0
        w = cqe.backtest.top_k_weights(score, k=2, rebalance_every=5)
        bt_run = cqe.backtest.weights(
            w,
            panel,
            config=cqe.EngineConfig(backtest=cqe.BacktestConfig(initial_cash=500_000.0)),
        )

        md = bt_run.to_markdown(title="Momentum <Test>")
        assert "## Momentum <Test>" in md
        assert "### 核心绩效" in md
        assert "### 交易配对统计 (FIFO)" in md
        assert "### 基准归因" in md
        assert "### 分年绩效" in md

        out_file = tmp_path / "sub" / "bt.html"
        html = bt_run.to_html(path=out_file, title="Momentum <Test>")
        assert out_file.exists()
        assert out_file.read_text(encoding="utf-8") == html
        assert "Momentum &lt;Test&gt;" in html
        assert "<svg " in html and "<polyline " in html and "<polygon " in html
        assert "月度收益热力图" in html
        assert "基准归因" in html
        assert "年化换手 (单边)" in html
        assert "累计手续费曲线" in html
        assert "平仓回合 MAE vs MFE 极值散点图" in html
        assert "卖出时机评估 (Exit Timing" in html
        assert "后续中位收益" in html
        assert "标的已实现盈亏贡献榜" in html
        assert "累计费用" in html
        assert "执行截断与风控统计" in html
        assert "均笔 / 占毛利" in md and "均笔 / 占毛利" in html
        assert 'role="tablist"' in html and 'id="panel-overview"' in html
        # 零外部 CDN 依赖（允许离线内联 <script> 与 Markdown 摘要脚本块）
        assert "http://" not in html and "https://" not in html

    def test_factor_and_trigger_html_reports(self, tmp_path):
        panel = _make_panel(n_steps=40, n_symbols=5)
        # 连续因子 HTML
        cont_sig = np.full(panel.shape, np.nan)
        cont_sig[3:] = panel.adj_close[3:] / panel.adj_close[:-3] - 1.0
        fac_run = cqe.factor.run(cont_sig, panel, horizons=(1, 5), quantiles=3)
        fac_res = fac_run.result
        p_cont = tmp_path / "fac.html"
        html_cont = fac_run.to_html(path=p_cont, title="Cont Factor")
        assert p_cont.exists()
        assert "多周期 IC / RankIC 与多空总表" in html_cont
        assert "多周期分层单期均值收益" in html_cont
        assert "Top 分组纯多头超额" in html_cont
        assert "多空与 Top 超额累计净值" in html_cont
        assert "分组累计净值曲线" in html_cont
        assert "因子值全样本分布摘要" in html_cont
        assert "P01 / P05 / P25 / P50 / P75 / P95 / P99" in fac_run.to_markdown(title="Cont Factor")
        assert "<svg " in html_cont

        # 离散事件 HTML（含多空双向拆分与分色曲线）
        disc_sig = np.zeros(panel.shape, dtype=np.float64)
        disc_sig[5, 0] = 1.0
        disc_sig[12, 1] = -1.0
        trig_run = cqe.trigger.run(disc_sig, panel, horizons=(1, 5))
        trig_res = trig_run.result
        md_disc = trig_run.to_markdown(title="Disc Event")
        html_disc = trig_run.to_html(title="Disc Event")
        assert "离散事件远期收益与 MAE/MFE" in html_disc
        assert "多空方向拆分" in md_disc and "多空方向拆分" in html_disc
        assert "有效间隔样本" in md_disc
        assert "做多触发" in html_disc and "做空触发" in html_disc
        assert "可交易过滤:" in html_disc and "覆盖率:" in html_disc
        assert "事件研究路径" in html_disc
        assert "可交易过滤拦截诊断" in html_disc
        assert "http://" not in html_disc and "https://" not in html_disc

        # 强类型隔离校验：factor_to_* 拒绝 TriggerResult，trigger_to_* 拒绝 FactorResult
        with pytest.raises(TypeError, match="FactorResult"):
            factor_to_html(trig_res)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="TriggerResult"):
            trigger_to_html(fac_res)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="FactorResult"):
            factor_to_json("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="TriggerResult"):
            trigger_to_json("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="BacktestResult"):
            backtest_to_markdown("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="PerformanceMetrics"):
            backtest_to_markdown(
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
            backtest_to_html("bad")  # type: ignore[arg-type]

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
        assert "<circle " in backtest_to_html(res_t1)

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
        html_600 = backtest_to_html(res_600)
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
        m = analyze_backtest(res, risk_free_rate=rf)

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

        # P1-7: 新增指标精确解析真值校验
        exp_down_vol = float(np.sqrt(np.mean(downside * downside)) * np.sqrt(ann))
        exp_var95 = float(np.percentile(rs, 5.0))
        exp_cvar95 = float(np.mean(rs[rs <= exp_var95]))
        exp_te = float(np.std(diff_r, ddof=1) * np.sqrt(ann))
        exp_excess_wr = float(np.mean(rs > rb))
        assert m.downside_volatility == pytest.approx(exp_down_vol, abs=1e-12)
        assert m.daily_var_95 == pytest.approx(exp_var95, abs=1e-12)
        assert m.daily_cvar_95 == pytest.approx(exp_cvar95, abs=1e-12)
        # step 3 见顶后 step 4 跌 -3.5%、step 5 涨 +2.5% 仍未创出新高 -> 连续水下 2 步
        assert m.max_underwater_steps == 2
        assert m.benchmark_metrics["tracking_error"] == pytest.approx(exp_te, abs=1e-12)
        assert m.benchmark_metrics["excess_win_rate"] == pytest.approx(exp_excess_wr, abs=1e-12)

    def test_cross_year_first_day_drawdown_and_tz_consistent_dates(self):
        # Asia/Shanghai 零点对应 UTC 前一天 16:00：2023-12-29 00:00+08 与 2024-01-01 00:00+08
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
        m = analyze_backtest(res)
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
            cqe.BacktestConfig(tz="Bad/Timezone")

    def test_close_mode_day0_drawdown_and_trigger_to_markdown(self):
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
        m = analyze_backtest(res)
        assert m.max_drawdown == pytest.approx(-0.02)
        assert m.drawdown_series.size == 3
        assert m.drawdown_series[0] == pytest.approx(-0.02)

        # trigger / factor 报表入口与类型校验
        panel = _make_panel(n_steps=20, n_symbols=4)
        sig = np.zeros(panel.shape)
        sig[5, 0] = 1.0
        trig_run = cqe.trigger.run(sig, panel, horizons=(1, 5))
        md_custom = trig_run.to_markdown(title="Custom Trigger")
        assert md_custom.startswith("## Custom Trigger\n")
        assert "## Trigger Signal Report" not in md_custom
        md_default = trig_run.to_markdown()
        assert md_default.startswith("## Trigger Signal Report\n")
        with pytest.raises(TypeError, match="TriggerResult"):
            trigger_to_markdown({"not": "trigger"})  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="FactorResult"):
            factor_to_markdown(trig_run.result)  # type: ignore[arg-type]


class TestV21MetricsConfigAndBundles:
    """v2.1.0 新增指标、MFE/ExitTiming、round_trips、ReportConfig 开关与 Bundle 归档测试"""

    def test_mfe_exit_timing_round_trips_and_metrics_config_toggles(self):
        # 手工构造可解析验证的 12 步行情：
        # step 0 发信号买 -> step 1 open=10 买入；step 2 high=15；step 3 open=12 卖出
        # MFE_gain = 15 - 10 = 5, 实际获利 = 12 - 10 = 2 -> efficiency = 0.4
        # Exit Timing: step 3 卖出价 12，step 4 close=13.2 (+10%), step 5 close=10.8 (-10%)
        n_steps = 12
        dates = np.arange(n_steps, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        open_ = np.full((n_steps, 1), 10.0)
        close = np.full((n_steps, 1), 10.0)
        high = np.full((n_steps, 1), 10.0)
        low = np.full((n_steps, 1), 10.0)

        open_[1, 0] = 10.0
        high[2, 0] = 15.0
        open_[3, 0] = 12.0
        # P1-1: open 模式下 step 3 开盘即卖出，step 3 盘中飙升 high=25 发生在离场之后，绝不能污染 MFE
        high[3, 0] = 25.0
        close[3, 0] = 12.0
        close[4, 0] = 13.2
        close[5, 0] = 10.8

        panel = cqe.Panel(dates=dates, symbols=["sh.600000"], open=open_, high=high, low=low, close=close)
        w = np.full((n_steps, 1), np.nan)
        w[0, 0] = 1.0  # step 1 open 买入
        w[2, 0] = 0.0  # step 3 open 卖出

        bt_run = cqe.backtest.weights(
            w,
            panel,
            config=cqe.EngineConfig(
                backtest=cqe.BacktestConfig(
                    initial_cash=10_000.0,
                    commission_rate=0.0,
                    slippage=0.0,
                    enable_t1=False,
                )
            ),
        )
        m_full = bt_run.analyze(config=cqe.EngineConfig())
        assert m_full.n_closed_trades == 1
        assert m_full.avg_trade_efficiency == pytest.approx(0.4, abs=1e-12)
        assert m_full.median_trade_efficiency == pytest.approx(0.4, abs=1e-12)
        assert m_full.exit_timing is not None
        assert m_full.exit_timing["horizon_steps"] == list(range(1, 11))
        assert m_full.exit_timing["n_valid_trades"] == 1
        assert m_full.exit_timing["mean_returns"][0] == pytest.approx(0.10, abs=1e-12)
        assert m_full.exit_timing["mean_returns"][1] == pytest.approx(-0.10, abs=1e-12)
        assert m_full.exit_timing["win_rates"][:2] == [1.0, 0.0]
        assert m_full.round_trips.height == 1
        assert m_full.round_trips["holding_steps"].to_list() == [2]
        assert m_full.symbol_attribution[0]["symbol"] == "sh.600000"
        assert m_full.total_realized_pnl + m_full.unrealized_pnl == pytest.approx(
            m_full.final_equity - m_full.initial_cash, abs=1e-6
        )

        # P1-1: close 模式下 step 0 收盘买入，step 0 盘中高点 high=30 发生在入场之前，绝不能污染 MFE
        high_c = np.full((n_steps, 1), 10.0)
        high_c[0, 0] = 30.0
        high_c[1, 0] = 15.0
        close_c = np.full((n_steps, 1), 10.0)
        close_c[0, 0] = 10.0
        close_c[2, 0] = 12.0
        panel_c = cqe.Panel(
            dates=dates, symbols=["sh.600000"], open=close_c, high=high_c, low=close_c, close=close_c
        )
        w_c = np.full((n_steps, 1), np.nan)
        w_c[0, 0] = 1.0  # step 0 close 买
        w_c[2, 0] = 0.0  # step 2 close 卖
        bt_c_run = cqe.backtest.weights(
            w_c,
            panel_c,
            config=cqe.EngineConfig(
                backtest=cqe.BacktestConfig(
                    initial_cash=10_000.0,
                    matching_mode="close",
                    commission_rate=0.0,
                    slippage=0.0,
                    enable_t1=False,
                )
            ),
        )
        assert bt_c_run.metrics.avg_trade_efficiency == pytest.approx(0.4, abs=1e-12)

    def test_report_config_toggles_dark_theme_json_and_bundles(self, tmp_path):
        panel = _make_panel(n_steps=80, n_symbols=4, seed=21)
        score = np.full(panel.shape, np.nan)
        score[5:] = panel.adj_close[5:] / panel.adj_close[:-5] - 1.0
        w = cqe.backtest.top_k_weights(score, k=2, rebalance_every=5)
        bt_run = cqe.backtest.weights(
            w,
            panel,
            config=cqe.EngineConfig(backtest=cqe.BacktestConfig(initial_cash=200_000.0)),
        )
        bt = bt_run.result
        m = bt_run.metrics

        # JSON 统一 4 段顶层信封校验 (metadata / metrics / tables / warnings)
        j_str = bt_run.to_json()
        env = json.loads(j_str)
        assert set(env.keys()) == {"metadata", "metrics", "tables", "warnings"}
        assert env["metadata"]["version"] == {"schema": "1.0", "engine": cqe.__version__}
        assert env["metadata"]["type"] == "backtest"
        assert "created_at" in env["metadata"]
        assert env["metadata"]["n_steps"] == 80
        assert env["metrics"]["trades"]["closed"] == m.n_closed_trades
        assert "drawdowns" in env["tables"]
        assert "execution" in env["metrics"]
        assert isinstance(env["tables"]["monthly"], dict)
        for year_vals in env["tables"]["monthly"].values():
            assert len(year_vals) == 12

        # dark 主题全量渲染校验
        cfg_dark = cqe.EngineConfig(report=cqe.ReportConfig(theme="dark"))
        html_dark = bt_run.to_html(config=cfg_dark)
        assert 'class="theme-dark"' in html_dark
        assert "月度收益热力图" in html_dark
        assert "交易配对统计 (FIFO)" in html_dark

        md_full = bt_run.to_markdown(config=cfg_dark)
        assert "### 核心绩效" in md_full
        assert "### 基准归因" in md_full
        assert "### 分年绩效" in md_full

        # Bundle 导出（JSON + Parquet 明细格式 + positions 持仓表 + raw_factor Parquet）
        json_cfg = cqe.EngineConfig(report=cqe.ReportConfig(data_format="json"))
        pq_cfg = cqe.EngineConfig(report=cqe.ReportConfig(data_format="parquet"))
        bt_bundle = bt_run.export(tmp_path / "bt_json", config=json_cfg)
        assert pl.read_json(bt_bundle["equity"]).height == 80
        assert pl.read_json(bt_bundle["trades"]).height == bt.n_trades
        assert pl.read_json(bt_bundle["round_trips"]).height == m.n_closed_trades
        assert "positions" in bt_bundle and pl.read_json(bt_bundle["positions"]).height == bt.positions.height

        bt_pq = bt_run.export(tmp_path / "bt_pq", config=pq_cfg)
        eq_pq = pl.read_parquet(bt_pq["equity"])
        assert eq_pq.height == 80
        assert {"cum_fees", "gross_nav"}.issubset(eq_pq.columns)
        assert "adj_factor" in pl.read_parquet(bt_pq["trades"]).columns
        assert {"mae", "mfe", "mfe_efficiency"}.issubset(
            pl.read_parquet(bt_pq["round_trips"]).columns
        )
        assert pl.read_parquet(bt_pq["positions"]).columns == [
            "step",
            "timestamp",
            "datetime",
            "symbol",
            "shares",
            "close",
            "market_value",
            "weight",
        ]

        # 连续因子 Bundle（Parquet 格式 + 可选 raw_factor 原始长表导出）
        fac_run = cqe.factor.run(score, panel, horizons=(1, 5), quantiles=2)
        fac_bundle = fac_run.export(
            tmp_path / "fac_pq", config=pq_cfg, raw_factor=score
        )
        assert set(fac_bundle.keys()) == {"markdown", "json", "html", "series", "raw_factor"}
        fac_env = json.loads(fac_bundle["json"].read_text(encoding="utf-8"))
        assert set(fac_env.keys()) == {"metadata", "metrics", "tables", "warnings"}
        assert fac_env["metadata"]["type"] == "factor"
        assert fac_env["metadata"]["version"]["schema"] == "1.0"
        assert fac_env["metadata"]["start"] is not None
        assert fac_env["tables"]["horizons"]["1"]["mono"] is None
        assert isinstance(fac_env["tables"]["horizons"]["1"]["n_obs"], int)
        assert json.loads(fac_run.to_json())["metadata"]["type"] == "factor"
        # 默认自动保存 raw_factor，显式 save_raw=False 可关闭
        fac_auto = fac_run.export(tmp_path / "fac_auto", config=pq_cfg)
        assert "raw_factor" in fac_auto
        assert "raw_factor" not in fac_run.export(
            tmp_path / "fac_no_raw", config=pq_cfg, save_raw=False
        )
        series_pq = pl.read_parquet(fac_bundle["series"])
        assert series_pq.height == 80 and "q1_cum_return" in series_pq.columns
        raw_pq = pl.read_parquet(fac_bundle["raw_factor"])
        assert raw_pq.columns == ["timestamp", "datetime", "symbol", "factor"]
        assert raw_pq.height == int(np.sum(np.isfinite(score)))

        # Panel.matrix_to_frame 直接导出校验
        mat_df = panel.matrix_to_frame({"alpha": score}, drop_nan=True, float_dtype="float32")
        assert mat_df.columns == ["timestamp", "datetime", "symbol", "alpha"]
        assert mat_df.schema["alpha"] == pl.Float32
        assert mat_df.height == int(np.sum(np.isfinite(score)))

        # 离散触发 Bundle（JSON + Parquet 格式）与非法 data_format 校验
        trig_mat = np.zeros(panel.shape, dtype=np.float64)
        trig_mat[10, 0] = 1.0
        trig_mat[25, 1] = -1.0
        trig_run = cqe.trigger.run(trig_mat, panel, horizons=(1, 5))
        trig_bundle = trig_run.export(tmp_path / "trig_json", config=json_cfg)
        assert set(trig_bundle.keys()) == {"markdown", "json", "html", "series", "triggers"}
        trig_env = json.loads(trig_bundle["json"].read_text(encoding="utf-8"))
        assert set(trig_env.keys()) == {"metadata", "metrics", "tables", "warnings"}
        assert trig_env["metadata"]["type"] == "trigger"
        assert trig_env["metadata"]["version"]["schema"] == "1.0"
        assert trig_env["metadata"]["start"] is not None
        assert json.loads(trig_run.to_json())["metadata"]["type"] == "trigger"
        assert trig_env["tables"]["horizons"]["1"]["active_days"] == 2
        assert trig_env["tables"]["horizons"]["1"]["daily_mean"] is not None
        assert pl.read_json(trig_bundle["triggers"]).height == 2
        trig_pq = trig_run.export(tmp_path / "trig_pq", config=pq_cfg)
        assert pl.read_parquet(trig_pq["triggers"]).height == 2
        trig_s_pq = pl.read_parquet(trig_pq["series"])
        assert {"long_count", "short_count"}.issubset(trig_s_pq.columns)
        assert int(trig_s_pq["long_count"].sum()) == 1
        assert int(trig_s_pq["short_count"].sum()) == 1
        # 动态标题：小股票池 (N=4 <= 2*10) 显示“全部 N 只”而非硬编码 Top/Bottom 10
        assert "全部 " in md_full and "Top/Bottom 10" not in md_full

        # P1-4: 水平条形图负值标签不向左越界覆盖标的列（x > ml=100）
        from cq.engine.report.svg import svg_bar_chart
        import re

        bar_svg = svg_bar_chart(
            ["sh.600000", "sz.000001"], [1000.0, -2500.0], horizontal=True, comma=True
        )
        neg_match = re.search(r'<text x="([0-9.]+)"[^>]*>-2,500\.00</text>', bar_svg)
        assert neg_match is not None and float(neg_match.group(1)) > 100.0

        # P1-7: T=0 空回测结果全链路零崩溃
        res_t0 = cqe.BacktestResult(
            dates=np.empty(0, dtype=np.int64),
            symbols=(),
            equity_curve=np.empty(0, dtype=np.float64),
            cash_curve=np.empty(0, dtype=np.float64),
            turnover=np.empty(0, dtype=np.float64),
            total_fees=0.0,
            initial_cash=100_000.0,
            matching_mode="open",
        )
        bt_t0 = cqe.BacktestRun(res_t0)
        assert res_t0.equity_frame.height == 0 and bt_t0.metrics.round_trips.height == 0
        assert res_t0.positions.height == 0
        json.loads(bt_t0.to_json())
        assert "Backtest Report" in bt_t0.to_markdown()
        assert "<html" in bt_t0.to_html()

        # factor / trigger 的 dark 主题全量渲染
        rc_dark = cqe.EngineConfig(report=cqe.ReportConfig(theme="dark"))
        md_fac_dark = fac_run.to_markdown(config=rc_dark)
        assert "### IC / RankIC 与多空统计" in md_fac_dark
        assert "### Top 分组纯多头超额" in md_fac_dark
        html_fac_dark = fac_run.to_html(config=rc_dark)
        assert 'class="theme-dark"' in html_fac_dark
        assert "多周期 IC / RankIC 与多空总表" in html_fac_dark

        md_trig_dark = trig_run.to_markdown(config=rc_dark)
        assert "### 离散事件多期统计" in md_trig_dark
        html_trig_dark = trig_run.to_html(config=rc_dark)
        assert 'class="theme-dark"' in html_trig_dark
        assert "离散事件远期收益与 MAE/MFE" in html_trig_dark
        assert "触发频率时序分布" in html_trig_dark

        # factor to_markdown 告警段渲染与 np.integer quantiles 兼容
        fac_warn = cqe.factor.run(
            np.full(panel.shape, np.nan, dtype=np.float64),
            panel,
            horizons=(1,),
            quantiles=np.int64(2),
        )
        assert fac_warn.result.warnings
        md_fac_warn = fac_warn.to_markdown()
        assert "### 诊断告警" in md_fac_warn

        # P1-2: 复制 MD 摘要使用 hidden <textarea>（浏览器原生解码实体）
        html_md_check = bt_run.to_html()
        assert '<textarea id="cq-md-summary" hidden>' in html_md_check
        assert "mdEl.value" in html_md_check

        # P1-4: close 模式首步即回撤时 top_drawdowns[0].depth 严格等于 max_drawdown
        sh_dates = np.array(
            [parse_date_to_ms(f"2024-01-{d:02d}T00:00:00+08:00") for d in range(1, 11)],
            dtype=np.int64,
        )
        res_close_dd = cqe.BacktestResult(
            dates=sh_dates[:3],
            symbols=("A",),
            equity_curve=np.array([98.0, 99.0, 101.0]),
            cash_curve=np.array([98.0, 99.0, 101.0]),
            turnover=np.zeros(3),
            total_fees=2.0,
            initial_cash=100.0,
            matching_mode="close",
        )
        m_close_dd = analyze_backtest(res_close_dd)
        assert len(m_close_dd.top_drawdowns) == 1
        assert m_close_dd.top_drawdowns[0]["depth"] == pytest.approx(m_close_dd.max_drawdown, abs=1e-12)

        # P1-5: 停牌日 (open=NaN) 买单目标权重计入 blocked_untradable
        px_susp = np.full((3, 1), 10.0)
        px_susp[1, 0] = np.nan
        p_susp = cqe.Panel(
            dates=sh_dates[:3], symbols=["A"], open=px_susp, high=px_susp, low=px_susp, close=px_susp
        )
        bt_susp = cqe.backtest.weights(
            np.array([[1.0], [1.0], [1.0]]),
            p_susp,
            config=cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode="open")),
        ).result
        assert bt_susp.execution_stats["blocked_untradable"] >= 1

        # P1-6: Benchmark 早退分支也包含 upside_capture / downside_capture 键
        res_short_b = cqe.BacktestResult(
            dates=sh_dates[:1],
            symbols=("A",),
            equity_curve=np.array([100.0]),
            cash_curve=np.array([100.0]),
            turnover=np.array([0.0]),
            total_fees=0.0,
            initial_cash=100.0,
            matching_mode="open",
            benchmark=np.array([1000.0]),
        )
        m_sb = analyze_backtest(res_short_b)
        assert m_sb.benchmark_metrics is not None
        assert "upside_capture" in m_sb.benchmark_metrics and "downside_capture" in m_sb.benchmark_metrics

        # P1-7: factor.export raw_dtype / 非数值 Fail-Fast
        with pytest.raises(ValueError, match="float_dtype"):
            fac_run.export(
                tmp_path / "bad_dtype", raw_factor=score, raw_dtype="float16"  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="实数数值或布尔"):
            fac_run.export(
                tmp_path / "bad_obj", raw_factor=np.full(score.shape, "x", dtype=object)
            )

        # 顶层统一句柄 __repr__ 与收敛后顶层导出面校验
        assert "FactorRun(" in repr(fac_run)
        assert "TriggerRun(" in repr(trig_run)
        assert "BacktestRun(" in repr(bt_run)
        for legacy in (
            "analyze_factor",
            "analyze_triggers",
            "backtest_weights",
            "backtest_strategy",
            "analyze_backtest",
            "backtest_to_html",
            "factor_to_markdown",
            "export_backtest_bundle",
        ):
            assert legacy not in cqe.__all__ and not hasattr(cqe, legacy)

    def test_attribution_svg_and_report_branch_edges(self):
        from cq.engine.metrics.attribution import compute_rolling_sharpe
        from cq.engine.report.svg import (
            html_monthly_heatmap,
            svg_bar_chart,
            svg_histogram,
            svg_line_chart,
            svg_scatter,
        )

        # compute_rolling_sharpe 短序列与零波动序列
        short_rs = compute_rolling_sharpe(np.array([100.0, 101.0]), window=5, ann_factor=252.0)
        assert np.all(np.isnan(short_rs))
        const_rs = compute_rolling_sharpe(np.full(10, 100.0), window=3, ann_factor=252.0)
        assert np.all(np.isnan(const_rs))

        # SVG 图元空数据与常数边界兜底
        assert "empty-chart" in svg_line_chart([("s", np.array([np.nan]), "#000")], [], 1)
        assert "<circle" in svg_line_chart([("s", np.array([1.0]), "#000")], [(0, "0")], 1)
        assert "empty-chart" in svg_bar_chart([], [])
        assert "empty-chart" in svg_bar_chart(["a"], [np.nan])
        assert "<svg" in svg_bar_chart(["a", "b"], [0.0, 0.0], horizontal=True)
        assert "<svg" in svg_bar_chart(["a", "b"], [0.0, 0.0], horizontal=False)
        assert "empty-chart" in svg_histogram(np.array([np.nan]))
        assert "<svg" in svg_histogram(np.array([0.01, 0.01, 0.01]))
        # 密集自适应分桶、统一单行图例 (y="12")、零轴线与 ±1σ 背景带
        rng_h = np.random.default_rng(3)
        samples_h = rng_h.normal(0.01, 0.05, size=350)
        hist_sig = svg_histogram(samples_h, x_pct=True, digits=1, show_sigma=True)
        assert 'class="sigma-band"' in hist_sig
        assert 'class="hist-zero-line"' in hist_sig
        assert "±1σ (" in hist_sig and "&gt;3σ:" in hist_sig
        assert 'y="12" font-size="10.5" fill="var(--text)" font-weight="500">均值 ' in hist_sig
        assert 'y="12" font-size="10.5" fill="var(--text)" font-weight="500">中位 ' in hist_sig
        # 自动分桶应显著密于旧上限 20
        assert hist_sig.count('fill-opacity="0.82"') > 25
        # show_sigma=False（如持仓步数）不得渲染 ±1σ；显式 bins 参数生效
        hist_hold = svg_histogram(
            np.array([5.0, 5.0, 10.0, 15.0, 20.0, 25.0]), x_pct=False, zero_split_color=False
        )
        assert "sigma-band" not in hist_hold and "hist-zero-line" not in hist_hold
        hist_fixed = svg_histogram(samples_h, bins=8)
        assert hist_fixed.count('fill-opacity="0.82"') <= 8
        assert "empty-chart" in svg_scatter(np.array([np.nan]), np.array([1.0]), np.array([1.0]))
        assert "<svg" in svg_scatter(np.array([0.0]), np.array([0.0]), np.array([0.0]))
        assert "empty-chart" in html_monthly_heatmap([], [])

        # 三类报表类型校验 Fail-Fast
        with pytest.raises(TypeError, match="FactorResult"):
            factor_to_markdown("bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="TriggerResult"):
            trigger_to_markdown("bad")  # type: ignore[arg-type]

        # 0 触发离散信号与 compact 预设渲染不崩溃
        dates = np.arange(10, dtype=np.int64) * 86_400_000 + 1_704_067_200_000
        px = np.linspace(10.0, 11.0, 10).reshape(-1, 1) * np.array([[1.0, 1.2]])
        p = cqe.Panel(dates=dates, symbols=["A", "B"], open=px, high=px, low=px, close=px)
        trig_empty = cqe.trigger.run(np.zeros((10, 2)), p, horizons=(1, 3))
        html_empty = trig_empty.to_html(config=cqe.EngineConfig())
        assert "暂无足够事件样本" in html_empty or "<svg" in html_empty or "诊断告警" in html_empty

    def test_round_trip_mae_mfe_cum_fees_and_common_edges(self, tmp_path):
        from cq.engine.report.common import (
            _build_x_labels,
            _date_bounds,
            _fmt,
            _format_window_prefix,
            _to_int_or_none,
            _write_dataframe,
            resolve_report_config,
        )

        # 确定性价格路径验证 round_trip mae / mfe / mfe_efficiency / cum_fees / gross_nav
        # open 模式：step=1 开盘买入 @10，持仓窗口 [1, 3) high=12/low=9，step=3 开盘卖出 @11
        dates = np.arange(5, dtype=np.int64) * DAY_MS + 1_704_067_200_000
        open_ = np.array([[10.0], [10.0], [10.5], [11.0], [11.0]])
        high = np.array([[10.0], [12.0], [11.5], [13.0], [11.0]])
        low = np.array([[10.0], [9.0], [9.5], [8.0], [11.0]])
        close = np.array([[10.0], [10.5], [11.0], [11.0], [11.0]])
        p = cqe.Panel(dates=dates, symbols=["A"], open=open_, high=high, low=low, close=close)
        w = np.array([[1.0], [np.nan], [0.0], [np.nan], [np.nan]])
        bt = cqe.backtest.weights(
            w,
            p,
            config=cqe.EngineConfig(
                backtest=cqe.BacktestConfig(
                    initial_cash=100_000.0, commission_rate=0.001, slippage=0.0
                )
            ),
        )
        m = bt.metrics
        rt = m.round_trips
        assert rt.height == 1
        # 买入含费均价 ep=10.0、卖出 xp=11.0；窗口 [1,3) 最高 12.0、最低 9.0
        assert rt["mae"][0] == pytest.approx((9.0 - 10.0) / 10.0)
        assert rt["mfe"][0] == pytest.approx((12.0 - 10.0) / 10.0)
        assert rt["mfe_efficiency"][0] == pytest.approx((11.0 - 10.0) / (12.0 - 10.0))
        eq_df = bt.result.equity_frame
        expected_total_fee = float(bt.result.trade_fees.sum())
        assert eq_df["cum_fees"][0] == pytest.approx(0.0)
        assert eq_df["cum_fees"][-1] == pytest.approx(expected_total_fee)
        assert eq_df["gross_nav"][-1] == pytest.approx(
            (bt.result.equity_curve[-1] + expected_total_fee) / 100_000.0
        )

        # 零费用时 HTML 不渲染累计手续费曲线
        bt_zero_fee = cqe.backtest.weights(
            w,
            p,
            config=cqe.EngineConfig(
                backtest=cqe.BacktestConfig(initial_cash=100_000.0, commission_rate=0.0)
            ),
        )
        assert "累计手续费曲线" not in bt_zero_fee.to_html()

        # 标的数 > top_n_symbols * 2：验证 Top/Bottom 截断分支
        p4 = _make_panel(n_steps=40, n_symbols=4, seed=7)
        s4 = np.full(p4.shape, np.nan)
        s4[3:] = p4.adj_close[3:] / p4.adj_close[:-3] - 1.0
        bt4 = cqe.backtest.weights(
            cqe.backtest.top_k_weights(s4, k=2, rebalance_every=2),
            p4,
            config=cqe.EngineConfig(backtest=cqe.BacktestConfig(initial_cash=200_000.0)),
        )
        cfg_t1 = cqe.EngineConfig(report=cqe.ReportConfig(top_n_symbols=1))
        assert "Top/Bottom 1" in bt4.to_markdown(config=cfg_t1)
        assert "Top/Bottom 1" in bt4.to_html(config=cfg_t1)
        # 紧凑单行 JSON (indent=0)
        compact_js = bt4.to_json(indent=0)
        assert "\n" not in compact_js
        assert json.loads(compact_js)["metadata"]["type"] == "backtest"

        # report/common.py 边界分支
        assert _fmt(None) == "N/A"
        assert _to_int_or_none(True) is None
        assert _to_int_or_none(float("nan")) is None
        assert _date_bounds(np.empty(0, dtype=np.int64), "UTC") == (None, None)
        assert _format_window_prefix(np.empty(0, dtype=np.int64), "UTC") == ""
        assert _build_x_labels(np.empty(0, dtype=np.int64), 3, "UTC") == ["0", "1", "2"]
        with pytest.raises(TypeError, match="ReportConfig"):
            resolve_report_config("bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="data_format"):
            _write_dataframe(pl.DataFrame({"a": [1]}), tmp_path / "x.bad", "xml")  # type: ignore[arg-type]

        # FIFO 除权归一化严禁静默将非有限/非正 adj_factor 回退为 1.0
        for bad_factor in (0.0, -1.0, float("nan"), float("inf")):
            bad_res = cqe.BacktestResult(
                dates=p.dates[:2],
                symbols=p.symbols[:1],
                equity_curve=np.array([100_000.0, 100_000.0]),
                cash_curve=np.array([90_000.0, 90_000.0]),
                turnover=np.array([0.1, 0.0]),
                total_fees=0.0,
                initial_cash=100_000.0,
                matching_mode="open",
                _trade_steps=np.array([0], dtype=np.int64),
                _trade_sym_idx=np.array([0], dtype=np.int32),
                _trade_side=np.array([1], dtype=np.int8),
                _trade_shares=np.array([100.0]),
                _trade_price=np.array([10.0]),
                _trade_fee=np.array([0.0]),
                _trade_adj_factor=np.array([bad_factor]),
            )
            with pytest.raises(ValueError, match="adj_factor 包含非有限或非正值"):
                _compute_fifo_and_trade_stats(bad_res)
