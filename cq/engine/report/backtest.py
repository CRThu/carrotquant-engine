"""
回测报表与实验归档导出模块 (cq.engine.report.backtest)

提供：
- `backtest_to_markdown`: 面向 Agent / 终端的结构化 Markdown 摘要（按主/子节点联动控制）
- `backtest_to_json`: 统一 4 段信封 (`metadata` / `metrics` / `tables` / `warnings`, schema `1.0`) 的结构化 JSON 摘要
- `backtest_to_html`: 多 Tab 离线自包含交互式 HTML（Tab 1 概览摘要、净值与风险、交易分析、持仓与执行、分期与验证）
- `export_backtest_bundle`: 一键归档摘要 3 件套 + equity/trades/round_trips/(可选 positions) 明细（CSV/JSON/Parquet）
"""

from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from cq.engine.metrics import (
    PerformanceMetrics,
    analyze_backtest,
    compute_gross_nav,
    compute_rolling_sharpe,
)
from cq.engine.report.common import (
    DataFormat,
    ReportConfig,
    _build_x_labels,
    _build_x_ticks,
    _card,
    _dump_json,
    _export_report_bundle,
    _fmt,
    _html_table,
    _kv_table,
    _monthly_matrix,
    _render_kpi_cards,
    _render_tabbed_html_document,
    _render_warnings_html,
    _split_table,
    _write_text,
    resolve_report_config,
)
from cq.engine.report.svg import (
    html_monthly_heatmap,
    svg_bar_chart,
    svg_histogram,
    svg_line_chart,
    svg_scatter,
)
from cq.engine.result import BacktestResult, compute_cum_fees, compute_exposure_curve

# MD 与 HTML 共享口径说明与动态标题（DRY SSOT）
_FIFO_CALIBER_NOTE = (
    "均/中位单笔收益、均盈/均亏与赔率为单笔等权口径，盈利因子 (PF) 与已实现盈亏为金额加权口径；"
    "MFE 效率均值易受极小正 MFE 分母放大影响，建议优先参考中位数。"
)


def _drawdown_board_title(n_items: int) -> str:
    return f"Top-{n_items} 历史最大回撤区间"


def _symbol_board_title(total_symbols: int, top_n: int) -> str:
    if total_symbols <= top_n * 2:
        return f"标的已实现盈亏贡献榜（全部 {total_symbols} 只，不含未实现）"
    return f"标的已实现盈亏贡献榜（Top/Bottom {top_n}，不含未实现）"


def _drawdown_rows(top_drawdowns: Sequence[Dict[str, Any]]) -> List[List[str]]:
    """构造 Top-N 回撤区间表行（Markdown 与 HTML 共享 SSOT）"""
    return [
        [
            f"#{dd['rank']}",
            dd["start_date"],
            dd["trough_date"],
            dd["recovery_date"] or "未修复",
            _fmt(dd["depth"], pct=True),
            str(dd["duration_steps"]),
            str(dd["recovery_steps"]) if dd["recovery_steps"] is not None else "未修复",
        ]
        for dd in top_drawdowns
    ]


def _fifo_summary_row(m: PerformanceMetrics) -> List[str]:
    """构造 FIFO 交易配对统计表行（Markdown 与 HTML 共享 SSOT）"""
    eff_str = (
        f"{_fmt(m.avg_trade_efficiency, pct=True)} / {_fmt(m.median_trade_efficiency, pct=True)}"
        if m.avg_trade_efficiency is not None
        else "N/A"
    )
    return [
        f"{m.n_trades} / {m.n_closed_trades} ({m.n_wins}/{m.n_losses}/{m.n_breakeven})",
        _fmt(m.win_rate, pct=True),
        _fmt(m.profit_factor),
        _fmt(m.payoff_ratio),
        f"{_fmt(m.avg_trade_return, pct=True)} / {_fmt(m.median_trade_return, pct=True)}",
        f"{_fmt(m.avg_win_return, pct=True)} / {_fmt(m.avg_loss_return, pct=True)}",
        f"{_fmt(m.avg_holding_steps, digits=1)} ({_fmt(m.avg_win_holding_steps, digits=1)}/{_fmt(m.avg_loss_holding_steps, digits=1)})",
        f"{m.max_consecutive_wins} / {m.max_consecutive_losses}",
        eff_str,
    ]


def _exit_timing_rows(et: Dict[str, Any]) -> List[List[str]]:
    """构造卖出时机评估表行（Markdown 与 HTML 共享 SSOT）"""
    return [
        [f"+{step_k}", _fmt(mr, pct=True), _fmt(medr, pct=True), _fmt(wr, pct=True)]
        for step_k, mr, medr, wr in zip(
            et["horizon_steps"], et["mean_returns"], et["median_returns"], et["win_rates"]
        )
    ]


def _symbol_rows(shown: Sequence[Dict[str, Any]]) -> List[List[str]]:
    """构造标的已实现盈亏贡献榜表行（Markdown 与 HTML 共享 SSOT）"""
    return [
        [
            row["symbol"],
            str(row["n_trades"]),
            _fmt(row["win_rate"], pct=True),
            _fmt(row["realized_pnl"], comma=True),
            _fmt(row["total_fees"], comma=True),
        ]
        for row in shown
    ]


def _validate_inputs(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics],
) -> PerformanceMetrics:
    if not isinstance(result, BacktestResult):
        raise TypeError(f"result 必须为 BacktestResult 实例，实际为 {type(result).__name__}。")
    if metrics is not None and not isinstance(metrics, PerformanceMetrics):
        raise TypeError(
            f"metrics 必须为 PerformanceMetrics 实例或 None，实际为 {type(metrics).__name__}。"
        )
    return metrics if metrics is not None else analyze_backtest(result)


def _select_top_bottom_symbols(
    attribution: List[Dict[str, Any]],
    top_n: int,
) -> List[Dict[str, Any]]:
    """从按 realized_pnl 降序排列的标的榜中选取 Top-N 盈利 + Bottom-N 亏损（去重保序）"""
    if len(attribution) <= top_n * 2:
        return list(attribution)
    top_part = attribution[:top_n]
    bottom_part = attribution[-top_n:]
    seen = {r["symbol"] for r in top_part}
    merged = list(top_part)
    for row in bottom_part:
        if row["symbol"] not in seen:
            merged.append(row)
    return merged


def backtest_to_markdown(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics] = None,
    *,
    config: Optional[ReportConfig] = None,
    path: Optional[Union[str, Path]] = None,
    title: str = "Backtest Report",
) -> str:
    """将回测结果渲染为面向 Agent 与终端的紧凑 Markdown 报告（支持按大类开关控制）"""
    m = _validate_inputs(result, metrics)
    cfg = resolve_report_config(config)

    lines: List[str] = [
        f"## {title}",
        "",
        f"- 区间：`{m.start_date}` ~ `{m.end_date}`（{m.n_steps} 步，年化因子 `{m.annualization_factor:.0f}`，撮合模式 `{result.matching_mode}`，时区 `{m.tz}`）",
        f"- 资金：初始 `{_fmt(m.initial_cash, comma=True)}` -> 期末 `{_fmt(m.final_equity, comma=True)}`（已实现 `{_fmt(m.total_realized_pnl, comma=True)}` / 未实现 `{_fmt(m.unrealized_pnl, comma=True)}`）",
    ]

    lines.extend(
        [
            "",
            "### 核心绩效",
            "| 指标 | 数值 | 指标 | 数值 |",
            "| :--- | ---: | :--- | ---: |",
            f"| 累计收益 | {_fmt(m.total_return, pct=True)} | 年化收益 | {_fmt(m.annualized_return, pct=True)} |",
            f"| 年化波动率 | {_fmt(m.annualized_volatility, pct=True)} | 下行波动率 | {_fmt(m.downside_volatility, pct=True)} |",
            f"| 夏普比率 | {_fmt(m.sharpe_ratio)} | 索提诺比率 | {_fmt(m.sortino_ratio)} |",
            f"| 卡玛比率 | {_fmt(m.calmar_ratio)} | 最大回撤 | {_fmt(m.max_drawdown, pct=True)} |",
            f"| 回撤区间 | {m.max_drawdown_start} ~ {m.max_drawdown_end} | 回撤修复 / 最长水下 | {m.max_drawdown_recovery_steps if m.max_drawdown_recovery_steps is not None else '未修复'} / {m.max_underwater_steps} 步 |",
            f"| 日 VaR (95%) | {_fmt(m.daily_var_95, pct=True)} | 日 CVaR (95%) | {_fmt(m.daily_cvar_95, pct=True)} |",
            f"| 日胜率 / 月胜率 | {_fmt(m.daily_win_rate, pct=True)} / {_fmt(m.monthly_win_rate, pct=True)} | 最佳 / 最差单步 | {_fmt(m.best_step_return, pct=True)} / {_fmt(m.worst_step_return, pct=True)} |",
            f"| 平均 / 最大仓位 | {_fmt(m.avg_exposure, pct=True)} / {_fmt(m.max_exposure, pct=True)} | 均持股数 / Top5 集中度 | {_fmt(m.avg_holding_count, digits=1)} / {_fmt(m.avg_top5_weight, pct=True)} |",
            f"| 日均 / 年化换手 | {_fmt(m.avg_daily_turnover, pct=True)} / {_fmt(m.annualized_turnover, pct=True)} | 总手续费 / 均笔 / 占毛利 | {_fmt(m.total_fees, comma=True)} / {_fmt(m.avg_fee_per_trade, comma=True)} / {_fmt(m.fee_to_gross_profit, pct=True)} |",
        ]
    )

    if m.benchmark_metrics is not None:
        bm = m.benchmark_metrics
        lines.extend(
            [
                "",
                "### 基准归因",
                "| 基准累计收益 | 超额累计收益 | 年化 Alpha | Beta | 跟踪误差 | 信息比率 (IR) | 超额胜率 | 超额最大回撤 | 上行/下行捕获 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                (
                    f"| {_fmt(bm['benchmark_return'], pct=True)} "
                    f"| {_fmt(bm['excess_return'], pct=True)} "
                    f"| {_fmt(bm['alpha'], pct=True)} "
                    f"| {_fmt(bm['beta'])} "
                    f"| {_fmt(bm['tracking_error'], pct=True)} "
                    f"| {_fmt(bm['information_ratio'])} "
                    f"| {_fmt(bm['excess_win_rate'], pct=True)} "
                    f"| {_fmt(bm['excess_max_drawdown'], pct=True)} "
                    f"| {_fmt(bm.get('upside_capture'), pct=True)} / {_fmt(bm.get('downside_capture'), pct=True)} |"
                ),
            ]
        )

    if m.top_drawdowns:
        lines.extend(
            [
                "",
                f"### {_drawdown_board_title(len(m.top_drawdowns))}",
                "| 排名 | 起始峰值日 | 谷底日 | 修复日 | 回撤深度 | 下跌步数 | 修复步数 |",
                "| ---: | :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for row in _drawdown_rows(m.top_drawdowns):
            lines.append("| " + " | ".join(row) + " |")

    lines.extend(
        [
            "",
            "### 交易配对统计 (FIFO)",
            "| 成交 / 平仓(胜/负/平) | 胜率 | 盈利因子 | 赔率 (Payoff) | 均/中位单笔收益 | 均盈 / 均亏 | 平均持仓(盈/亏) | 连胜 / 连亏 | MFE 效率(均/中) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            "| " + " | ".join(_fifo_summary_row(m)) + " |",
            "",
            f"> 注：{_FIFO_CALIBER_NOTE}",
        ]
    )

    if m.exit_timing is not None:
        et = m.exit_timing
        lines.extend(
            [
                "",
                f"### 卖出时机评估 (Exit Timing, 有效回合={et['n_valid_trades']})",
                "| 卖出后步数 | 后续均值收益 | 后续中位收益 | 后续上涨占比 |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for row in _exit_timing_rows(et):
            lines.append("| " + " | ".join(row) + " |")

    if m.symbol_attribution:
        shown = _select_top_bottom_symbols(m.symbol_attribution, cfg.top_n_symbols)
        lines.extend(
            [
                "",
                f"### {_symbol_board_title(len(m.symbol_attribution), cfg.top_n_symbols)}",
                "| 标的 | 平仓回合 | 胜率 | 已实现盈亏 | 累计费用 |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in _symbol_rows(shown):
            lines.append("| " + " | ".join(row) + " |")

    if m.execution_stats:
        es = m.execution_stats
        lines.extend(
            [
                "",
                "### 执行截断与风控统计",
                "| 不可交易拒单 (涨跌停/停牌) | 现金不足截断 | 成交量上限截断 |",
                "| ---: | ---: | ---: |",
                f"| {es.get('blocked_untradable', 0)} "
                f"| {es.get('clipped_cash', 0)} | {es.get('clipped_volume', 0)} |",
            ]
        )

    if m.yearly_returns:
        lines.extend(
            [
                "",
                "### 分年绩效",
                "| 年份 | 年度收益 | 最大回撤 | 夏普比率 |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for yr in m.yearly_returns:
            lines.append(
                f"| {yr['year']} | {_fmt(yr['return'], pct=True)} "
                f"| {_fmt(yr['max_drawdown'], pct=True)} | {_fmt(yr['sharpe'])} |"
            )

    if m.warnings:
        lines.extend(["", "### 诊断告警"])
        for w in m.warnings:
            lines.append(f"- {w}")

    return _write_text("\n".join(lines), path)


def backtest_to_json(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics] = None,
    *,
    name: Optional[str] = None,
    path: Optional[Union[str, Path]] = None,
    indent: int = 2,
) -> str:
    """将回测摘要导出为统一 4 段信封 JSON 字符串（可选落盘）"""
    m = _validate_inputs(result, metrics)
    bm = m.benchmark_metrics
    es = m.execution_stats
    et = m.exit_timing
    cfg_clean = {
        k: v
        for k, v in m.config.items()
        if k not in ("tz", "start_date", "end_date")
    }
    return _dump_json(
        "backtest",
        name=name,
        start=m.start_date,
        end=m.end_date,
        n_steps=m.n_steps,
        n_symbols=len(result.symbols),
        tz=m.tz,
        config=cfg_clean,
        metrics={
            "capital": {
                "initial": m.initial_cash,
                "final": m.final_equity,
                "realized_pnl": m.total_realized_pnl,
                "unrealized_pnl": m.unrealized_pnl,
            },
            "performance": {
                "return": m.total_return,
                "ann_return": m.annualized_return,
                "ann_vol": m.annualized_volatility,
                "downside_vol": m.downside_volatility,
                "sharpe": m.sharpe_ratio,
                "sortino": m.sortino_ratio,
                "calmar": m.calmar_ratio,
                "win_rate_day": m.daily_win_rate,
                "win_rate_month": m.monthly_win_rate,
                "best_step": m.best_step_return,
                "worst_step": m.worst_step_return,
            },
            "risk": {
                "mdd": m.max_drawdown,
                "mdd_start": m.max_drawdown_start,
                "mdd_end": m.max_drawdown_end,
                "mdd_recovery": m.max_drawdown_recovery_steps,
                "max_underwater": m.max_underwater_steps,
                "var_95": m.daily_var_95,
                "cvar_95": m.daily_cvar_95,
            },
            "exposure": {
                "avg": m.avg_exposure,
                "max": m.max_exposure,
                "avg_holdings": m.avg_holding_count,
                "top5_weight": m.avg_top5_weight,
                "turnover_day": m.avg_daily_turnover,
                "turnover_ann": m.annualized_turnover,
            },
            "fees": {
                "total": m.total_fees,
                "to_gross_profit": m.fee_to_gross_profit,
                "per_trade": m.avg_fee_per_trade,
            },
            "trades": {
                "fills": m.n_trades,
                "closed": m.n_closed_trades,
                "wins": m.n_wins,
                "losses": m.n_losses,
                "breakeven": m.n_breakeven,
                "win_rate": m.win_rate,
                "pf": m.profit_factor,
                "payoff": m.payoff_ratio,
                "avg_ret": m.avg_trade_return,
                "med_ret": m.median_trade_return,
                "avg_win": m.avg_win_return,
                "avg_loss": m.avg_loss_return,
                "avg_hold": m.avg_holding_steps,
                "avg_win_hold": m.avg_win_holding_steps,
                "avg_loss_hold": m.avg_loss_holding_steps,
                "max_consec_win": m.max_consecutive_wins,
                "max_consec_loss": m.max_consecutive_losses,
                "mfe_eff_avg": m.avg_trade_efficiency,
                "mfe_eff_med": m.median_trade_efficiency,
            },
            "execution": {
                "blocked": int(es.get("blocked_untradable", 0)),
                "clipped_cash": int(es.get("clipped_cash", 0)),
                "clipped_volume": int(es.get("clipped_volume", 0)),
            },
            "benchmark": (
                {
                    "return": bm.get("benchmark_return"),
                    "ann_return": bm.get("benchmark_annualized_return"),
                    "excess": bm.get("excess_return"),
                    "excess_ann": bm.get("excess_annualized_return"),
                    "alpha": bm.get("alpha"),
                    "beta": bm.get("beta"),
                    "tracking_error": bm.get("tracking_error"),
                    "ir": bm.get("information_ratio"),
                    "excess_win_rate": bm.get("excess_win_rate"),
                    "excess_mdd": bm.get("excess_max_drawdown"),
                    "up_capture": bm.get("upside_capture"),
                    "down_capture": bm.get("downside_capture"),
                }
                if bm is not None
                else None
            ),
        },
        tables={
            "yearly": _split_table(
                ["year", "return", "mdd", "sharpe"],
                [[yr["year"], yr["return"], yr["max_drawdown"], yr["sharpe"]] for yr in m.yearly_returns],
            ),
            "monthly": _monthly_matrix(m.monthly_returns),
            "drawdowns": _split_table(
                ["rank", "start", "trough", "recovery", "depth", "duration", "recovery_steps"],
                [
                    [
                        dd["rank"],
                        dd["start_date"],
                        dd["trough_date"],
                        dd["recovery_date"],
                        dd["depth"],
                        dd["duration_steps"],
                        dd["recovery_steps"],
                    ]
                    for dd in m.top_drawdowns
                ],
            ),
            "symbols": _split_table(
                ["symbol", "n_trades", "win_rate", "realized_pnl", "fees"],
                [
                    [row["symbol"], row["n_trades"], row["win_rate"], row["realized_pnl"], row["total_fees"]]
                    for row in m.symbol_attribution
                ],
            ),
            "exit_timing": (
                {
                    "n_valid": int(et["n_valid_trades"]),
                    **_split_table(
                        ["horizon", "mean", "median", "win"],
                        [
                            [int(h), mr, medr, wr]
                            for h, mr, medr, wr in zip(
                                et["horizon_steps"],
                                et["mean_returns"],
                                et["median_returns"],
                                et["win_rates"],
                            )
                        ],
                    ),
                }
                if et is not None
                else None
            ),
        },
        warnings=m.warnings,
        path=path,
        indent=indent,
    )


def _bt_tab_overview(
    m: PerformanceMetrics,
    cfg: ReportConfig,
    nav: np.ndarray,
    b_nav: Optional[np.ndarray],
    x_ticks: List[Tuple[int, str]],
    x_labels: List[str],
    n_dates: int,
) -> str:
    bm = m.benchmark_metrics
    exc_ann_str = _fmt(bm["excess_annualized_return"], pct=True) if bm is not None else "N/A"
    dd_tone = "danger" if m.max_drawdown < -0.20 else ("warn" if m.max_drawdown < -0.10 else "")
    sh_tone = "good" if m.sharpe_ratio >= 1.5 else ("danger" if m.sharpe_ratio < 0.0 else "")
    fee_tone = "warn" if (np.isfinite(m.fee_to_gross_profit) and m.fee_to_gross_profit > 0.3) else ""
    kpi_items = [
        ("年化收益 (CAGR)", _fmt(m.annualized_return, pct=True), ""),
        ("年化超额收益", exc_ann_str, ""),
        ("夏普比率 (Sharpe)", _fmt(m.sharpe_ratio), sh_tone),
        ("最大回撤 (MaxDD)", _fmt(m.max_drawdown, pct=True), dd_tone),
        ("卡玛比率 (Calmar)", _fmt(m.calmar_ratio), ""),
        ("年化换手 (单边)", _fmt(m.annualized_turnover, pct=True), fee_tone),
    ]
    ov_parts: List[str] = [_card("核心绩效速览", _render_kpi_cards(kpi_items))]

    if m.warnings:
        ov_parts.append(_render_warnings_html(m.warnings))

    rec_txt = (
        f"{m.max_drawdown_recovery_steps} 步"
        if m.max_drawdown_recovery_steps is not None
        else "未修复"
    )
    ov_parts.append(
        _card(
            "全维度绩效摘要表",
            _kv_table(
                [
                    ("累计收益", _fmt(m.total_return, pct=True), "初始 / 期末权益", f"{_fmt(m.initial_cash, comma=True)} / {_fmt(m.final_equity, comma=True)}"),
                    ("年化波动率", _fmt(m.annualized_volatility, pct=True), "下行波动率", _fmt(m.downside_volatility, pct=True)),
                    ("索提诺比率 (Sortino)", _fmt(m.sortino_ratio), "最大回撤区间", f"{m.max_drawdown_start} ~ {m.max_drawdown_end}"),
                    ("回撤修复 / 最长水下", f"{rec_txt} / {m.max_underwater_steps} 步", "日 VaR / CVaR (95%)", f"{_fmt(m.daily_var_95, pct=True)} / {_fmt(m.daily_cvar_95, pct=True)}"),
                    ("日胜率 / 月胜率", f"{_fmt(m.daily_win_rate, pct=True)} / {_fmt(m.monthly_win_rate, pct=True)}", "最佳 / 最差单步", f"{_fmt(m.best_step_return, pct=True)} / {_fmt(m.worst_step_return, pct=True)}"),
                    ("平均 / 最大仓位", f"{_fmt(m.avg_exposure, pct=True)} / {_fmt(m.max_exposure, pct=True)}", "均持股数 / Top5 集中度", f"{_fmt(m.avg_holding_count, digits=1)} / {_fmt(m.avg_top5_weight, pct=True)}"),
                    ("日均 / 年化换手 (单边)", f"{_fmt(m.avg_daily_turnover, pct=True)} / {_fmt(m.annualized_turnover, pct=True)}", "总手续费 / 均笔 / 占毛利", f"{_fmt(m.total_fees, comma=True)} / {_fmt(m.avg_fee_per_trade, comma=True)} / {_fmt(m.fee_to_gross_profit, pct=True)}"),
                    ("成交 / 平仓 (胜/负/平)", f"{m.n_trades} / {m.n_closed_trades} ({m.n_wins}/{m.n_losses}/{m.n_breakeven})", "已实现 / 未实现盈亏", f"{_fmt(m.total_realized_pnl, comma=True)} / {_fmt(m.unrealized_pnl, comma=True)}"),
                ]
            ),
        )
    )

    hero_series: List[Tuple[str, np.ndarray, str]] = [("策略净值", nav, "#2563eb")]
    if b_nav is not None:
        hero_series.append(("基准净值", b_nav, "#9ca3af"))
    hero_svg = svg_line_chart(
        hero_series, x_ticks, n_dates, x_labels=x_labels,
        max_points=cfg.max_chart_points, allow_log=True,
    )
    ov_parts.append(_card("策略净值走势预览", hero_svg))
    return "".join(ov_parts)


def _bt_tab_curves(
    result: BacktestResult,
    m: PerformanceMetrics,
    cfg: ReportConfig,
    eq: np.ndarray,
    nav: np.ndarray,
    gross_nav: np.ndarray,
    b_nav: Optional[np.ndarray],
    x_ticks: List[Tuple[int, str]],
    x_labels: List[str],
    n_dates: int,
) -> str:
    nav_series: List[Tuple[str, np.ndarray, str]] = [("策略净值 (费后)", nav, "#2563eb")]
    if gross_nav.size == nav.size and m.total_fees > 0.0:
        nav_series.append(("策略毛净值 (费前)", gross_nav, "#10b981"))
    if b_nav is not None:
        nav_series.append(("基准净值", b_nav, "#9ca3af"))
    c_parts: List[str] = [
        _card(
            "账户净值曲线 (费前 / 费后 / 基准)",
            svg_line_chart(
                nav_series, x_ticks, n_dates, x_labels=x_labels,
                sync_group="bt-main", max_points=cfg.max_chart_points, allow_log=True,
            ),
        )
    ]

    if b_nav is not None:
        ok = np.isfinite(nav) & np.isfinite(b_nav) & (b_nav > 0.0)
        rel_nav = np.where(ok, nav / np.where(ok, b_nav, 1.0), np.nan)
        c_parts.append(
            _card(
                "相对基准超额净值",
                svg_line_chart(
                    [("相对基准超额净值 (策略/基准)", rel_nav, "#7c3aed")], x_ticks, n_dates,
                    x_labels=x_labels, sync_group="bt-main",
                    max_points=cfg.max_chart_points, allow_log=True,
                ),
            )
        )

    c_parts.append(
        _card(
            "动态水下回撤",
            svg_line_chart(
                [("动态回撤 (Underwater)", m.drawdown_series, "#dc2626")], x_ticks, n_dates,
                y_pct=True, fill_area=True, x_labels=x_labels,
                sync_group="bt-main", max_points=cfg.max_chart_points,
            ),
        )
    )

    if eq.size > 0 and m.total_fees > 0.0:
        cum_fees = compute_cum_fees(eq.size, result.trade_steps, result.trade_fees)
        c_parts.append(
            _card(
                "累计手续费曲线",
                svg_line_chart(
                    [("累计手续费", cum_fees, "#f97316")], x_ticks, n_dates,
                    y_pct=False, fill_area=True, x_labels=x_labels,
                    sync_group="bt-main", max_points=cfg.max_chart_points,
                ),
            )
        )

    if eq.size > cfg.rolling_window:
        rf_val = float(m.config.get("risk_free_rate") or 0.0)
        rs_arr = compute_rolling_sharpe(eq, cfg.rolling_window, m.annualization_factor, rf_val)
        c_parts.append(
            _card(
                f"滚动夏普 ({cfg.rolling_window} 步窗口)",
                svg_line_chart(
                    [(f"滚动夏普 ({cfg.rolling_window} 步)", rs_arr, "#f59e0b")], x_ticks, n_dates,
                    y_pct=False, zero_line=True, x_labels=x_labels,
                    sync_group="bt-main", max_points=cfg.max_chart_points,
                ),
            )
        )

    if m.benchmark_metrics is not None:
        bm = m.benchmark_metrics
        c_parts.append(
            _card(
                "基准归因与捕获率",
                _html_table(
                    ["基准收益", "超额收益", "年化 Alpha", "Beta", "跟踪误差", "信息比率 (IR)", "超额胜率", "超额最大回撤", "上行捕获", "下行捕获"],
                    [[
                        _fmt(bm["benchmark_return"], pct=True), _fmt(bm["excess_return"], pct=True),
                        _fmt(bm["alpha"], pct=True), _fmt(bm["beta"]),
                        _fmt(bm["tracking_error"], pct=True), _fmt(bm["information_ratio"]),
                        _fmt(bm["excess_win_rate"], pct=True), _fmt(bm["excess_max_drawdown"], pct=True),
                        _fmt(bm.get("upside_capture"), pct=True), _fmt(bm.get("downside_capture"), pct=True),
                    ]],
                ),
            )
        )

    if m.top_drawdowns:
        c_parts.append(
            _card(
                _drawdown_board_title(len(m.top_drawdowns)),
                _html_table(
                    ["排名", "起始峰值日", "谷底日", "修复日", "回撤深度", "下跌步数", "修复步数"],
                    _drawdown_rows(m.top_drawdowns),
                    sortable=True,
                ),
            )
        )
    return "".join(c_parts)


def _bt_tab_trades(m: PerformanceMetrics, cfg: ReportConfig) -> str:
    t_parts: List[str] = [
        _card(
            "交易配对统计 (FIFO)",
            _html_table(
                ["成交 / 平仓(胜/负/平)", "胜率", "盈利因子", "赔率", "均/中位收益", "均盈 / 均亏", "平均持仓(盈/亏)", "连胜 / 连亏", "MFE 效率(均/中)"],
                [_fifo_summary_row(m)],
            )
            + f'<p style="margin:10px 0 0;color:var(--muted);font-size:12px">注：{escape(_FIFO_CALIBER_NOTE)}</p>',
        )
    ]

    hist_grid: List[str] = []
    rt_rets = m.round_trip_returns
    if rt_rets.size > 0:
        hist_grid.append(
            _card("单笔闭环收益率分布", svg_histogram(rt_rets, x_pct=True, digits=1, show_sigma=True))
        )
    hold_arr = m.round_trip_holding_steps
    if hold_arr.size > 0:
        hist_grid.append(_card("单笔持仓步数分布", svg_histogram(hold_arr, x_pct=False, digits=1, zero_split_color=False)))
    if hist_grid:
        t_parts.append(f'<div class="grid-2">{"".join(hist_grid)}</div>')

    rt_mae = m.round_trip_mae
    rt_mfe = m.round_trip_mfe
    if rt_mae.size > 0 and rt_mfe.size == rt_rets.size and np.any(np.isfinite(rt_mae) & np.isfinite(rt_mfe)):
        t_parts.append(
            _card(
                "平仓回合 MAE vs MFE 极值散点图",
                svg_scatter(rt_mae, rt_mfe, rt_rets, width=860, height=260, x_label="MAE", y_label="MFE"),
            )
        )

    if m.exit_timing is not None:
        et = m.exit_timing
        et_labels = [f"+{k}" for k in et["horizon_steps"]]
        et_vals = [float("nan") if v is None else float(v) for v in et["mean_returns"]]
        t_parts.append(
            _card(
                f"卖出时机评估 (Exit Timing, 有效回合={et['n_valid_trades']})",
                svg_bar_chart(et_labels, et_vals, y_pct=True, digits=2)
                + _html_table(
                    ["卖出后步数", "后续均值收益", "后续中位收益", "后续上涨占比"],
                    _exit_timing_rows(et),
                    sortable=True,
                ),
            )
        )

    if m.symbol_attribution:
        shown = _select_top_bottom_symbols(m.symbol_attribution, cfg.top_n_symbols)
        t_parts.append(
            _card(
                _symbol_board_title(len(m.symbol_attribution), cfg.top_n_symbols),
                svg_bar_chart(
                    [r["symbol"] for r in shown],
                    [float(r["realized_pnl"]) for r in shown],
                    y_pct=False, digits=0, comma=True, horizontal=True,
                )
                + _html_table(
                    ["标的", "平仓回合", "胜率", "已实现盈亏", "累计费用"],
                    _symbol_rows(shown),
                    sortable=True,
                ),
            )
        )
    return "".join(t_parts)


def _bt_tab_positions(
    result: BacktestResult,
    m: PerformanceMetrics,
    cfg: ReportConfig,
    eq: np.ndarray,
    cash: np.ndarray,
    x_ticks: List[Tuple[int, str]],
    x_labels: List[str],
    n_dates: int,
) -> str:
    p_parts: List[str] = []
    if eq.size > 0:
        exp_arr = compute_exposure_curve(eq, cash)
        p_parts.append(
            _card(
                "仓位利用率变化",
                svg_line_chart(
                    [("仓位占比 (Exposure)", exp_arr, "#0ea5e9")], x_ticks, n_dates,
                    y_pct=True, fill_area=True, x_labels=x_labels, sync_group="bt-pos",
                    max_points=cfg.max_chart_points,
                ),
            )
        )

    if result.holding_counts.size == n_dates:
        bc_grid = [
            _card(
                "每日持股数量",
                svg_line_chart(
                    [("每日持股只数", result.holding_counts.astype(np.float64), "#6366f1")],
                    x_ticks, n_dates, width=480, height=220, y_pct=False, fill_area=True,
                    x_labels=x_labels, sync_group="bt-pos", max_points=cfg.max_chart_points,
                ),
            ),
            _card(
                "前 5 重仓集中度",
                svg_line_chart(
                    [("前 5 重仓合计权重", result.top5_weight, "#f59e0b")],
                    x_ticks, n_dates, width=480, height=220, y_pct=True, fill_area=True,
                    x_labels=x_labels, sync_group="bt-pos", max_points=cfg.max_chart_points,
                ),
            ),
        ]
        p_parts.append(f'<div class="grid-2">{"".join(bc_grid)}</div>')

    if m.execution_stats:
        es = m.execution_stats
        p_parts.append(
            _card(
                "执行截断与风控统计",
                _kv_table(
                    [
                        ("不可交易拒单 (涨跌停/停牌)", f"{es.get('blocked_untradable', 0):,}", "现金不足截断", f"{es.get('clipped_cash', 0):,}"),
                        ("成交量上限截断", f"{es.get('clipped_volume', 0):,}", "", ""),
                    ]
                ),
            )
        )
    return "".join(p_parts)


def _bt_tab_periods(m: PerformanceMetrics) -> str:
    per_parts: List[str] = []
    if m.monthly_returns:
        hm_html = html_monthly_heatmap(m.monthly_returns, m.yearly_returns)
        per_parts.append(_card("月度收益热力图", f'<div class="table-wrap">{hm_html}</div>'))

    if m.yearly_returns:
        per_parts.append(
            _card(
                "分年度绩效明细",
                _html_table(
                    ["年份", "年度收益", "最大回撤", "夏普比率"],
                    [
                        [str(yr["year"]), _fmt(yr["return"], pct=True), _fmt(yr["max_drawdown"], pct=True), _fmt(yr["sharpe"])]
                        for yr in m.yearly_returns
                    ],
                    sortable=True,
                ),
            )
        )

    return "".join(per_parts)


def backtest_to_html(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics] = None,
    *,
    config: Optional[ReportConfig] = None,
    path: Optional[Union[str, Path]] = None,
    title: str = "Backtest Report",
) -> str:
    """
    生成单文件自包含多 Tab 交互式离线 HTML 回测报告：
    Tab 1 为类 Markdown 高密度文本表格摘要页，其余 Tab 含联动十字准星曲线、直方图、热力图与可排序明细表。
    """
    m = _validate_inputs(result, metrics)
    cfg = resolve_report_config(config)

    n_dates = int(result.dates.size)
    x_ticks = _build_x_ticks(result.dates, m.tz)
    x_labels = _build_x_labels(result.dates, n_dates, m.tz)
    eq = np.asarray(result.equity_curve, dtype=np.float64)
    cash = np.asarray(result.cash_curve, dtype=np.float64)
    nav = eq / result.initial_cash if result.initial_cash > 0.0 else eq
    gross_nav = compute_gross_nav(eq, result.initial_cash, result.trade_steps, result.trade_fees)

    bench_plot = m.benchmark_series if m.benchmark_series is not None else result.benchmark
    b_nav: Optional[np.ndarray] = None
    if bench_plot is not None and bench_plot.size == nav.size:
        valid_b = np.flatnonzero(np.isfinite(bench_plot) & (bench_plot > 0.0))
        if valid_b.size > 0:
            b_nav = bench_plot / float(bench_plot[valid_b[0]])

    md_text = backtest_to_markdown(result, m, config=cfg, title=title)
    tabs: List[Tuple[str, str, str]] = [
        ("overview", "概览摘要", _bt_tab_overview(m, cfg, nav, b_nav, x_ticks, x_labels, n_dates)),
        ("curves", "净值与风险", _bt_tab_curves(result, m, cfg, eq, nav, gross_nav, b_nav, x_ticks, x_labels, n_dates)),
        ("trades", "交易分析", _bt_tab_trades(m, cfg)),
        ("positions", "持仓与执行", _bt_tab_positions(result, m, cfg, eq, cash, x_ticks, x_labels, n_dates)),
        ("periods", "分期绩效", _bt_tab_periods(m)),
    ]

    subtitle_html = (
        f"{escape(m.start_date)} ~ {escape(m.end_date)} | "
        f"步数: {m.n_steps} | 年化因子: {m.annualization_factor:.0f} | 时区: {escape(m.tz)} | "
        f"撮合: {escape(result.matching_mode)} | 成交笔数: {m.n_trades} | 总手续费: {_fmt(m.total_fees, comma=True)}"
    )
    return _render_tabbed_html_document(
        title,
        subtitle_html,
        tabs,
        path,
        theme=cfg.theme,
        warnings_count=len(m.warnings),
        markdown_summary=md_text,
    )


def export_backtest_bundle(
    result: BacktestResult,
    directory: Union[str, Path],
    metrics: Optional[PerformanceMetrics] = None,
    *,
    config: Optional[ReportConfig] = None,
    data_format: DataFormat = "parquet",
    name: Optional[str] = None,
    title: str = "Backtest Report",
) -> Dict[str, Path]:
    """一键归档回测实验产物：摘要文件 + equity/trades/round_trips/(可选 positions) 明细"""
    m = _validate_inputs(result, metrics)
    cfg = resolve_report_config(config)
    tables = [
        ("equity", result.equity_frame),
        ("trades", result.trades),
        ("round_trips", m.round_trips),
    ]
    if result.positions_history is not None:
        tables.append(("positions", result.positions))
    return _export_report_bundle(
        directory,
        data_format,
        write_md=lambda p: backtest_to_markdown(result, m, config=cfg, path=p, title=title),
        write_json=lambda p: backtest_to_json(result, m, name=name, path=p),
        write_html=lambda p: backtest_to_html(result, m, config=cfg, path=p, title=title),
        tables=tables,
    )
