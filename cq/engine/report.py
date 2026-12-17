"""
双受众回测与信号报表生成器 (cq.engine.report)

面向两类受众提供零外部依赖的报表渲染：
1. Agent 受众：`backtest_to_markdown()` 输出紧凑 Markdown 表格与自动诊断告警（配套 `metrics.to_dict()`）；
2. 人类复核受众：`backtest_to_html()` 与 `signal_to_html()` 生成单文件自包含离线 HTML，
   内置纯内联 SVG 净值/回撤/多空曲线图与月度收益色块热力图，零 CDN/JS 网络依赖。
"""

from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from cq.engine.kernel import BacktestResult
from cq.engine.metrics import PerformanceMetrics, analyze_backtest
from cq.engine.signal import SignalResult
from cq.engine.time_utils import ts_to_iso_str


def _fmt(val: Any, *, pct: bool = False, digits: int = 2, comma: bool = False) -> str:
    """将数值格式化为可读文本，严格区分 NaN('N/A') 与 ±inf"""
    if val is None:
        return "N/A"
    f = float(val)
    if np.isnan(f):
        return "N/A"
    if np.isinf(f):
        return "inf" if f > 0.0 else "-inf"
    if pct:
        return f"{f * 100.0:.{digits}f}%"
    if comma:
        return f"{f:,.{digits}f}"
    return f"{f:.{digits}f}"


def _validate_backtest_report_inputs(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics],
) -> PerformanceMetrics:
    """统一校验回测报表输入并按需计算绩效指标"""
    if not isinstance(result, BacktestResult):
        raise TypeError(f"result 必须为 BacktestResult 实例，实际为 {type(result).__name__}。")
    if metrics is not None and not isinstance(metrics, PerformanceMetrics):
        raise TypeError(
            f"metrics 必须为 PerformanceMetrics 实例或 None，实际为 {type(metrics).__name__}。"
        )
    return metrics if metrics is not None else analyze_backtest(result)


def _render_warnings_html(warnings: Sequence[str]) -> str:
    """统一渲染诊断告警 HTML 卡片"""
    if not warnings:
        return ""
    items = "".join(f"<li>{escape(w)}</li>" for w in warnings)
    return f'<div class="card warn-box"><strong>诊断告警</strong><ul>{items}</ul></div>'


def _render_html_document(
    title: str,
    subtitle_html: str,
    body_html: str,
    path: Optional[Union[str, Path]],
) -> str:
    """统一渲染离线自包含 HTML 文档并按需写入磁盘"""
    html_doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        f"<title>{escape(title)}</title><style>{_BASE_CSS}</style></head><body>"
        '<div class="container">'
        f"<h1>{escape(title)}</h1>"
        f'<div class="subtitle">{subtitle_html}</div>'
        f"{body_html}"
        "</div></body></html>"
    )
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html_doc, encoding="utf-8")
    return html_doc


def _downsample_indices(arr: np.ndarray, max_points: int = 500) -> np.ndarray:
    """对长序列均匀降采样，同时强制保留首尾与全局极值点（避免回撤谷底被跳点）"""
    n = arr.size
    if n <= max_points:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, max_points, dtype=np.int64)
    idx[-1] = n - 1
    fin = np.flatnonzero(np.isfinite(arr))
    if fin.size > 0:
        min_i = int(fin[int(np.argmin(arr[fin]))])
        max_i = int(fin[int(np.argmax(arr[fin]))])
        idx = np.concatenate((idx, np.array([min_i, max_i], dtype=np.int64)))
    return np.unique(idx)


def _svg_line_chart(
    series_list: Sequence[Tuple[str, np.ndarray, str]],
    x_ticks: Sequence[Tuple[int, str]],
    total_x: int,
    *,
    width: int = 860,
    height: int = 260,
    y_pct: bool = False,
    fill_area: bool = False,
) -> str:
    """渲染纯内联 SVG 多序列折线图（可选单序列填充区域）"""
    valid_vals: List[np.ndarray] = []
    max_len = 0
    for _, arr, _ in series_list:
        a = np.asarray(arr, dtype=np.float64)
        max_len = max(max_len, a.size)
        fin = a[np.isfinite(a)]
        if fin.size > 0:
            valid_vals.append(fin)

    if max_len == 0 or not valid_vals:
        return '<div class="empty-chart">暂无足够数据绘制曲线</div>'

    all_v = np.concatenate(valid_vals)
    y_min = float(np.min(all_v))
    y_max = float(np.max(all_v))
    if np.isclose(y_min, y_max):
        pad = max(abs(y_min) * 0.05, 0.01)
        y_min -= pad
        y_max += pad
    else:
        pad = (y_max - y_min) * 0.08
        y_min -= pad
        y_max += pad

    ml, mr, mt, mb = 64, 20, 26, 32
    pw = width - ml - mr
    ph = height - mt - mb

    def _to_xy(idx_arr: np.ndarray, vals: np.ndarray, total_n: int) -> List[str]:
        pts: List[str] = []
        denom_x = max(total_n - 1, 1)
        denom_y = y_max - y_min
        for ix, v in zip(idx_arr, vals):
            if not np.isfinite(v):
                continue
            x = ml + (float(ix) / denom_x) * pw
            y = mt + (1.0 - (float(v) - y_min) / denom_y) * ph
            pts.append(f"{x:.1f},{y:.1f}")
        return pts

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">'
    ]

    # 水平网格线与 Y 轴刻度
    for g in range(5):
        frac = g / 4.0
        yv = y_max - frac * (y_max - y_min)
        yp = mt + frac * ph
        lbl = _fmt(yv, pct=y_pct, digits=1 if y_pct else 2)
        parts.append(
            f'<line x1="{ml}" y1="{yp:.1f}" x2="{width - mr}" y2="{yp:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#6b7280">{escape(lbl)}</text>'
        )

    # X 轴首/中/尾日期标签（仅格式化 3 个刻度，O(1) 开销）
    if x_ticks:
        denom_tick = max(total_x - 1, 1)
        seen_pos = set()
        for ix, txt in x_ticks:
            if ix in seen_pos:
                continue
            seen_pos.add(ix)
            xp = ml + (ix / denom_tick) * pw
            anchor = "start" if ix == 0 else ("end" if ix == total_x - 1 else "middle")
            parts.append(
                f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="{anchor}" '
                f'font-size="11" fill="#6b7280">{escape(txt)}</text>'
            )

    # 曲线与可选填充区域
    for idx_s, (label, arr, color) in enumerate(series_list):
        a = np.asarray(arr, dtype=np.float64)
        sample_idx = _downsample_indices(a)
        pts = _to_xy(sample_idx, a[sample_idx], a.size)
        if not pts:
            continue
        if len(pts) == 1:
            cx, cy = pts[0].split(",")
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{color}"/>')
        else:
            if fill_area and idx_s == 0:
                base_y = mt + (1.0 - (0.0 - y_min) / (y_max - y_min)) * ph
                base_y = min(max(base_y, mt), mt + ph)
                first_x = pts[0].split(",")[0]
                last_x = pts[-1].split(",")[0]
                poly = " ".join([f"{first_x},{base_y:.1f}", *pts, f"{last_x},{base_y:.1f}"])
                parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.16"/>')
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'points="{" ".join(pts)}"/>'
            )
        # 顶部图例
        lx = ml + idx_s * 140
        parts.append(
            f'<rect x="{lx}" y="6" width="12" height="4" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{lx + 18}" y="12" font-size="11" fill="#374151">{escape(label)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _html_monthly_heatmap(
    monthly_returns: List[Dict[str, Any]],
    yearly_returns: List[Dict[str, Any]],
) -> str:
    """渲染分年 × 12 月收益色块热力表"""
    if not monthly_returns:
        return '<div class="empty-chart">暂无月度收益数据</div>'

    grid: Dict[int, Dict[int, float]] = {}
    for row in monthly_returns:
        grid.setdefault(int(row["year"]), {})[int(row["month"])] = float(row["return"])
    yr_map = {int(r["year"]): float(r["return"]) for r in yearly_returns}

    headers = "".join(f"<th>{m}月</th>" for m in range(1, 13))
    rows_html: List[str] = []
    for y in sorted(grid.keys()):
        cells: List[str] = [f"<td><strong>{y}</strong></td>"]
        for m in range(1, 13):
            v = grid[y].get(m)
            if v is None or not np.isfinite(v):
                cells.append('<td class="hm-empty">-</td>')
            else:
                intensity = min(abs(v) / 0.12, 1.0)
                alpha = 0.10 + 0.45 * intensity
                bg = f"rgba(220,38,38,{alpha:.2f})" if v > 0 else (f"rgba(22,163,74,{alpha:.2f})" if v < 0 else "transparent")
                cells.append(f'<td style="background:{bg}">{_fmt(v, pct=True, digits=1)}</td>')
        yv = yr_map.get(y)
        cells.append(f"<td><strong>{_fmt(yv, pct=True, digits=1)}</strong></td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<table class="data-table heatmap">'
        f"<thead><tr><th>年份</th>{headers}<th>年度</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )


_BASE_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       margin: 0; padding: 24px; background: #f8fafc; color: #111827; }
.container { max-width: 1024px; margin: 0 auto; }
h1 { margin: 0 0 6px; font-size: 22px; }
.subtitle { color: #6b7280; font-size: 13px; margin-bottom: 20px; }
.card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 10px;
        padding: 16px 20px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.card h2 { margin: 0 0 12px; font-size: 15px; color: #1f2937; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px; }
.kpi { background: #f9fafb; border: 1px solid #f3f4f6; border-radius: 8px; padding: 10px 12px; }
.kpi .label { font-size: 11px; color: #6b7280; margin-bottom: 4px; }
.kpi .val { font-size: 17px; font-weight: 600; }
.chart-svg { width: 100%; height: auto; display: block; }
.empty-chart { color: #9ca3af; font-size: 13px; padding: 16px 0; text-align: center; }
.data-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.data-table th, .data-table td { border-bottom: 1px solid #e5e7eb; padding: 6px 8px; text-align: right; }
.data-table th:first-child, .data-table td:first-child { text-align: left; }
.data-table thead th { background: #f9fafb; color: #374151; font-weight: 600; }
.heatmap td, .heatmap th { text-align: center; font-variant-numeric: tabular-nums; }
.hm-empty { color: #d1d5db; }
.warn-box { background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
            border-radius: 8px; padding: 10px 14px; font-size: 13px; }
.warn-box ul { margin: 6px 0 0 18px; padding: 0; }
"""


def backtest_to_markdown(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics] = None,
    *,
    title: str = "Backtest Report",
) -> str:
    """将回测结果渲染为面向 Agent 与终端的紧凑 Markdown 报告"""
    m = _validate_backtest_report_inputs(result, metrics)
    lines: List[str] = [
        f"## {title}",
        "",
        f"- 区间：`{m.start_date}` ~ `{m.end_date}`（{m.n_steps} 步，年化因子 `{m.annualization_factor:.0f}`，撮合模式 `{result.matching_mode}`）",
        f"- 资金：初始 `{_fmt(m.initial_cash, comma=True)}` -> 期末 `{_fmt(m.final_equity, comma=True)}`",
        "",
        "### 核心绩效",
        "| 指标 | 数值 | 指标 | 数值 |",
        "| :--- | ---: | :--- | ---: |",
        f"| 累计收益 | {_fmt(m.total_return, pct=True)} | 年化收益 | {_fmt(m.annualized_return, pct=True)} |",
        f"| 年化波动率 | {_fmt(m.annualized_volatility, pct=True)} | 夏普比率 | {_fmt(m.sharpe_ratio)} |",
        f"| 索提诺比率 | {_fmt(m.sortino_ratio)} | 卡玛比率 | {_fmt(m.calmar_ratio)} |",
        f"| 最大回撤 | {_fmt(m.max_drawdown, pct=True)} | 回撤区间 | {m.max_drawdown_start} ~ {m.max_drawdown_end} |",
        f"| 回撤修复步数 | {m.max_drawdown_recovery_steps if m.max_drawdown_recovery_steps is not None else '未修复'} | 日均单边换手 | {_fmt(m.avg_daily_turnover, pct=True)} |",
        f"| 总手续费 | {_fmt(m.total_fees, comma=True)} | 总成交笔数 | {m.n_trades} |",
        "",
        "### 交易配对统计 (FIFO)",
        "| 已平仓笔数 | 胜率 | 盈亏比 | 最大连亏 | 累计已实现盈亏 |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {m.n_closed_trades} | {_fmt(m.win_rate, pct=True)} | {_fmt(m.profit_factor)} | {m.max_consecutive_losses} | {_fmt(m.total_realized_pnl, comma=True)} |",
    ]

    if m.benchmark_metrics is not None:
        bm = m.benchmark_metrics
        lines.extend(
            [
                "",
                "### 基准归因",
                "| 基准累计收益 | 超额累计收益 | 年化 Alpha | Beta | 信息比率 (IR) | 超额最大回撤 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                (
                    f"| {_fmt(bm['benchmark_return'], pct=True)} "
                    f"| {_fmt(bm['excess_return'], pct=True)} "
                    f"| {_fmt(bm['alpha'], pct=True)} "
                    f"| {_fmt(bm['beta'])} "
                    f"| {_fmt(bm['information_ratio'])} "
                    f"| {_fmt(bm['excess_max_drawdown'], pct=True)} |"
                ),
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

    return "\n".join(lines)


def backtest_to_html(
    result: BacktestResult,
    metrics: Optional[PerformanceMetrics] = None,
    *,
    path: Optional[Union[str, Path]] = None,
    title: str = "Backtest Report",
) -> str:
    """生成单文件自包含离线 HTML 回测报告（内联 SVG 曲线 + 月度热力图，零外部依赖）"""
    m = _validate_backtest_report_inputs(result, metrics)
    n_dates = result.dates.size
    x_ticks: List[Tuple[int, str]] = (
        [
            (0, ts_to_iso_str(int(result.dates[0]), "%Y-%m-%d", tz=m.tz)),
            (n_dates // 2, ts_to_iso_str(int(result.dates[n_dates // 2]), "%Y-%m-%d", tz=m.tz)),
            (n_dates - 1, ts_to_iso_str(int(result.dates[-1]), "%Y-%m-%d", tz=m.tz)),
        ]
        if n_dates > 0
        else []
    )

    nav = result.equity_curve / result.initial_cash if result.initial_cash > 0.0 else result.equity_curve
    nav_series: List[Tuple[str, np.ndarray, str]] = [("策略净值", nav, "#2563eb")]
    bench_plot = m.benchmark_series if m.benchmark_series is not None else result.benchmark
    if bench_plot is not None and bench_plot.size == nav.size:
        valid_b = np.flatnonzero(np.isfinite(bench_plot) & (bench_plot > 0.0))
        if valid_b.size > 0:
            b_nav = bench_plot / float(bench_plot[valid_b[0]])
            nav_series.append(("基准净值", b_nav, "#9ca3af"))

    nav_svg = _svg_line_chart(nav_series, x_ticks, n_dates, y_pct=False)
    dd_svg = _svg_line_chart([("动态回撤", m.drawdown_series, "#dc2626")], x_ticks, n_dates, y_pct=True, fill_area=True)

    kpis = [
        ("累计收益", _fmt(m.total_return, pct=True)),
        ("年化收益", _fmt(m.annualized_return, pct=True)),
        ("夏普比率", _fmt(m.sharpe_ratio)),
        ("最大回撤", _fmt(m.max_drawdown, pct=True)),
        ("卡玛比率", _fmt(m.calmar_ratio)),
        ("胜率 (FIFO)", _fmt(m.win_rate, pct=True)),
        ("盈亏比", _fmt(m.profit_factor)),
        ("日均换手", _fmt(m.avg_daily_turnover, pct=True)),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="label">{escape(k)}</div><div class="val">{escape(v)}</div></div>'
        for k, v in kpis
    )

    bench_card = ""
    if m.benchmark_metrics is not None:
        bm = m.benchmark_metrics
        bench_card = (
            '<div class="card"><h2>基准归因</h2><table class="data-table">'
            "<thead><tr><th>基准收益</th><th>超额收益</th><th>年化 Alpha</th>"
            "<th>Beta</th><th>信息比率 (IR)</th><th>超额最大回撤</th></tr></thead>"
            f"<tbody><tr><td>{_fmt(bm['benchmark_return'], pct=True)}</td>"
            f"<td>{_fmt(bm['excess_return'], pct=True)}</td>"
            f"<td>{_fmt(bm['alpha'], pct=True)}</td>"
            f"<td>{_fmt(bm['beta'])}</td>"
            f"<td>{_fmt(bm['information_ratio'])}</td>"
            f"<td>{_fmt(bm['excess_max_drawdown'], pct=True)}</td></tr></tbody></table></div>"
        )

    heatmap_html = _html_monthly_heatmap(m.monthly_returns, m.yearly_returns)
    warn_html = _render_warnings_html(m.warnings)

    subtitle_html = (
        f"{escape(m.start_date)} ~ {escape(m.end_date)} | "
        f"步数: {m.n_steps} | 撮合: {escape(result.matching_mode)} | "
        f"成交笔数: {m.n_trades} | 总手续费: {_fmt(m.total_fees, comma=True)}"
    )
    body_html = (
        f'<div class="card"><h2>核心绩效</h2><div class="kpi-grid">{kpi_html}</div></div>'
        f'<div class="card"><h2>净值曲线</h2>{nav_svg}</div>'
        f'<div class="card"><h2>动态回撤</h2>{dd_svg}</div>'
        f"{bench_card}"
        f'<div class="card"><h2>月度收益热力图</h2>{heatmap_html}</div>'
        f"{warn_html}"
    )
    return _render_html_document(title, subtitle_html, body_html, path)


def signal_to_markdown(
    result: SignalResult,
    *,
    title: Optional[str] = None,
) -> str:
    """将 SignalResult（连续因子或离散触发）渲染为紧凑 Markdown 报告"""
    if not isinstance(result, SignalResult):
        raise TypeError(f"result 必须为 SignalResult 实例，实际为 {type(result).__name__}。")
    return result.to_markdown(title=title)


def signal_to_html(
    result: SignalResult,
    *,
    path: Optional[Union[str, Path]] = None,
    title: str = "Signal Analysis Report",
) -> str:
    """将 SignalResult（连续因子或离散触发）渲染为单文件自包含离线 HTML 报告"""
    if not isinstance(result, SignalResult):
        raise TypeError(f"result 必须为 SignalResult 实例，实际为 {type(result).__name__}。")

    body_cards: List[str] = []
    if result.mode == "continuous":
        ic_map = result.ic_summary or {}
        ls_map = result.long_short_summary or {}
        mono_map = result.quantile_monotonicity or {}
        ic_rows = "".join(
            f"<tr><td>{h}</td><td>{int(ic_map[h]['n_obs'])}</td>"
            f"<td>{_fmt(ic_map[h]['ic_mean'], digits=4)}</td><td>{_fmt(ic_map[h]['icir'])}</td>"
            f"<td>{_fmt(ic_map[h]['rank_ic_mean'], digits=4)}</td><td>{_fmt(ic_map[h]['rank_icir'])}</td>"
            f"<td>{_fmt(ic_map[h]['rank_ic_win_rate'], pct=True)}</td>"
            f"<td>{_fmt(mono_map.get(h))}</td>"
            f"<td>{_fmt(ls_map[h]['mean'], pct=True)}</td><td>{_fmt(ls_map[h]['sharpe'])}</td></tr>"
            for h in result.horizons
            if h in ic_map and h in ls_map
        )
        body_cards.append(
            '<div class="card"><h2>IC / RankIC 衰减统计</h2>'
            f'<div class="subtitle">覆盖率: {_fmt(result.coverage, pct=True)} | '
            f'秩自相关: {_fmt(result.rank_autocorr, digits=4)} | '
            f'顶层日均换手: {_fmt(result.top_quantile_turnover, pct=True)}</div>'
            '<table class="data-table">'
            "<thead><tr><th>持有期</th><th>有效步数</th><th>IC 均值</th><th>ICIR</th>"
            "<th>RankIC 均值</th><th>RankICIR</th><th>RankIC 胜率</th>"
            "<th>单调性</th><th>多空均值</th><th>多空夏普</th></tr></thead>"
            f"<tbody>{ic_rows}</tbody></table></div>"
        )
        q_ret_map = result.quantile_returns or {}
        if result.horizons and result.horizons[0] in q_ret_map:
            h0 = result.horizons[0]
            q_arr = q_ret_map[h0]
            q_rows = "".join(
                f"<tr><td>Q{i + 1}</td><td>{_fmt(val, pct=True)}</td></tr>"
                for i, val in enumerate(q_arr)
            )
            body_cards.append(
                f'<div class="card"><h2>分层均值收益 (Horizon={h0})</h2>'
                '<table class="data-table"><thead><tr><th>分组</th><th>单期均值收益</th></tr></thead>'
                f"<tbody>{q_rows}</tbody></table></div>"
            )
        if result.long_short_cum_returns is not None and result.long_short_cum_returns.size > 0:
            n_ls = result.long_short_cum_returns.size
            ls_ticks = [(0, "0"), (n_ls // 2, str(n_ls // 2)), (n_ls - 1, str(n_ls - 1))]
            ls_svg = _svg_line_chart(
                [("多空累计净值 (Top - Bottom)", result.long_short_cum_returns, "#2563eb")],
                ls_ticks,
                n_ls,
            )
            body_cards.append(f'<div class="card"><h2>多空累计净值</h2>{ls_svg}</div>')
    else:
        h_stats = result.horizon_stats or {}
        d_rows = "".join(
            f"<tr><td>{h}</td><td>{int(h_stats[h]['n_triggers'])}</td>"
            f"<td>{_fmt(h_stats[h]['mean_return'], pct=True)}</td>"
            f"<td>{_fmt(h_stats[h]['median_return'], pct=True)}</td>"
            f"<td>{_fmt(h_stats[h]['win_rate'], pct=True)}</td>"
            f"<td>{_fmt(h_stats[h]['profit_factor'])}</td>"
            f"<td>{_fmt(h_stats[h]['avg_mae'], pct=True)}</td>"
            f"<td>{_fmt(h_stats[h]['avg_mfe'], pct=True)}</td></tr>"
            for h in result.horizons
            if h in h_stats
        )
        body_cards.append(
            '<div class="card"><h2>离散事件远期收益与 MAE/MFE</h2>'
            f'<div class="subtitle">总触发: {result.total_triggers} '
            f"(做多 {result.total_long} / 做空 {result.total_short}) | 活跃步数: {result.active_days}</div>"
            '<table class="data-table"><thead><tr><th>持有期</th><th>有效样本</th>'
            "<th>均值收益</th><th>中位收益</th><th>胜率</th><th>盈亏比</th>"
            "<th>平均 MAE</th><th>平均 MFE</th></tr></thead>"
            f"<tbody>{d_rows}</tbody></table></div>"
        )

    warn_html = _render_warnings_html(result.warnings)
    subtitle_html = (
        f"模式: {escape(result.mode)} | 入场口径: {escape(result.entry)} | "
        f"可交易过滤: {result.respect_tradable}"
    )
    return _render_html_document(title, subtitle_html, f"{''.join(body_cards)}{warn_html}", path)
