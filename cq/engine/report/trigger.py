"""
离散事件触发信号报表与实验归档导出模块 (cq.engine.report.trigger)

提供：
- `trigger_to_markdown`: 面向 Agent / 终端的可配置 Markdown 离散触发摘要（按主/子节点联动控制）
- `trigger_to_json`: 带 schema_version / report_type="trigger" / created_at_utc 信封的标准 JSON 摘要
- `trigger_to_html`: 多 Tab 离线自包含交互式 HTML（Tab 1 概览摘要、事件路径、盈亏与极值、频次与月度）
- `export_trigger_bundle`: 一键归档摘要 3 件套 + series / triggers 明细（CSV/JSON/Parquet）
"""

from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from cq.engine.report.common import (
    DataFormat,
    ReportConfig,
    _build_x_labels,
    _card,
    _dump_json,
    _export_report_bundle,
    _fmt,
    _html_table,
    _kv_table,
    _md_table,
    _render_kpi_cards,
    _render_tabbed_html_document,
    _render_warnings_html,
    _resolve_x_ticks,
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
from cq.engine.signal.trigger import TriggerResult


def _validate_trigger_result(result: TriggerResult) -> TriggerResult:
    if not isinstance(result, TriggerResult):
        raise TypeError(f"result 必须为 TriggerResult 实例，实际为 {type(result).__name__}。")
    return result


def _primary_horizon(res: TriggerResult) -> Optional[int]:
    if res.peak_horizon is not None and res.peak_horizon in res.horizon_stats:
        return res.peak_horizon
    return res.horizons[0] if res.horizons else None


def _horizon_table_rows(res: TriggerResult) -> List[List[str]]:
    """构造离散事件多期统计行（Markdown 与 HTML 共享 SSOT）"""
    rows: List[List[str]] = []
    for h in res.horizons:
        if h not in res.horizon_stats:
            continue
        st = res.horizon_stats[h]
        rows.append(
            [
                str(h),
                str(int(st["n_triggers"])),
                _fmt(st["mean_return"], pct=True),
                _fmt(st.get("time_weighted_mean_return"), pct=True),
                _fmt(st["median_return"], pct=True),
                _fmt(st.get("t_stat")),
                _fmt(st["win_rate"], pct=True),
                _fmt(st.get("time_weighted_win_rate"), pct=True),
                _fmt(st["profit_factor"]),
                _fmt(st.get("payoff_ratio")),
                f"{_fmt(st.get('p10_return'), pct=True)} / {_fmt(st.get('p90_return'), pct=True)}",
                _fmt(st["avg_mae"], pct=True),
                _fmt(st["avg_mfe"], pct=True),
            ]
        )
    return rows


def trigger_to_markdown(
    result: TriggerResult,
    *,
    config: Optional[ReportConfig] = None,
    path: Optional[Union[str, Path]] = None,
    title: str = "Trigger Signal Report",
) -> str:
    """将 TriggerResult 渲染为可配置的紧凑 Markdown 报告"""
    res = _validate_trigger_result(result)
    cfg = resolve_report_config(config)

    peak_str = f"h={res.peak_horizon}" if res.peak_horizon is not None else "N/A"
    lines: List[str] = [
        f"## {title}",
        f"- **Shape**: T={res.n_steps}, N={res.n_symbols} | "
        f"**Entry**: `{res.entry}` | **Tradable Filter**: `{res.respect_tradable}` | "
        f"**TZ**: `{res.tz}` | **Coverage**: {_fmt(res.coverage, pct=True)}",
        f"- **Triggers**: total={res.total_triggers} "
        f"(long={res.total_long}, short={res.total_short}) | "
        f"**Active Days**: {res.active_days} | **Peak Horizon**: `{peak_str}`",
    ]

    if cfg.trigger_event or cfg.overview:
        lines.extend(["", "### 离散事件多期统计（全样本 / 月度时间等权双口径）"])
        lines.extend(
            _md_table(
                ["Horizon", "Triggers", "Mean Ret", "TW Mean Ret", "Median", "t-stat", "Win%", "TW Win%", "PF", "Payoff", "P10 / P90", "Avg MAE", "Avg MFE"],
                _horizon_table_rows(res),
            )
        )

    if cfg.trigger_quality and res.filter_stats:
        fs = res.filter_stats
        lines.extend(
            [
                "",
                "### 可交易过滤与聚簇诊断",
                "| 原始触发 | 有效可成交 | 不可交易拦截 | 拦截率 | 同标的均间隔 | 次日重复触发占比 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {int(fs.get('raw_triggers', 0))} | {int(fs.get('tradable_triggers', 0))} | "
                f"{int(fs.get('blocked_triggers', 0))} | {_fmt(fs.get('block_rate'), pct=True)} | "
                f"{_fmt(res.cluster_stats.get('mean_gap'), digits=1)} | "
                f"{_fmt(res.cluster_stats.get('next_bar_repeat_rate'), pct=True)} |",
            ]
        )

    if cfg.overview and res.warnings:
        lines.extend(["", "### 诊断告警"])
        for w in res.warnings:
            lines.append(f"- {w}")

    return _write_text("\n".join(lines), path)


def trigger_to_json(
    result: TriggerResult,
    *,
    path: Optional[Union[str, Path]] = None,
    indent: int = 2,
) -> str:
    """将离散触发评估摘要导出为带标准顶层信封的 JSON 字符串（可选落盘）"""
    res = _validate_trigger_result(result)
    return _dump_json("trigger", res.to_dict(), path=path, indent=indent)


def _build_horizon_table_html(res: TriggerResult) -> str:
    return _html_table(
        ["持有期", "有效样本", "均值收益", "月度等权均值", "中位收益", "t-stat", "胜率", "月度等权胜率", "盈利因子", "赔率", "P10 / P90", "平均 MAE", "平均 MFE"],
        _horizon_table_rows(res),
        sortable=True,
    )


def _build_event_study_svg(res: TriggerResult, max_points: int) -> str:
    es = res.event_study
    if not es or not es.get("offsets"):
        return '<div class="empty-chart">暂无足够事件样本绘制事件研究路径</div>'
    offsets = es["offsets"]
    mean_r = np.asarray(es["mean_return"], dtype=np.float64)
    se_r = np.asarray(es["se_return"], dtype=np.float64)
    mean_ex = np.asarray(es["mean_excess"], dtype=np.float64)
    n_off = len(offsets)
    x_lbls = [f"T{o:+d}" if o != 0 else "T=0" for o in offsets]
    zero_idx = offsets.index(0) if 0 in offsets else 0
    ticks = [(0, x_lbls[0]), (zero_idx, "T=0"), (n_off - 1, x_lbls[-1])]
    band = (mean_r - 1.96 * se_r, mean_r + 1.96 * se_r, "#2563eb")
    return svg_line_chart(
        [
            ("平均累计收益 (±1.96 SE)", mean_r, "#2563eb"),
            ("平均累计超额 (相对等权)", mean_ex, "#dc2626"),
        ],
        ticks,
        n_off,
        y_pct=True,
        zero_line=True,
        band=band,
        vlines=[(zero_idx, "触发日 T=0")],
        x_labels=x_lbls,
        max_points=max_points,
    )


def trigger_to_html(
    result: TriggerResult,
    *,
    config: Optional[ReportConfig] = None,
    path: Optional[Union[str, Path]] = None,
    title: str = "Trigger Signal Report",
) -> str:
    """将 TriggerResult 渲染为单文件自包含多 Tab 交互式离线 HTML 报告"""
    res = _validate_trigger_result(result)
    cfg = resolve_report_config(config)

    n_steps = int(res.n_steps)
    x_ticks = _resolve_x_ticks(res.dates, n_steps, res.tz)
    x_labels = _build_x_labels(res.dates, n_steps, res.tz)
    h_main = _primary_horizon(res)

    md_text = trigger_to_markdown(res, config=cfg, title=title)
    tabs: List[Tuple[str, str, str]] = []

    # ── Tab 1: 概览摘要（类 Markdown 高密度摘要页） ──
    if cfg.overview:
        st = res.horizon_stats.get(h_main, {}) if h_main is not None else {}
        block_r = float(res.filter_stats.get("block_rate", 0.0)) if res.filter_stats else 0.0
        cnt_tone = "danger" if res.total_triggers == 0 else ("warn" if res.total_triggers < 30 else "")
        blk_tone = "warn" if block_r > 0.1 else ""
        kpi_items = [
            ("总触发次数", f"{res.total_triggers:,}", cnt_tone),
            ("活跃步数 / 日均触发", f"{res.active_days} / {_fmt(res.total_triggers / max(res.n_steps, 1), digits=2)}", ""),
            (f"目标期胜率 (h={h_main})", _fmt(st.get("win_rate"), pct=True), ""),
            (f"盈亏比 Payoff (h={h_main})", _fmt(st.get("payoff_ratio")), ""),
            (f"月度等权均收益 (h={h_main})", _fmt(st.get("time_weighted_mean_return"), pct=True), ""),
            ("不可交易拦截率", _fmt(block_r, pct=True), blk_tone),
        ]
        ov_parts: List[str] = [f'<div class="card"><h2>核心指标速览</h2>{_render_kpi_cards(kpi_items)}</div>']

        if res.warnings:
            ov_parts.append(_render_warnings_html(res.warnings))

        peak_badge = (
            f'<span class="badge">最优持有期 h={res.peak_horizon}</span>'
            if res.peak_horizon is not None
            else ""
        )
        ov_parts.append(
            f'<div class="card"><h2>离散事件远期收益与 MAE/MFE{peak_badge}</h2>'
            f"{_build_horizon_table_html(res)}</div>"
        )

        if res.event_study:
            ov_parts.append(
                f'<div class="card"><h2>事件研究平均累计收益路径 (T=0 锚点)</h2>'
                f"{_build_event_study_svg(res, cfg.max_chart_points)}</div>"
            )

        tabs.append(("overview", "概览摘要", "".join(ov_parts)))

    # ── Tab 2: 事件路径 ──
    if cfg.trigger_event:
        ev_parts: List[str] = [
            f'<div class="card"><h2>事件研究路径 (Event Study, 均值 ± 1.96 SE 与相对超额)</h2>'
            f"{_build_event_study_svg(res, cfg.max_chart_points)}</div>"
        ]
        if res.horizons and res.horizon_stats:
            h_labels = [f"h={h}" for h in res.horizons if h in res.horizon_stats]
            h_vals = [
                float(res.horizon_stats[h].get("time_weighted_mean_return", float("nan")))
                for h in res.horizons
                if h in res.horizon_stats
            ]
            h_svg = svg_bar_chart(h_labels, h_vals, y_pct=True, digits=2)
            ev_parts.append(f'<div class="card"><h2>各持有期月度等权均值收益对比</h2>{h_svg}</div>')
        ev_parts.append(f'<div class="card"><h2>多周期统计明细表</h2>{_build_horizon_table_html(res)}</div>')
        tabs.append(("event", "事件路径", "".join(ev_parts)))

    # ── Tab 3: 盈亏与极值 ──
    if cfg.trigger_quality:
        q_parts: List[str] = []
        h_samples = res.horizon_samples(h_main) if h_main is not None else None
        if h_samples is not None:
            hist_svg = svg_histogram(h_samples[0], x_pct=True, digits=1)
            sc_svg = svg_scatter(h_samples[1], h_samples[2], h_samples[0], x_label="MAE", y_label="MFE")
            q_parts.append(
                f'<div class="grid-2">'
                f'<div class="card"><h2>单次收益分布直方图 (h={h_main})</h2>{hist_svg}</div>'
                f'<div class="card"><h2>MAE vs MFE 极值散点图 (h={h_main})</h2>{sc_svg}</div>'
                f"</div>"
            )

        diag_cards: List[str] = []
        if res.filter_stats:
            fs = res.filter_stats
            diag_cards.append(
                _card(
                    "可交易过滤拦截诊断",
                    _kv_table(
                        [
                            ("原始触发总数", f"{int(fs.get('raw_triggers', 0)):,}"),
                            ("有效可成交触发", f"{int(fs.get('tradable_triggers', 0)):,}"),
                            ("涨跌停/停牌拦截数", f"{int(fs.get('blocked_triggers', 0)):,}"),
                            ("拦截率", _fmt(fs.get("block_rate"), pct=True)),
                        ]
                    ),
                )
            )

        if res.cluster_stats:
            cs = res.cluster_stats
            diag_cards.append(
                _card(
                    "同标的连续触发聚簇统计",
                    _kv_table(
                        [
                            ("有效间隔样本数", f"{int(cs.get('n_gaps', 0)):,}"),
                            ("均值 / 中位间隔 (步)", f"{_fmt(cs.get('mean_gap'), digits=1)} / {_fmt(cs.get('median_gap'), digits=1)}"),
                            ("P10 / P90 间隔 (步)", f"{_fmt(cs.get('p10_gap'), digits=1)} / {_fmt(cs.get('p90_gap'), digits=1)}"),
                            ("次日连续重复触发占比", _fmt(cs.get("next_bar_repeat_rate"), pct=True)),
                        ]
                    ),
                )
            )

        if diag_cards:
            q_parts.append(f'<div class="grid-2">{"".join(diag_cards)}</div>')

        tabs.append(("quality", "盈亏与极值", "".join(q_parts)))

    # ── Tab 4: 频次与月度 ──
    if cfg.trigger_periods:
        p_parts: List[str] = []
        if res.trigger_counts_series.size > 0:
            trig_svg = svg_line_chart(
                [("逐 Bar 触发次数", res.trigger_counts_series.astype(np.float64), "#2563eb")],
                x_ticks,
                n_steps,
                y_pct=False,
                fill_area=True,
                x_labels=x_labels,
                max_points=cfg.max_chart_points,
            )
            p_parts.append(f'<div class="card"><h2>触发频率时序分布</h2>{trig_svg}</div>')

        if res.monthly_returns:
            hm_html = html_monthly_heatmap(res.monthly_returns, [])
            p_parts.append(
                f'<div class="card"><h2>离散信号月度收益热力图 (h={h_main})</h2>{hm_html}</div>'
            )

        tabs.append(("periods", "频次与月度", "".join(p_parts)))

    subtitle_html = (
        f"离散触发 | T={res.n_steps}, N={res.n_symbols} | 总触发: {res.total_triggers} "
        f"(多 {res.total_long} / 空 {res.total_short}) | 入场: {escape(res.entry)} | 时区: {escape(res.tz)}"
    )
    return _render_tabbed_html_document(
        title,
        subtitle_html,
        tabs,
        path,
        theme=cfg.theme,
        warnings_count=len(res.warnings),
        markdown_summary=md_text,
    )


def export_trigger_bundle(
    result: TriggerResult,
    directory: Union[str, Path],
    *,
    config: Optional[ReportConfig] = None,
    data_format: DataFormat = "csv",
    title: str = "Trigger Signal Report",
) -> Dict[str, Path]:
    """一键归档离散触发信号实验产物：摘要三件套 + series / triggers 明细"""
    res = _validate_trigger_result(result)
    cfg = resolve_report_config(config)
    return _export_report_bundle(
        directory,
        data_format,
        write_md=lambda p: trigger_to_markdown(res, config=cfg, path=p, title=title),
        write_json=lambda p: trigger_to_json(res, path=p),
        write_html=lambda p: trigger_to_html(res, config=cfg, path=p, title=title),
        tables=[("series", res.series_frame), ("triggers", res.triggers)],
    )
