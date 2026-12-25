"""
离散事件触发信号报表与实验归档导出模块 (cq.engine.report.trigger)

提供：
- `trigger_to_markdown`: 面向 Agent / 终端的可配置 Markdown 离散触发摘要（按主/子节点联动控制）
- `trigger_to_json`: 统一 4 段信封 (`metadata` / `metrics` / `tables` / `warnings`, schema `1.0`) 的结构化 JSON 摘要
- `trigger_to_html`: 多 Tab 离线自包含交互式 HTML（Tab 1 概览摘要、事件路径、盈亏与极值、频次与月度）
- `export_trigger_bundle`: 一键归档摘要 3 件套 + series / triggers 明细（CSV/JSON/Parquet）
"""

from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from cq.engine.report.common import (
    DataFormat,
    ReportConfig,
    _build_x_labels,
    _card,
    _date_bounds,
    _dump_json,
    _export_report_bundle,
    _fmt,
    _format_window_prefix,
    _html_table,
    _kv_table,
    _md_table,
    _monthly_matrix,
    _render_kpi_cards,
    _render_tabbed_html_document,
    _render_warnings_html,
    _resolve_x_ticks,
    _split_table,
    _to_int_or_none,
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
                str(_to_int_or_none(st.get("n_active_days")) or 0),
                _fmt(st["mean_return"], pct=True),
                _fmt(st.get("daily_mean_return"), pct=True),
                _fmt(st.get("time_weighted_mean_return"), pct=True),
                _fmt(st["median_return"], pct=True),
                _fmt(st.get("t_stat")),
                _fmt(st.get("daily_t_stat")),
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


def _direction_split_rows(res: TriggerResult) -> List[List[str]]:
    """构造离散事件多空方向拆分表行（Markdown 与 HTML 共享 SSOT）"""
    return [
        [
            str(h),
            str(_to_int_or_none(res.horizon_stats[h].get("n_long")) or 0),
            _fmt(res.horizon_stats[h].get("long_mean_return"), pct=True),
            _fmt(res.horizon_stats[h].get("long_win_rate"), pct=True),
            str(_to_int_or_none(res.horizon_stats[h].get("n_short")) or 0),
            _fmt(res.horizon_stats[h].get("short_mean_return"), pct=True),
            _fmt(res.horizon_stats[h].get("short_win_rate"), pct=True),
        ]
        for h in res.horizons
        if h in res.horizon_stats
    ]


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

    window_part = _format_window_prefix(res.dates, res.tz)
    peak_str = f"h={res.peak_horizon}" if res.peak_horizon is not None else "N/A"
    lines: List[str] = [
        f"## {title}",
        f"- {window_part}**Shape**: T={res.n_steps}, N={res.n_symbols} | "
        f"**Entry**: `{res.entry}` | **Tradable Filter**: `{res.respect_tradable}` | "
        f"**TZ**: `{res.tz}` | **Coverage**: {_fmt(res.coverage, pct=True)}",
        f"- **Triggers**: total={res.total_triggers} "
        f"(long={res.total_long}, short={res.total_short}) | "
        f"**Active Days**: {res.active_days} | **Peak Horizon**: `{peak_str}`",
    ]

    lines.extend(["", "### 离散事件多期统计（全样本 / 按步聚类 / 月度时间等权三口径）"])
    lines.extend(
        _md_table(
            ["Horizon", "Triggers", "Active Steps", "Mean Ret", "Step Mean", "TW Mean Ret", "Median", "t-stat", "Step t", "Win%", "TW Win%", "PF", "Payoff", "P10 / P90", "Avg MAE", "Avg MFE"],
            _horizon_table_rows(res),
        )
    )

    ls_rows = _direction_split_rows(res)
    if ls_rows:
        lines.extend(["", "### 多空方向拆分"])
        lines.extend(
            _md_table(
                ["Horizon", "Long N", "Long Mean", "Long Win%", "Short N", "Short Mean", "Short Win%"],
                ls_rows,
            )
        )

    if res.filter_stats:
        fs = res.filter_stats
        cs = res.cluster_stats
        lines.extend(
            [
                "",
                "### 可交易过滤与聚簇诊断",
                "| 原始触发 | 有效可成交 | 不可交易拦截 | 拦截率 | 有效间隔样本 | 均值 / 中位间隔 | P10 / P90 间隔 | 次日重复触发占比 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {int(fs.get('raw_triggers', 0))} | {int(fs.get('tradable_triggers', 0))} | "
                f"{int(fs.get('blocked_triggers', 0))} | {_fmt(fs.get('block_rate'), pct=True)} | "
                f"{int(cs.get('n_gaps', 0))} | "
                f"{_fmt(cs.get('mean_gap'), digits=1)} / {_fmt(cs.get('median_gap'), digits=1)} | "
                f"{_fmt(cs.get('p10_gap'), digits=1)} / {_fmt(cs.get('p90_gap'), digits=1)} | "
                f"{_fmt(cs.get('next_bar_repeat_rate'), pct=True)} |",
            ]
        )

    if res.warnings:
        lines.extend(["", "### 诊断告警"])
        for w in res.warnings:
            lines.append(f"- {w}")

    return _write_text("\n".join(lines), path)


def trigger_to_json(
    result: TriggerResult,
    *,
    name: Optional[str] = None,
    path: Optional[Union[str, Path]] = None,
    indent: int = 2,
) -> str:
    """将离散触发评估摘要导出为统一 4 段信封 JSON 字符串（可选落盘）"""
    res = _validate_trigger_result(result)
    start_d, end_d = _date_bounds(res.dates, res.tz)
    fs = res.filter_stats
    cs = res.cluster_stats
    es = res.event_study
    horizons_tbl: Dict[str, Any] = {
        str(h): {
            "n": _to_int_or_none(st.get("n_triggers")),
            "active_days": _to_int_or_none(st.get("n_active_days")),
            "n_long": _to_int_or_none(st.get("n_long")),
            "n_short": _to_int_or_none(st.get("n_short")),
            "mean": st.get("mean_return"),
            "daily_mean": st.get("daily_mean_return"),
            "median": st.get("median_return"),
            "std": st.get("std_return"),
            "t": st.get("t_stat"),
            "daily_t": st.get("daily_t_stat"),
            "win": st.get("win_rate"),
            "pf": st.get("profit_factor"),
            "payoff": st.get("payoff_ratio"),
            "p10": st.get("p10_return"),
            "p90": st.get("p90_return"),
            "mae": st.get("avg_mae"),
            "mfe": st.get("avg_mfe"),
            "tw_mean": st.get("time_weighted_mean_return"),
            "tw_win": st.get("time_weighted_win_rate"),
            "active_months": _to_int_or_none(st.get("n_active_months")),
            "long_mean": st.get("long_mean_return"),
            "long_win": st.get("long_win_rate"),
            "short_mean": st.get("short_mean_return"),
            "short_win": st.get("short_win_rate"),
        }
        for h in res.horizons
        if (st := res.horizon_stats.get(h)) is not None
    }
    event_study_tbl = (
        _split_table(
            ["offset", "mean_return", "se_return", "mean_excess", "n_obs"],
            [
                [int(o), mr, se, ex, _to_int_or_none(no)]
                for o, mr, se, ex, no in zip(
                    es["offsets"],
                    es["mean_return"],
                    es["se_return"],
                    es["mean_excess"],
                    es["n_obs"],
                )
            ],
        )
        if es and es.get("offsets")
        else None
    )
    return _dump_json(
        "trigger",
        name=name,
        start=start_d,
        end=end_d,
        n_steps=res.n_steps,
        n_symbols=res.n_symbols,
        tz=res.tz,
        config={
            "entry": res.entry,
            "respect_tradable": res.respect_tradable,
            "horizons": list(res.horizons),
        },
        metrics={
            "coverage": res.coverage,
            "total": res.total_triggers,
            "long": res.total_long,
            "short": res.total_short,
            "active_days": res.active_days,
            "peak_horizon": res.peak_horizon,
            "filter": (
                {
                    "raw": _to_int_or_none(fs.get("raw_triggers")),
                    "tradable": _to_int_or_none(fs.get("tradable_triggers")),
                    "blocked": _to_int_or_none(fs.get("blocked_triggers")),
                    "block_rate": fs.get("block_rate"),
                }
                if fs
                else None
            ),
            "cluster": (
                {
                    "n_gaps": _to_int_or_none(cs.get("n_gaps")),
                    "mean_gap": cs.get("mean_gap"),
                    "median_gap": cs.get("median_gap"),
                    "p10_gap": cs.get("p10_gap"),
                    "p90_gap": cs.get("p90_gap"),
                    "next_repeat": cs.get("next_bar_repeat_rate"),
                }
                if cs
                else None
            ),
        },
        tables={
            "horizons": horizons_tbl,
            "monthly": _monthly_matrix(res.monthly_returns),
            "event_study": event_study_tbl,
        },
        warnings=res.warnings,
        path=path,
        indent=indent,
    )


def _build_horizon_table_html(res: TriggerResult) -> str:
    return _html_table(
        ["持有期", "有效样本", "活跃步数", "均值收益", "按步等权均值", "月度等权均值", "中位收益", "t-stat", "按步聚类 t", "胜率", "月度等权胜率", "盈利因子", "赔率", "P10 / P90", "平均 MAE", "平均 MFE"],
        _horizon_table_rows(res),
        sortable=True,
    )


def _build_direction_split_html(res: TriggerResult) -> str:
    ls_rows = _direction_split_rows(res)
    if not ls_rows:
        return ""
    return _card(
        "多空方向拆分",
        _html_table(
            ["持有期", "做多样本", "做多均值", "做多胜率", "做空样本", "做空均值", "做空胜率"],
            ls_rows,
            sortable=True,
        ),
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
    dir_html = _build_direction_split_html(res)
    if dir_html:
        ov_parts.append(dir_html)

    if res.event_study:
        ov_parts.append(
            f'<div class="card"><h2>事件研究平均累计收益路径 (T=0 锚点)</h2>'
            f"{_build_event_study_svg(res, cfg.max_chart_points)}</div>"
        )

    tabs.append(("overview", "概览摘要", "".join(ov_parts)))

    # ── Tab 2: 事件路径 ──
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
    if dir_html:
        ev_parts.append(dir_html)
    tabs.append(("event", "事件路径", "".join(ev_parts)))

    # ── Tab 3: 盈亏与极值 ──
    q_parts: List[str] = []
    h_samples = res.horizon_samples(h_main) if h_main is not None else None
    if h_samples is not None:
        hist_svg = svg_histogram(h_samples[0], x_pct=True, digits=1, show_sigma=True)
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
    p_parts: List[str] = []
    if res.trigger_counts_series.size > 0:
        cnt_series: List[Tuple[str, np.ndarray, str]] = [
            ("总触发次数", res.trigger_counts_series.astype(np.float64), "#2563eb")
        ]
        # 双向触发时叠加多/空分色曲线；纯单向时避免与总触发完全重合
        if res.total_long > 0 and res.total_short > 0:
            sf = res.series_frame
            cnt_series.append(("做多触发", sf["long_count"].to_numpy().astype(np.float64), "#dc2626"))
            cnt_series.append(("做空触发", sf["short_count"].to_numpy().astype(np.float64), "#16a34a"))
        trig_svg = svg_line_chart(
            cnt_series,
            x_ticks,
            n_steps,
            y_pct=False,
            fill_area=(len(cnt_series) == 1),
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

    window_html = _format_window_prefix(res.dates, res.tz, html=True)
    subtitle_html = (
        f"{window_html}离散触发 | T={res.n_steps}, N={res.n_symbols} | 总触发: {res.total_triggers} "
        f"(多 {res.total_long} / 空 {res.total_short}) | 覆盖率: {_fmt(res.coverage, pct=True)} | "
        f"入场: {escape(res.entry)} | 时区: {escape(res.tz)} | 可交易过滤: {res.respect_tradable}"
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
    data_format: DataFormat = "parquet",
    name: Optional[str] = None,
    title: str = "Trigger Signal Report",
) -> Dict[str, Path]:
    """一键归档离散触发信号实验产物：摘要文件 + series / triggers 明细"""
    res = _validate_trigger_result(result)
    cfg = resolve_report_config(config)
    return _export_report_bundle(
        directory,
        data_format,
        write_md=lambda p: trigger_to_markdown(res, config=cfg, path=p, title=title),
        write_json=lambda p: trigger_to_json(res, name=name, path=p),
        write_html=lambda p: trigger_to_html(res, config=cfg, path=p, title=title),
        tables=[("series", res.series_frame), ("triggers", res.triggers)],
    )
