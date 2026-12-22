"""
连续横截面因子评估报表与实验归档导出模块 (cq.engine.report.factor)

提供：
- `factor_to_markdown`: 面向 Agent / 终端的可配置 Markdown 因子摘要（按主/子节点联动控制）
- `factor_to_json`: 统一 4 段信封 (`metadata` / `metrics` / `tables` / `warnings`, schema `1.0`) 的结构化 JSON 摘要
- `factor_to_html`: 多 Tab 离线自包含交互式 HTML（Tab 1 概览摘要、IC 与衰减、分层与收益、质量与分布）
- `export_factor_bundle`: 一键归档摘要 3 件套 + series 明细（CSV/JSON/Parquet）+ 可选原始因子 Parquet
"""

from html import escape
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

from cq.engine.panel_ops import matrix_dict_to_frame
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
    _render_kpi_cards,
    _render_tabbed_html_document,
    _render_warnings_html,
    _resolve_x_ticks,
    _to_int_or_none,
    _write_dataframe,
    _write_text,
    resolve_report_config,
)
from cq.engine.report.svg import svg_bar_chart, svg_line_chart
from cq.engine.signal.factor import FactorResult

_QUANTILE_PALETTE: Tuple[str, ...] = (
    "#16a34a",
    "#0ea5e9",
    "#6366f1",
    "#f59e0b",
    "#dc2626",
    "#8b5cf6",
    "#14b8a6",
    "#ec4899",
    "#84cc16",
    "#ef4444",
)


def _validate_factor_result(result: FactorResult) -> FactorResult:
    if not isinstance(result, FactorResult):
        raise TypeError(f"result 必须为 FactorResult 实例，实际为 {type(result).__name__}。")
    return result


def _ic_table_rows(res: FactorResult) -> List[List[str]]:
    """构造多周期 IC / RankIC 与多空统计表格行（Markdown 与 HTML 共享 SSOT）"""
    rows: List[List[str]] = []
    for h in res.horizons:
        if h not in res.ic_summary or h not in res.long_short_summary:
            continue
        ic = res.ic_summary[h]
        ls = res.long_short_summary[h]
        mono_str = "N/A (Q<3)" if res.quantiles < 3 else _fmt(res.quantile_monotonicity.get(h))
        rows.append(
            [
                str(h),
                str(int(ic["n_obs"])),
                _fmt(ic["ic_mean"], digits=4),
                _fmt(ic["icir"]),
                _fmt(ic.get("ic_t_stat")),
                _fmt(ic.get("ic_win_rate"), pct=True),
                _fmt(ic["rank_ic_mean"], digits=4),
                _fmt(ic["rank_icir"]),
                _fmt(ic.get("rank_ic_t_stat")),
                _fmt(ic["rank_ic_win_rate"], pct=True),
                mono_str,
                _fmt(ls["mean"], pct=True),
                _fmt(ls["sharpe"]),
                _fmt(ls.get("max_drawdown"), pct=True),
            ]
        )
    return rows


def _top_excess_rows(res: FactorResult) -> List[List[str]]:
    return [
        [
            str(h),
            _fmt(res.top_excess_summary[h]["mean"], pct=True),
            _fmt(res.top_excess_summary[h]["std"], pct=True),
            _fmt(res.top_excess_summary[h]["sharpe"]),
            _fmt(res.top_excess_summary[h]["win_rate"], pct=True),
        ]
        for h in res.horizons
        if h in res.top_excess_summary
    ]


def _quantile_return_table_data(res: FactorResult) -> Tuple[List[str], List[List[str]]]:
    """构造多周期分层单期均值收益表头与行（Markdown 与 HTML 共享 SSOT）"""
    if not res.quantile_returns:
        return [], []
    q_count = max(len(arr) for arr in res.quantile_returns.values())
    if q_count <= 0:
        return [], []
    headers = ["Horizon"] + [f"Q{i + 1}" for i in range(q_count)]
    rows = [
        [str(h)]
        + [
            _fmt(res.quantile_returns[h][i], pct=True) if i < len(res.quantile_returns[h]) else "N/A"
            for i in range(q_count)
        ]
        for h in res.horizons
        if h in res.quantile_returns
    ]
    return headers, rows


def factor_to_markdown(
    result: FactorResult,
    *,
    config: Optional[ReportConfig] = None,
    path: Optional[Union[str, Path]] = None,
    title: str = "Factor Analysis Report",
) -> str:
    """将 FactorResult 渲染为可配置的紧凑 Markdown 报告"""
    res = _validate_factor_result(result)
    cfg = resolve_report_config(config)

    window_part = _format_window_prefix(res.dates, res.tz)
    lines: List[str] = [
        f"## {title}",
        f"- {window_part}**Shape**: T={res.n_steps}, N={res.n_symbols} | "
        f"**Entry**: `{res.entry}` | **Tradable Filter**: `{res.respect_tradable}` | "
        f"**TZ**: `{res.tz}` | **Coverage**: {_fmt(res.coverage, pct=True)}",
        f"- **Rank Autocorr (Lag 1/5/10)**: "
        f"{_fmt(res.rank_autocorr_lags.get(1, res.rank_autocorr), digits=4)} / "
        f"{_fmt(res.rank_autocorr_lags.get(5), digits=4)} / "
        f"{_fmt(res.rank_autocorr_lags.get(10), digits=4)} | "
        f"**Top-Q Daily Turnover**: {_fmt(res.top_quantile_turnover, pct=True)}",
    ]

    lines.extend(["", "### IC / RankIC 与多空统计"])
    lines.extend(
        _md_table(
            ["Horizon", "Obs", "IC Mean", "ICIR", "IC t-stat", "IC Win%", "RankIC Mean", "RankICIR", "RankIC t-stat", "RankIC Win%", "Mono", "LS Mean", "LS Sharpe", "LS MDD"],
            _ic_table_rows(res),
        )
    )

    q_headers, q_rows = _quantile_return_table_data(res)
    if q_headers and q_rows:
        lines.extend(["", "### 分层单期均值收益"])
        lines.extend(_md_table(q_headers, q_rows))

    if res.top_excess_summary:
        lines.extend(["", "### Top 分组纯多头超额 (Top - Equal Weight)"])
        lines.extend(
            _md_table(
                ["Horizon", "Top Excess Mean", "Top Excess Std", "Top Excess Sharpe", "Top Excess Win%"],
                _top_excess_rows(res),
            )
        )

    if res.quantile_turnover.size > 0:
        lines.extend(
            [
                "",
                "### 全分组日均单边换手率",
                "| " + " | ".join(f"Q{i + 1}" for i in range(res.quantile_turnover.size)) + " |",
                "| " + " | ".join("---:" for _ in range(res.quantile_turnover.size)) + " |",
                "| " + " | ".join(_fmt(v, pct=True) for v in res.quantile_turnover) + " |",
            ]
        )

    if res.distribution:
        d = res.distribution
        lines.extend(
            [
                "",
                "### 因子值分布摘要",
                "| 有效样本 | 均值 | 标准差 | 偏度 | 峰度 | 零值占比 | P01 / P05 / P25 / P50 / P75 / P95 / P99 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {int(d.get('n_valid', 0))} | {_fmt(d.get('mean'), digits=4)} | {_fmt(d.get('std'), digits=4)} | "
                f"{_fmt(d.get('skew'))} | {_fmt(d.get('kurtosis'))} | {_fmt(d.get('zero_ratio'), pct=True)} | "
                f"{_fmt(d.get('p01'))} / {_fmt(d.get('p05'))} / {_fmt(d.get('p25'))} / {_fmt(d.get('p50'))} / "
                f"{_fmt(d.get('p75'))} / {_fmt(d.get('p95'))} / {_fmt(d.get('p99'))} |",
            ]
        )

    if res.warnings:
        lines.extend(["", "### 诊断告警"])
        for w in res.warnings:
            lines.append(f"- {w}")

    return _write_text("\n".join(lines), path)


def factor_to_json(
    result: FactorResult,
    *,
    name: Optional[str] = None,
    path: Optional[Union[str, Path]] = None,
    indent: int = 2,
) -> str:
    """将连续因子评估摘要导出为统一 4 段信封 JSON 字符串（可选落盘）"""
    res = _validate_factor_result(result)
    start_d, end_d = _date_bounds(res.dates, res.tz)
    horizons_tbl: Dict[str, Any] = {}
    for h in res.horizons:
        ic = res.ic_summary.get(h, {})
        ls = res.long_short_summary.get(h)
        te = res.top_excess_summary.get(h)
        q_arr = res.quantile_returns.get(h)
        horizons_tbl[str(h)] = {
            "n_obs": _to_int_or_none(ic.get("n_obs")),
            "ic": ic.get("ic_mean"),
            "ic_std": ic.get("ic_std"),
            "icir": ic.get("icir"),
            "ic_win": ic.get("ic_win_rate"),
            "ic_t": ic.get("ic_t_stat"),
            "rank_ic": ic.get("rank_ic_mean"),
            "rank_ic_std": ic.get("rank_ic_std"),
            "rank_icir": ic.get("rank_icir"),
            "rank_ic_win": ic.get("rank_ic_win_rate"),
            "rank_ic_t": ic.get("rank_ic_t_stat"),
            "quantiles": q_arr.tolist() if q_arr is not None else None,
            "mono": None if res.quantiles < 3 else res.quantile_monotonicity.get(h),
            "ls": (
                {
                    "mean": ls.get("mean"),
                    "std": ls.get("std"),
                    "sharpe": ls.get("sharpe"),
                    "mdd": ls.get("max_drawdown"),
                }
                if ls is not None
                else None
            ),
            "top_excess": (
                {
                    "mean": te.get("mean"),
                    "std": te.get("std"),
                    "sharpe": te.get("sharpe"),
                    "win": te.get("win_rate"),
                }
                if te is not None
                else None
            ),
        }
    dist_tbl = (
        {
            "n_valid": _to_int_or_none(res.distribution.get("n_valid")),
            **{k: v for k, v in res.distribution.items() if k != "n_valid"},
        }
        if res.distribution
        else None
    )
    autocorr = (
        {str(k): v for k, v in sorted(res.rank_autocorr_lags.items())}
        if res.rank_autocorr_lags
        else {"1": res.rank_autocorr}
    )
    return _dump_json(
        "factor",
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
            "quantiles": res.quantiles,
        },
        metrics={
            "coverage": res.coverage,
            "rank_autocorr": autocorr,
            "quantile_turnover": res.quantile_turnover.tolist(),
        },
        tables={
            "horizons": horizons_tbl,
            "distribution": dist_tbl,
        },
        warnings=res.warnings,
        path=path,
        indent=indent,
    )


def _build_ic_table_html(res: FactorResult) -> str:
    return _html_table(
        ["持有期", "有效步数", "IC 均值", "ICIR", "IC t-stat", "IC 胜率", "RankIC 均值", "RankICIR", "RankIC t", "RankIC 胜率", "单调性", "多空均值", "多空夏普", "多空回撤"],
        _ic_table_rows(res),
        sortable=True,
    )


def factor_to_html(
    result: FactorResult,
    *,
    config: Optional[ReportConfig] = None,
    path: Optional[Union[str, Path]] = None,
    title: str = "Factor Analysis Report",
) -> str:
    """将 FactorResult 渲染为单文件自包含多 Tab 交互式离线 HTML 报告"""
    res = _validate_factor_result(result)
    cfg = resolve_report_config(config)

    n_steps = int(res.n_steps)
    x_ticks = _resolve_x_ticks(res.dates, n_steps, res.tz)
    x_labels = _build_x_labels(res.dates, n_steps, res.tz)
    h0 = res.horizons[0] if res.horizons else None

    md_text = factor_to_markdown(res, config=cfg, title=title)
    tabs: List[Tuple[str, str, str]] = []

    # ── Tab 1: 概览摘要（类 Markdown 高密度摘要页） ──
    ov_parts: List[str] = []
    if h0 is not None and h0 in res.ic_summary:
        ic0 = res.ic_summary[h0]
        te0 = res.top_excess_summary.get(h0, {})
        mono0 = res.quantile_monotonicity.get(h0, float("nan"))
        ric_mean = ic0.get("rank_ic_mean", float("nan"))
        ric_tone = "good" if (np.isfinite(ric_mean) and abs(ric_mean) >= 0.03) else ""
        cov_tone = "danger" if res.coverage < 0.5 else ("warn" if res.coverage < 0.8 else "")
        to_tone = (
            "warn"
            if (np.isfinite(res.top_quantile_turnover) and res.top_quantile_turnover > 0.7)
            else ""
        )
        kpi_items = [
            (f"RankIC 均值 (h={h0})", _fmt(ric_mean, digits=4), ric_tone),
            (f"RankICIR (h={h0})", _fmt(ic0.get("rank_icir")), ""),
            (f"Top 超额夏普 (h={h0})", _fmt(te0.get("sharpe")), ""),
            (f"分层单调性 (h={h0})", _fmt(mono0), ""),
            ("Top 组日均换手", _fmt(res.top_quantile_turnover, pct=True), to_tone),
            ("有效覆盖率", _fmt(res.coverage, pct=True), cov_tone),
        ]
        ov_parts.append(f'<div class="card"><h2>核心指标速览</h2>{_render_kpi_cards(kpi_items)}</div>')

    if res.warnings:
        ov_parts.append(_render_warnings_html(res.warnings))

    ov_parts.append(
        f'<div class="card"><h2>多周期 IC / RankIC 与多空总表</h2>{_build_ic_table_html(res)}</div>'
    )

    if res.long_short_cum_returns.size > 0 or res.top_excess_cum_returns.size > 0:
        hero_series: List[Tuple[str, np.ndarray, str]] = []
        if res.long_short_cum_returns.size > 0:
            hero_series.append(("多空累计净值 (Top - Bottom)", res.long_short_cum_returns, "#2563eb"))
        if res.top_excess_cum_returns.size > 0:
            hero_series.append(("Top 纯多头超额净值 (Top - EW)", res.top_excess_cum_returns, "#dc2626"))
        hero_svg = svg_line_chart(
            hero_series,
            x_ticks,
            n_steps,
            x_labels=x_labels,
            max_points=cfg.max_chart_points,
            allow_log=True,
        )
        ov_parts.append(f'<div class="card"><h2>核心净值预览</h2>{hero_svg}</div>')

    tabs.append(("overview", "概览摘要", "".join(ov_parts)))

    # ── Tab 2: IC 与衰减 ──
    ic_parts: List[str] = []
    if h0 is not None and h0 in res.rank_ic_series:
        ric_s = np.asarray(res.rank_ic_series[h0], dtype=np.float64)
        cum_ric = np.cumsum(np.where(np.isfinite(ric_s), ric_s, 0.0))
        ic_series_list: List[Tuple[str, np.ndarray, str]] = [
            (f"累计 RankIC (h={h0})", cum_ric, "#2563eb")
        ]
        if h0 in res.ic_series:
            ic_s = np.asarray(res.ic_series[h0], dtype=np.float64)
            cum_ic = np.cumsum(np.where(np.isfinite(ic_s), ic_s, 0.0))
            ic_series_list.append((f"累计 IC (h={h0})", cum_ic, "#9ca3af"))
        ic_svg = svg_line_chart(
            ic_series_list,
            x_ticks,
            n_steps,
            y_pct=False,
            zero_line=True,
            x_labels=x_labels,
            sync_group="factor-ic",
            max_points=cfg.max_chart_points,
        )
        ic_parts.append(f'<div class="card"><h2>累计 IC / RankIC 曲线</h2>{ic_svg}</div>')

    sub_grid: List[str] = []
    if res.horizons:
        dec_labels = [f"T+{h}" for h in res.horizons if h in res.ic_summary]
        dec_vals = [
            float(res.ic_summary[h]["rank_ic_mean"])
            for h in res.horizons
            if h in res.ic_summary
        ]
        dec_svg = svg_bar_chart(dec_labels, dec_vals, width=480, height=220, y_pct=False, digits=4)
        sub_grid.append(f'<div class="card"><h2>多期 RankIC 衰减 (IC Decay)</h2>{dec_svg}</div>')

    if res.rank_autocorr_lags:
        ac_labels = [f"Lag-{lag}" for lag in sorted(res.rank_autocorr_lags.keys())]
        ac_vals = [float(res.rank_autocorr_lags[lag]) for lag in sorted(res.rank_autocorr_lags.keys())]
        ac_svg = svg_bar_chart(
            ac_labels, ac_vals, width=480, height=220, y_pct=False, digits=3, pos_color="#2563eb"
        )
        sub_grid.append(f'<div class="card"><h2>多阶因子秩自相关</h2>{ac_svg}</div>')

    if sub_grid:
        ic_parts.append(f'<div class="grid-2">{"".join(sub_grid)}</div>')

    ic_parts.append(f'<div class="card"><h2>IC / RankIC 详细统计表</h2>{_build_ic_table_html(res)}</div>')
    tabs.append(("ic", "IC 与衰减", "".join(ic_parts)))

    # ── Tab 3: 分层与收益 ──
    q_parts: List[str] = []
    if res.quantile_cum_returns.ndim == 2 and res.quantile_cum_returns.shape[0] > 0:
        n_q = res.quantile_cum_returns.shape[1]
        q_series = [
            (
                f"Q{q + 1}" + (" (Bottom)" if q == 0 else (" (Top)" if q == n_q - 1 else "")),
                res.quantile_cum_returns[:, q],
                _QUANTILE_PALETTE[q % len(_QUANTILE_PALETTE)],
            )
            for q in range(n_q)
        ]
        q_cum_svg = svg_line_chart(
            q_series,
            x_ticks,
            n_steps,
            x_labels=x_labels,
            sync_group="factor-q",
            max_points=cfg.max_chart_points,
            allow_log=True,
        )
        q_parts.append(f'<div class="card"><h2>分组累计净值曲线 (Q1~Q{n_q}, h={h0})</h2>{q_cum_svg}</div>')

    if res.long_short_cum_returns.size > 0 or res.top_excess_cum_returns.size > 0:
        ls_series: List[Tuple[str, np.ndarray, str]] = []
        if res.long_short_cum_returns.size > 0:
            ls_series.append(("多空累计净值 (Top - Bottom)", res.long_short_cum_returns, "#2563eb"))
        if res.top_excess_cum_returns.size > 0:
            ls_series.append(("Top 纯多头超额净值 (Top - EW)", res.top_excess_cum_returns, "#dc2626"))
        ls_svg = svg_line_chart(
            ls_series,
            x_ticks,
            n_steps,
            x_labels=x_labels,
            sync_group="factor-q",
            max_points=cfg.max_chart_points,
            allow_log=True,
        )
        q_parts.append(f'<div class="card"><h2>多空与 Top 超额累计净值</h2>{ls_svg}</div>')

    q_grid: List[str] = []
    if h0 is not None and h0 in res.quantile_returns:
        q_arr = res.quantile_returns[h0]
        q_labels = [f"Q{i + 1}" for i in range(len(q_arr))]
        q_svg = svg_bar_chart(q_labels, q_arr, width=480, height=220, y_pct=True, digits=2)
        q_grid.append(f'<div class="card"><h2>分层单期均值收益 (h={h0})</h2>{q_svg}</div>')

    if res.quantile_turnover.size > 0:
        to_labels = [f"Q{i + 1}" for i in range(res.quantile_turnover.size)]
        to_svg = svg_bar_chart(
            to_labels,
            res.quantile_turnover,
            width=480,
            height=220,
            y_pct=True,
            digits=1,
            pos_color="#0ea5e9",
        )
        q_grid.append(f'<div class="card"><h2>各分组日均单边换手率</h2>{to_svg}</div>')

    if q_grid:
        q_parts.append(f'<div class="grid-2">{"".join(q_grid)}</div>')

    q_headers, q_rows = _quantile_return_table_data(res)
    if q_headers and q_rows:
        q_parts.append(
            _card(
                "多周期分层单期均值收益",
                _html_table(["持有期"] + q_headers[1:], q_rows, sortable=True),
            )
        )

    if res.top_excess_summary:
        q_parts.append(
            _card(
                "Top 分组纯多头超额 (Top - Equal Weight)",
                _html_table(["持有期", "超额均值", "超额波动", "超额夏普", "超额胜率"], _top_excess_rows(res), sortable=True),
            )
        )

    tabs.append(("quantiles", "分层与收益", "".join(q_parts)))

    # ── Tab 4: 质量与分布 ──
    qual_parts: List[str] = []
    if res.coverage_series.size > 0:
        cov_svg = svg_line_chart(
            [("每日有效覆盖率", res.coverage_series, "#0ea5e9")],
            x_ticks,
            n_steps,
            y_pct=True,
            fill_area=True,
            x_labels=x_labels,
            max_points=cfg.max_chart_points,
        )
        qual_parts.append(_card("有效覆盖率时序分布", cov_svg))

    if res.distribution:
        d = res.distribution
        qual_parts.append(
            _card(
                "因子值全样本分布摘要",
                _kv_table(
                    [
                        ("有效观测总数", f"{int(d.get('n_valid', 0)):,}", "零值占比", _fmt(d.get("zero_ratio"), pct=True)),
                        ("均值", _fmt(d.get("mean"), digits=4), "标准差", _fmt(d.get("std"), digits=4)),
                        ("偏度 (Skew)", _fmt(d.get("skew")), "超额峰度 (Kurt)", _fmt(d.get("kurtosis"))),
                        ("P01 / P05", f"{_fmt(d.get('p01'))} / {_fmt(d.get('p05'))}", "P25 / P50 / P75", f"{_fmt(d.get('p25'))} / {_fmt(d.get('p50'))} / {_fmt(d.get('p75'))}"),
                        ("P95 / P99", f"{_fmt(d.get('p95'))} / {_fmt(d.get('p99'))}", "秩自相关 (1/5/10)", f"{_fmt(res.rank_autocorr_lags.get(1), digits=3)} / {_fmt(res.rank_autocorr_lags.get(5), digits=3)} / {_fmt(res.rank_autocorr_lags.get(10), digits=3)}"),
                    ]
                ),
            )
        )

    tabs.append(("quality", "质量与分布", "".join(qual_parts)))

    window_html = _format_window_prefix(res.dates, res.tz, html=True)
    subtitle_html = (
        f"{window_html}连续因子 | T={res.n_steps}, N={res.n_symbols} | 分组: {res.quantiles} | "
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


def export_factor_bundle(
    result: FactorResult,
    directory: Union[str, Path],
    *,
    config: Optional[ReportConfig] = None,
    data_format: DataFormat = "parquet",
    raw_factor: Optional[np.ndarray] = None,
    raw_dtype: Literal["float32", "float64"] = "float32",
    name: Optional[str] = None,
    title: str = "Factor Analysis Report",
) -> Dict[str, Path]:
    """一键归档连续因子研究实验产物：摘要文件 + series 明细 + 可选原始因子 Parquet"""
    res = _validate_factor_result(result)
    cfg = resolve_report_config(config)
    files = _export_report_bundle(
        directory,
        data_format,
        write_md=lambda p: factor_to_markdown(res, config=cfg, path=p, title=title),
        write_json=lambda p: factor_to_json(res, name=name, path=p),
        write_html=lambda p: factor_to_html(res, config=cfg, path=p, title=title),
        tables=[("series", res.series_frame)],
    )
    if raw_factor is not None:
        raw_arr = np.asarray(raw_factor)
        if raw_arr.ndim != 2 or raw_arr.shape != (res.n_steps, res.n_symbols):
            raise ValueError(
                f"raw_factor 形状必须为 {(res.n_steps, res.n_symbols)}，实际为 {raw_arr.shape}。"
            )
        raw_df = matrix_dict_to_frame(
            res.dates,
            res.symbols,
            {"factor": raw_arr},
            drop_nan=True,
            drop_zero=False,
            float_dtype=raw_dtype,
            tz=res.tz,
        )
        raw_path = Path(directory) / "factor.parquet"
        _write_dataframe(raw_df, raw_path, "parquet")
        files["raw_factor"] = raw_path
    return files
