"""
报表公共配置、格式化、JSON 信封与多 Tab 交互式离线 HTML 文档骨架 (cq.engine.report.common)

单点维护：
- `resolve_report_config` / `resolve_export_options`（消费 `cq.engine.config.ReportConfig`）
- 数值格式化 `_fmt`、安全文本/表格写盘 `_write_text` / `_write_dataframe`（CSV / JSON / Parquet）
- 统一 JSON 摘要信封 `_dump_json`（strict `allow_nan=False`）
- 离线单文件多 Tab HTML 骨架（Light/Dark 主题切换、双栏网格、异常徽章、零依赖原生 JS 交互）
"""

from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from string import Formatter
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
import polars as pl

from cq.engine.config import (
    EXPORT_SUMMARY_FORMATS,
    ReportConfig,
    _validate_optional_str,
    resolve_config_path,
)
from cq.engine.panel_ops import sanitize_json_value
from cq.engine.time_utils import ts_array_to_iso_series, ts_to_iso_str
from cq.engine.version import __version__ as ENGINE_VERSION

REPORT_SCHEMA_VERSION: str = "1.0"

DataFormat = Literal["csv", "json", "parquet"]


def resolve_report_config(config: Optional[ReportConfig]) -> ReportConfig:
    """校验并返回有效 ReportConfig（None 时默认全开）"""
    if config is None:
        return ReportConfig()
    if not isinstance(config, ReportConfig):
        raise TypeError(f"config 必须为 ReportConfig 实例或 None，实际为 {type(config).__name__}。")
    return config


_ALLOWED_REPORT_DIR_VARS: Tuple[str, ...] = ("name", "type")
_INVALID_PATH_NAME_CHARS: frozenset[str] = frozenset('<>:"|?*\0')


def expand_report_dir_template(
    template: str,
    *,
    name: Optional[str],
    report_type: str,
) -> str:
    """
    展开 `report.dir` 白名单占位符（仅支持 `{name}` / `{type}` 与 `{{` / `}}` 字面量转义）。
    Fail-Fast：未知占位符、格式修饰符、缺失/空白 `name` 或路径穿越字符立即抛 ValueError；
    仅在实际引用 `{name}` 时校验证明路径安全性，不影响无宏场景的自由命名。
    """
    parts: List[str] = []
    for literal_text, field_name, format_spec, conversion in Formatter().parse(template):
        parts.append(literal_text)
        if field_name is None:
            continue
        if conversion is not None or format_spec:
            raise ValueError(
                f"report.dir 占位符 {{{field_name}}} 不支持格式修饰符或转换标志。"
            )
        if field_name not in _ALLOWED_REPORT_DIR_VARS:
            raise ValueError(
                f"report.dir 包含未知占位符 {{{field_name}}}，仅支持 {{name}} 与 {{type}}。"
            )
        if field_name == "type":
            parts.append(report_type)
            continue
        if name is None or not name.strip():
            raise ValueError(
                "report.dir 引用了 {name} 占位符，但未提供有效的 name。"
            )
        clean_name = name.strip()
        if (
            clean_name in (".", "..")
            or clean_name.endswith(".")
            or "/" in clean_name
            or "\\" in clean_name
            or any(ch in _INVALID_PATH_NAME_CHARS for ch in clean_name)
        ):
            raise ValueError(
                f"report.dir 引用了 {{name}}，但 name={name!r} 包含非法路径字符或目录穿越片段。"
            )
        parts.append(clean_name)
    return "".join(parts)


def resolve_export_options(
    directory: Optional[Union[str, Path]],
    config: Optional[ReportConfig],
    *,
    name: Optional[str],
    run_name: Optional[str],
    report_type: str,
    base_dir: Optional[Path] = None,
) -> Tuple[Path, ReportConfig, DataFormat, Optional[str]]:
    """
    统一解析 Run.export() 参数（DRY SSOT）：
    - `config` 接收 `ReportConfig` 或 `None`（顶层门面负责解包 `EngineConfig`）；
    - `data_format` 唯一取自 `report_cfg.data_format`；
    - 显式 `directory` 按调用方字面路径（相对 CWD）优先，不做宏展开且不消费 `base_dir`；
    - 未传 `directory` 时展开 `report_cfg.dir` 占位符并按 `base_dir`（配置文件目录或 CWD）解析。
    """
    effective_name = (
        _validate_optional_str(name, "name") if name is not None else run_name
    )
    report_cfg = resolve_report_config(config)

    final_data_format: DataFormat = report_cfg.data_format
    if directory is not None:
        out_dir = Path(directory)
    elif report_cfg.dir is not None:
        expanded_dir = expand_report_dir_template(
            report_cfg.dir,
            name=effective_name,
            report_type=report_type,
        )
        out_dir = resolve_config_path(expanded_dir, base_dir)
    else:
        raise ValueError(
            "未指定导出目录：请传入 directory 参数或在 ReportConfig.dir 中配置。"
        )
    return out_dir, report_cfg, final_data_format, effective_name


def _fmt(val: Any, *, pct: bool = False, digits: int = 2, comma: bool = False) -> str:
    """将数值格式化为可读文本，严格区分 NaN('N/A') 与 ±inf（全局 SSOT）"""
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


def _write_text(text: str, path: Optional[Union[str, Path]]) -> str:
    """按需将文本以 UTF-8 写入磁盘（自动建父目录）并返回原文本"""
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text


def _write_dataframe(
    df: pl.DataFrame,
    path: Path,
    data_format: DataFormat,
) -> Path:
    """统一将 Polars 明细表落盘为 CSV、JSON 或 Zstd 压缩 Parquet"""
    if data_format not in ("csv", "json", "parquet"):
        raise ValueError(
            f"data_format 必须为 'csv'、'json' 或 'parquet'，实际为 {data_format!r}。"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if data_format == "csv":
        df.write_csv(path)
    elif data_format == "json":
        df.write_json(path)
    else:
        df.write_parquet(path, compression="zstd")
    return path


def _date_bounds(dates: np.ndarray, tz: str) -> Tuple[Optional[str], Optional[str]]:
    """从 UTC 毫秒时间戳数组提取目标时区首尾日期（空数组返回 (None, None)）"""
    if dates.size == 0:
        return None, None
    return (
        ts_to_iso_str(int(dates[0]), "%Y-%m-%d", tz=tz),
        ts_to_iso_str(int(dates[-1]), "%Y-%m-%d", tz=tz),
    )


def _format_window_prefix(dates: np.ndarray, tz: str, *, html: bool = False) -> str:
    """统一格式化报告头部日期区间前缀（MD 与 HTML 共享 SSOT）"""
    start_d, end_d = _date_bounds(dates, tz)
    if not (start_d and end_d):
        return ""
    if html:
        return f"{escape(start_d)} ~ {escape(end_d)} | "
    return f"**Window**: `{start_d}` ~ `{end_d}` | "


def _to_int_or_none(val: Any) -> Optional[int]:
    """将计数值归一化为严格 int（NaN/inf/None -> None），杜绝 1200.0 类浮点计数噪音"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    f = float(val)
    if not np.isfinite(f):
        return None
    return int(round(f))


def _monthly_matrix(
    monthly_returns: Sequence[Dict[str, Any]],
) -> Dict[str, List[Optional[float]]]:
    """将 [{year, month, return}, ...] 转为按年索引的 12 月二维矩阵（缺月填 None）"""
    if not monthly_returns:
        return {}
    matrix: Dict[int, List[Optional[float]]] = {}
    for item in monthly_returns:
        year = int(item["year"])
        month = int(item["month"])
        if 1 <= month <= 12:
            row = matrix.setdefault(year, [None] * 12)
            row[month - 1] = sanitize_json_value(item.get("return"))
    return {str(y): matrix[y] for y in sorted(matrix.keys())}


def _split_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> Dict[str, Any]:
    """将有序二维表编码为紧凑 {columns, rows} 结构"""
    return {"columns": list(columns), "rows": [sanitize_json_value(r) for r in rows]}


def _is_primitive_list(obj: Any) -> bool:
    return isinstance(obj, list) and all(
        x is None or isinstance(x, (bool, int, float, str)) for x in obj
    )


def _format_json_compact(obj: Any, *, indent: int, level: int = 0) -> str:
    """递归格式化严格 JSON：纯基础类型 1D 数组单行内联，兼顾可读性与全精度无损"""
    if indent <= 0:
        return json.dumps(obj, ensure_ascii=False, allow_nan=False)
    pad = " " * (indent * level)
    child_pad = " " * (indent * (level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [
            f"{child_pad}{json.dumps(k, ensure_ascii=False)}: "
            f"{_format_json_compact(v, indent=indent, level=level + 1)}"
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(obj, list):
        if not obj or _is_primitive_list(obj):
            return json.dumps(obj, ensure_ascii=False, allow_nan=False)
        items = [
            f"{child_pad}{_format_json_compact(v, indent=indent, level=level + 1)}"
            for v in obj
        ]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _dump_json(
    report_type: Literal["backtest", "factor", "trigger"],
    *,
    name: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    n_steps: int,
    n_symbols: int,
    tz: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    tables: Dict[str, Any],
    warnings: Sequence[str] = (),
    path: Optional[Union[str, Path]] = None,
    indent: int = 2,
) -> str:
    """封装统一 4 段顶层信封 (metadata / metrics / tables / warnings) 并严格以 allow_nan=False 序列化"""
    payload = sanitize_json_value(
        {
            "metadata": {
                "version": {
                    "schema": REPORT_SCHEMA_VERSION,
                    "engine": ENGINE_VERSION,
                },
                "type": report_type,
                "name": name,
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "start": start,
                "end": end,
                "n_steps": int(n_steps),
                "n_symbols": int(n_symbols),
                "tz": tz,
                "config": config,
            },
            "metrics": metrics,
            "tables": tables,
            "warnings": list(warnings),
        }
    )
    text = _format_json_compact(payload, indent=indent)
    return _write_text(text, path)


def _build_x_ticks(dates: np.ndarray, tz: str) -> List[Tuple[int, str]]:
    """构造首/中/尾三个 X 轴日期刻度（O(1) 格式化开销）"""
    n = int(dates.size)
    if n == 0:
        return []
    return [
        (0, ts_to_iso_str(int(dates[0]), "%Y-%m-%d", tz=tz)),
        (n // 2, ts_to_iso_str(int(dates[n // 2]), "%Y-%m-%d", tz=tz)),
        (n - 1, ts_to_iso_str(int(dates[-1]), "%Y-%m-%d", tz=tz)),
    ]


def _build_x_labels(dates: np.ndarray, n_steps: int, tz: str) -> List[str]:
    """构建完整日期标签列表（供交互式 Tooltip 显示精确日期）"""
    if n_steps <= 0:
        return []
    if dates.size >= n_steps:
        iso_s = ts_array_to_iso_series(dates[:n_steps], tz=tz)
        return [s[:10] for s in iso_s.to_list()]
    return [str(i) for i in range(n_steps)]


def _resolve_x_ticks(dates: np.ndarray, n_steps: int, tz: str) -> List[Tuple[int, str]]:
    """优先按 dates 构造日期刻度，dates 缺失时退化为步数索引刻度"""
    if n_steps <= 0:
        return []
    if dates.size == n_steps:
        return _build_x_ticks(dates, tz)
    return [(0, "0"), (n_steps // 2, str(n_steps // 2)), (n_steps - 1, str(n_steps - 1))]


def _render_warnings_html(warnings: Sequence[str]) -> str:
    """统一渲染诊断告警 HTML 卡片"""
    if not warnings:
        return ""
    items = "".join(f"<li>{escape(w)}</li>" for w in warnings)
    return f'<div class="card warn-box"><strong>诊断告警 ({len(warnings)})</strong><ul>{items}</ul></div>'


def _render_kpi_cards(items: Sequence[Tuple[str, str, str]]) -> str:
    """渲染顶部 Hero KPI 卡片，支持状态语义类：'' | 'good' | 'warn' | 'danger'"""
    parts: List[str] = []
    for label, val, tone in items:
        cls = f"kpi {tone}".strip()
        parts.append(
            f'<div class="{cls}"><div class="label">{escape(label)}</div>'
            f'<div class="val">{escape(val)}</div></div>'
        )
    return f'<div class="kpi-grid">{"".join(parts)}</div>'


def _card(title: str, body: str, *, badge_html: str = "") -> str:
    """统一封装卡片容器 `<div class="card"><h2>...</h2>...</div>`"""
    return f'<div class="card"><h2>{escape(title)}{badge_html}</h2>{body}</div>'


def _html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    sortable: bool = False,
) -> str:
    """统一渲染横向数据表（单元格文本自动 HTML 转义）"""
    cls = "data-table sortable" if sortable else "data-table"
    th = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        f"<tr>{''.join(f'<td>{escape(str(c))}</td>' for c in row)}</tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _kv_table(rows: Sequence[Sequence[str]]) -> str:
    """统一渲染键值对摘要表（2 列或 4 列，单元格文本自动 HTML 转义）"""
    body = "".join(
        f"<tr>{''.join(f'<td>{escape(str(c))}</td>' for c in row)}</tr>"
        for row in rows
    )
    return f'<table class="data-table kv-table"><tbody>{body}</tbody></table>'


def _md_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    aligns: Optional[Sequence[str]] = None,
) -> List[str]:
    """统一渲染 Markdown 表格行列表"""
    sep = aligns if aligns is not None else ["---:"] * len(headers)
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return out


_BASE_CSS = """
:root {
  --bg: #f8fafc; --card-bg: #ffffff; --border: #e5e7eb; --text: #111827;
  --heading: #0f172a; --muted: #64748b; --kpi-bg: #f8fafc; --kpi-border: #e2e8f0;
  --thead-bg: #f1f5f9; --thead-text: #334155; --grid: #e5e7eb; --hm-empty: #cbd5e1;
  --warn-bg: #fffbeb; --warn-border: #fcd34d; --warn-text: #92400e;
  --danger-bg: #fef2f2; --danger-border: #fca5a5; --danger-text: #991b1b;
  --good-bg: #f0fdf4; --good-border: #86efac; --good-text: #166534;
  --badge-bg: #eff6ff; --badge-text: #1d4ed8; --accent: #2563eb;
  --tooltip-bg: rgba(15,23,42,0.92); --tooltip-text: #f8fafc;
}
body.theme-dark {
  --bg: #0b1120; --card-bg: #111827; --border: #1f2937; --text: #f1f5f9;
  --heading: #f8fafc; --muted: #94a3b8; --kpi-bg: #0f172a; --kpi-border: #1e293b;
  --thead-bg: #1e293b; --thead-text: #cbd5e1; --grid: #1f2937; --hm-empty: #475569;
  --warn-bg: #451a03; --warn-border: #b45309; --warn-text: #fde68a;
  --danger-bg: #450a0a; --danger-border: #b91c1c; --danger-text: #fecaca;
  --good-bg: #052e16; --good-border: #15803d; --good-text: #bbf7d0;
  --badge-bg: #1e3a8a; --badge-text: #bfdbfe; --accent: #3b82f6;
  --tooltip-bg: rgba(30,41,59,0.96); --tooltip-text: #f8fafc;
}
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif;
       margin: 0; padding: 20px 24px 40px; background: var(--bg); color: var(--text); line-height: 1.5; }
.container { max-width: 1180px; margin: 0 auto; }
.report-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
                 flex-wrap: wrap; margin-bottom: 14px; }
.report-header h1 { margin: 0 0 6px; font-size: 22px; color: var(--heading); }
.subtitle { color: var(--muted); font-size: 12.5px; }
.header-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.btn { background: var(--card-bg); color: var(--text); border: 1px solid var(--border);
       border-radius: 7px; padding: 6px 11px; font-size: 12px; cursor: pointer; font-weight: 500; }
.btn:hover { border-color: var(--accent); color: var(--accent); }
.tab-bar { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 16px;
           overflow-x: auto; padding-bottom: 0; }
.tab-btn { background: transparent; border: none; border-bottom: 2px solid transparent;
           color: var(--muted); padding: 9px 14px; font-size: 13.5px; font-weight: 600;
           cursor: pointer; white-space: nowrap; transition: color .15s, border-color .15s; }
.tab-btn:hover { color: var(--text); }
.tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 10px;
        padding: 16px 20px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
.card h2 { margin: 0 0 12px; font-size: 15px; color: var(--heading); display: flex;
           align-items: center; justify-content: space-between; gap: 8px; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; }
.kpi { background: var(--kpi-bg); border: 1px solid var(--kpi-border); border-radius: 8px; padding: 10px 12px; }
.kpi.warn { background: var(--warn-bg); border-color: var(--warn-border); }
.kpi.danger { background: var(--danger-bg); border-color: var(--danger-border); }
.kpi.good { background: var(--good-bg); border-color: var(--good-border); }
.kpi .label { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
.kpi.warn .val { color: var(--warn-text); }
.kpi.danger .val { color: var(--danger-text); }
.kpi.good .val { color: var(--good-text); }
.kpi .val { font-size: 17px; font-weight: 700; font-variant-numeric: tabular-nums; }
.chart-wrap { position: relative; }
.chart-toolbar { display: flex; justify-content: flex-end; gap: 4px; margin-bottom: 4px; }
.scale-btn { background: var(--kpi-bg); color: var(--muted); border: 1px solid var(--border);
             border-radius: 5px; padding: 2px 8px; font-size: 11px; cursor: pointer; }
.scale-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.chart-svg { width: 100%; height: auto; display: block; }
.chart-tooltip { position: absolute; pointer-events: none; z-index: 20; background: var(--tooltip-bg);
                 color: var(--tooltip-text); padding: 7px 10px; border-radius: 6px; font-size: 11.5px;
                 box-shadow: 0 4px 12px rgba(0,0,0,0.22); white-space: nowrap; font-variant-numeric: tabular-nums; }
.empty-chart { color: var(--muted); font-size: 13px; padding: 16px 0; text-align: center; }
.table-wrap { overflow-x: auto; }
.data-table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.data-table th, .data-table td { border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: right; }
.data-table th:first-child, .data-table td:first-child { text-align: left; }
.data-table thead th { background: var(--thead-bg); color: var(--thead-text); font-weight: 600; }
.data-table.sortable thead th { cursor: pointer; user-select: none; }
.data-table.sortable thead th:hover { color: var(--accent); }
.kv-table td:nth-child(odd) { text-align: left; color: var(--muted); font-weight: 500; }
.kv-table td:nth-child(even) { text-align: right; font-weight: 600; }
.heatmap td, .heatmap th { text-align: center; }
.hm-empty { color: var(--hm-empty); }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px;
         background: var(--badge-bg); color: var(--badge-text); font-weight: 600; }
.badge-warn { background: var(--warn-bg); color: var(--warn-text); border: 1px solid var(--warn-border); }
.warn-box { background: var(--warn-bg); border: 1px solid var(--warn-border); color: var(--warn-text);
            border-radius: 8px; padding: 12px 16px; font-size: 13px; }
.warn-box ul { margin: 6px 0 0 18px; padding: 0; }
@media print {
  .tab-bar, .header-actions, .chart-toolbar { display: none !important; }
  .tab-panel { display: block !important; page-break-after: auto; }
}
"""


_INLINE_JS = r"""
(function(){
  // 1. Tab 切换 + 快捷键 (1-9) + URL Hash
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tab-btn'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('.tab-panel'));
  function activateTab(id){
    tabs.forEach(function(b){ b.classList.toggle('active', b.getAttribute('data-tab') === id); });
    panels.forEach(function(p){ p.classList.toggle('active', p.id === 'panel-' + id); });
    try { history.replaceState(null, '', '#tab-' + id); } catch(e){}
  }
  tabs.forEach(function(btn){
    btn.addEventListener('click', function(){ activateTab(btn.getAttribute('data-tab')); });
  });
  var h = (location.hash || '').replace(/^#tab-/, '');
  if (h && document.getElementById('panel-' + h)) activateTab(h);
  document.addEventListener('keydown', function(e){
    if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    var n = parseInt(e.key, 10);
    if (n >= 1 && n <= tabs.length) activateTab(tabs[n - 1].getAttribute('data-tab'));
  });

  // 2. Light / Dark 主题一键切换
  var themeBtn = document.getElementById('cq-theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function(){
      document.body.classList.toggle('theme-dark');
      themeBtn.textContent = document.body.classList.contains('theme-dark') ? '亮色主题' : '暗色主题';
    });
  }

  // 3. 一键复制 Markdown 摘要（从 hidden textarea 读取，浏览器原生解码实体且防闭合）
    var copyBtn = document.getElementById('cq-copy-md');
    var mdEl = document.getElementById('cq-md-summary');
    if (copyBtn && mdEl) {
      copyBtn.addEventListener('click', function(){
        var txt = mdEl.value || '';
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(txt).then(function(){
            copyBtn.textContent = '已复制 MD';
            setTimeout(function(){ copyBtn.textContent = '复制 MD 摘要'; }, 1500);
          });
        }
      });
    }

    // 4. 表格点击表头排序（严格区分纯数值列与日期/文本列）
    var numRe = /^[-+]?[\d,]+(\.\d+)?%?$/;
    document.querySelectorAll('table.sortable').forEach(function(tbl){
      var ths = tbl.querySelectorAll('thead th');
      ths.forEach(function(th, colIdx){
        var asc = true;
        th.addEventListener('click', function(){
          var tbody = tbl.querySelector('tbody');
          if (!tbody) return;
          var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));
          rows.sort(function(a, b){
            var ta = (a.children[colIdx] && a.children[colIdx].textContent || '').trim();
            var tb = (b.children[colIdx] && b.children[colIdx].textContent || '').trim();
            if (numRe.test(ta) && numRe.test(tb)) {
              var na = parseFloat(ta.replace(/[,%]/g, ''));
              var nb = parseFloat(tb.replace(/[,%]/g, ''));
              return asc ? (na - nb) : (nb - na);
            }
            return asc ? ta.localeCompare(tb) : tb.localeCompare(ta);
          });
          asc = !asc;
          rows.forEach(function(r){ tbody.appendChild(r); });
        });
      });
    });

    // 5. 交互式折线图：按归一化横坐标联动十字准星 + 安全转义 Tooltip + 线性/对数切换
    function escHtml(s){
      return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }
    function fmtVal(v, isPct){
      if (v === null || v === undefined || isNaN(v)) return 'N/A';
      return isPct ? (v * 100).toFixed(2) + '%' : v.toFixed(4);
    }
    var chartList = [];
    document.querySelectorAll('svg.interactive-line').forEach(function(svg){
      var raw = svg.getAttribute('data-chart');
      if (!raw) return;
      var meta = JSON.parse(raw);
      var wrap = svg.parentElement;
      var tip = wrap.querySelector('.chart-tooltip');
      var line = svg.querySelector('.crosshair-x');
      var sync = svg.getAttribute('data-sync') || '';
      var pw = Math.max(meta.w - meta.ml - meta.mr, 1);
      var entry = { svg: svg, meta: meta, wrap: wrap, tip: tip, line: line, sync: sync, pw: pw };
      chartList.push(entry);

      function showAtRatio(ratio){
        if (!meta.xs.length) return;
        var targetX = meta.ml + Math.min(Math.max(ratio, 0), 1) * pw;
        var best = 0, bestD = 1e9;
        for (var i = 0; i < meta.xs.length; i++){
          var d = Math.abs(meta.xs[i] - targetX);
          if (d < bestD){ bestD = d; best = i; }
        }
        var x = meta.xs[best];
        if (line) { line.setAttribute('x1', x); line.setAttribute('x2', x); line.style.display = ''; }
        if (tip) {
          var html = '<div style="font-weight:600;margin-bottom:3px">' + escHtml(meta.labels[best]) + '</div>';
          meta.series.forEach(function(s){
            var v = s.vals[best];
            html += '<div><span style="display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px;background:' +
                    escHtml(s.color) + '"></span>' + escHtml(s.name) + ': <b>' + escHtml(fmtVal(v, meta.yPct)) + '</b></div>';
          });
          tip.innerHTML = html;
          tip.style.display = '';
          var rect = svg.getBoundingClientRect();
          var px = (x / meta.w) * rect.width;
          var left = (px > rect.width * 0.65) ? Math.max(8, px - tip.offsetWidth - 14) : (px + 14);
          tip.style.left = left + 'px';
          tip.style.top = '12px';
        }
      }
      function hide(){
        if (line) line.style.display = 'none';
        if (tip) tip.style.display = 'none';
      }
      entry.showAtRatio = showAtRatio;
      entry.hide = hide;

      svg.addEventListener('mousemove', function(e){
        var rect = svg.getBoundingClientRect();
        if (!rect.width) return;
        var sx = ((e.clientX - rect.left) / rect.width) * meta.w;
        var ratio = (sx - meta.ml) / pw;
        if (sync) {
          chartList.forEach(function(c){ if (c.sync === sync) c.showAtRatio(ratio); });
        } else {
          showAtRatio(ratio);
        }
      });
      svg.addEventListener('mouseleave', function(){
        if (sync) {
          chartList.forEach(function(c){ if (c.sync === sync) c.hide(); });
        } else {
          hide();
        }
      });

      // 线性 / 对数坐标切换（单趟循环求极值，避免大数组栈溢出）
      var btns = wrap.querySelectorAll('.scale-btn');
      if (btns.length && meta.canLog) {
        btns.forEach(function(b){
          b.addEventListener('click', function(){
            var isLog = b.getAttribute('data-scale') === 'log';
            btns.forEach(function(x){ x.classList.toggle('active', x === b); });
            var ph = meta.h - meta.mt - meta.mb;
            var ymin = Infinity, ymax = -Infinity;
            meta.series.forEach(function(s){
              for (var i = 0; i < s.vals.length; i++){
                var v = s.vals[i];
                if (v !== null && v > 0) {
                  var tv = isLog ? Math.log(v) : v;
                  if (tv < ymin) ymin = tv;
                  if (tv > ymax) ymax = tv;
                }
              }
            });
            if (!isFinite(ymin) || !isFinite(ymax)) return;
            var pad = (ymax - ymin) * 0.08 || 0.01;
            ymin -= pad; ymax += pad;
            var ticks = svg.querySelectorAll('.y-tick');
            ticks.forEach(function(t, g){
              var v = ymax - (g / 4) * (ymax - ymin);
              var disp = isLog ? Math.exp(v) : v;
              t.textContent = meta.yPct ? (disp * 100).toFixed(1) + '%' : disp.toFixed(2);
            });
            meta.series.forEach(function(s, si){
              var pl = svg.querySelector('.series-line[data-series="' + si + '"]');
              if (!pl) return;
              var pts = [];
              for (var i = 0; i < s.vals.length; i++){
                var v = s.vals[i];
                if (v === null || (isLog && v <= 0)) continue;
                var tv = isLog ? Math.log(v) : v;
                var y = meta.mt + (1 - (tv - ymin) / (ymax - ymin)) * ph;
                pts.push(meta.xs[i].toFixed(1) + ',' + y.toFixed(1));
              }
              pl.setAttribute('points', pts.join(' '));
            });
          });
        });
      }
    });
})();
"""


def _render_tabbed_html_document(
    title: str,
    subtitle_html: str,
    tabs: Sequence[Tuple[str, str, str]],
    path: Optional[Union[str, Path]],
    *,
    theme: Literal["light", "dark"] = "light",
    warnings_count: int = 0,
    markdown_summary: str = "",
) -> str:
    """
    统一渲染离线自包含多 Tab 交互式 HTML 文档并按需写入磁盘。

    Args:
        tabs: `[(tab_id, tab_label, panel_html), ...]`，自动过滤空内容 Tab。
    """
    active_tabs = [(tid, lbl, html_c) for tid, lbl, html_c in tabs if html_c.strip()]
    body_cls = ' class="theme-dark"' if theme == "dark" else ""
    theme_btn_lbl = "亮色主题" if theme == "dark" else "暗色主题"
    warn_badge = (
        f'<span class="badge badge-warn">告警 {warnings_count}</span>'
        if warnings_count > 0
        else ""
    )
    copy_btn = (
        '<button type="button" id="cq-copy-md" class="btn">复制 MD 摘要</button>'
        if markdown_summary
        else ""
    )
    md_script = (
        f'<textarea id="cq-md-summary" hidden>{escape(markdown_summary)}</textarea>'
        if markdown_summary
        else ""
    )

    tab_btns = "".join(
        f'<button type="button" class="tab-btn{" active" if i == 0 else ""}" '
        f'data-tab="{escape(tid)}">{escape(lbl)}</button>'
        for i, (tid, lbl, _) in enumerate(active_tabs)
    )
    tab_panels = "".join(
        f'<section id="panel-{escape(tid)}" class="tab-panel{" active" if i == 0 else ""}">'
        f"{html_c}</section>"
        for i, (tid, _, html_c) in enumerate(active_tabs)
    )

    html_doc = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_BASE_CSS}</style></head><body{body_cls}>"
        '<div class="container">'
        '<header class="report-header">'
        f'<div><h1>{escape(title)}</h1><div class="subtitle">{subtitle_html}</div></div>'
        f'<div class="header-actions">{warn_badge}{copy_btn}'
        f'<button type="button" id="cq-theme-toggle" class="btn">{theme_btn_lbl}</button></div>'
        "</header>"
        f'<nav class="tab-bar" role="tablist">{tab_btns}</nav>'
        f"<main>{tab_panels}</main>"
        f"{md_script}"
        f"<script>{_INLINE_JS}</script>"
        "</div></body></html>"
    )
    return _write_text(html_doc, path)


def _export_report_bundle(
    directory: Union[str, Path],
    data_format: DataFormat,
    *,
    write_md: Callable[[Path], Any],
    write_json: Callable[[Path], Any],
    write_html: Callable[[Path], Any],
    tables: Sequence[Tuple[str, pl.DataFrame]],
) -> Dict[str, Path]:
    """统一归档完整摘要文件 (report.md/json/html) 与全部明细表（DRY SSOT）"""
    if data_format not in ("csv", "json", "parquet"):
        raise ValueError(
            f"data_format 必须为 'csv'、'json' 或 'parquet'，实际为 {data_format!r}。"
        )

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    files: Dict[str, Path] = {}
    writers: Dict[str, Tuple[str, Callable[[Path], Any]]] = {
        "markdown": ("report.md", write_md),
        "json": ("report.json", write_json),
        "html": ("report.html", write_html),
    }
    for fmt_name in EXPORT_SUMMARY_FORMATS:
        fname, writer = writers[fmt_name]
        out_path = out_dir / fname
        writer(out_path)
        files[fmt_name] = out_path

    for name, df in tables:
        t_path = out_dir / f"{name}.{data_format}"
        _write_dataframe(df, t_path, data_format)
        files[name] = t_path
    return files
