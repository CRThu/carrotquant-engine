"""
零业务耦合纯函数内联 SVG 与热力表图元库 (cq.engine.report.svg)

提供：
- `downsample_indices`: 保首尾与全局极值的均匀降采样
- `svg_line_chart`: 多序列内联 SVG 折线图（可选填充区域、零轴参考线、置信阴影带、垂直分割线、
  时间轴联动十字准星与线性/对数坐标切换数据载体）
- `svg_bar_chart`: 垂直柱状图与正负双向水平条形图
- `svg_histogram`: 零轴双色分布直方图（含均值/中位数参考竖线）
- `svg_scatter`: 二维盈亏散点图（用于 MAE vs MFE 分析）
- `html_monthly_heatmap`: 分年 × 12 月收益色块热力表
"""

from html import escape
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from cq.engine.report.common import _fmt


def downsample_indices(arr: np.ndarray, max_points: int = 500) -> np.ndarray:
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


def _safe_num_list(arr: np.ndarray) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for v in arr:
        fv = float(v)
        out.append(round(fv, 6) if np.isfinite(fv) else None)
    return out


def _pad_bounds(
    v_min: float,
    v_max: float,
    *,
    pad_ratio: float = 0.08,
    min_pad: float = 0.01,
    anchor_zero: bool = False,
) -> Tuple[float, float]:
    """为坐标轴数值区间增加上下留白，避免平线或贴边"""
    if np.isclose(v_min, v_max):
        pad = max(abs(v_min) * 0.05, min_pad)
        return v_min - pad, v_max + pad
    pad = (v_max - v_min) * pad_ratio
    if anchor_zero:
        lo = min(v_min - pad, 0.0) if v_min < 0.0 else 0.0
        hi = max(v_max + pad, 0.0) if v_max > 0.0 else 0.0
        return lo, hi
    return v_min - pad, v_max + pad


def _render_y_grid(
    n_ticks: int,
    y_min: float,
    y_max: float,
    ml: int,
    mr: int,
    mt: int,
    width: int,
    ph: int,
    *,
    label_fn: Any,
    text_offset: int = 8,
    font_size: str = "11",
    tick_cls: str = "",
) -> List[str]:
    """统一绘制水平网格线与 Y 轴刻度文字（供折线/柱状/直方/散点图共享）"""
    cls_attr = f' class="{tick_cls}"' if tick_cls else ""
    parts: List[str] = []
    denom = max(n_ticks - 1, 1)
    span = y_max - y_min
    for g in range(n_ticks):
        frac = g / float(denom)
        yv = y_max - frac * span
        yp = mt + frac * ph
        parts.append(
            f'<line x1="{ml}" y1="{yp:.1f}" x2="{width - mr}" y2="{yp:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
        )
        parts.append(
            f'<text{cls_attr} x="{ml - text_offset}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="{font_size}" fill="var(--muted)">{escape(str(label_fn(yv)))}</text>'
        )
    return parts


def svg_line_chart(
    series_list: Sequence[Tuple[str, np.ndarray, str]],
    x_ticks: Sequence[Tuple[int, str]],
    total_x: int,
    *,
    width: int = 860,
    height: int = 260,
    y_pct: bool = False,
    fill_area: bool = False,
    max_points: int = 500,
    zero_line: bool = False,
    band: Optional[Tuple[np.ndarray, np.ndarray, str]] = None,
    vlines: Optional[Sequence[Tuple[int, str]]] = None,
    x_labels: Optional[Sequence[str]] = None,
    sync_group: Optional[str] = None,
    allow_log: bool = False,
) -> str:
    """渲染纯内联 SVG 多序列折线图（支持置信带、垂直分割线、联动十字准星与对数切换）"""
    valid_vals: List[np.ndarray] = []
    max_len = 0
    for _, arr, _ in series_list:
        a = np.asarray(arr, dtype=np.float64)
        max_len = max(max_len, a.size)
        fin = a[np.isfinite(a)]
        if fin.size > 0:
            valid_vals.append(fin)
    if band is not None:
        lo_a = np.asarray(band[0], dtype=np.float64)
        hi_a = np.asarray(band[1], dtype=np.float64)
        for b_arr in (lo_a, hi_a):
            fin_b = b_arr[np.isfinite(b_arr)]
            if fin_b.size > 0:
                valid_vals.append(fin_b)

    if max_len == 0 or not valid_vals:
        return '<div class="empty-chart">暂无足够数据绘制曲线</div>'

    all_v = np.concatenate(valid_vals)
    y_min = float(np.min(all_v))
    y_max = float(np.max(all_v))
    if zero_line:
        y_min = min(y_min, 0.0)
        y_max = max(y_max, 0.0)
    y_min, y_max = _pad_bounds(y_min, y_max, pad_ratio=0.08, min_pad=0.01)

    ml, mr, mt, mb = 64, 20, 26, 32
    pw = width - ml - mr
    ph = height - mt - mb

    # 构造共享降采样索引（保证同一图中多曲线与交互 Tooltip 严格同 x 索引对齐）
    ref_arr = np.asarray(series_list[0][1], dtype=np.float64)
    sample_idx = downsample_indices(ref_arr, max_points=max_points)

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

    # 仅在所有有效值均 > 0 时启用对数切换
    can_log = bool(allow_log and np.all(all_v > 0.0))

    # 紧凑交互元数据（供原生 JS 渲染十字准星、Tooltip 与对数坐标）
    denom_x_all = max(total_x - 1, 1)
    xs_meta = [round(ml + (float(ix) / denom_x_all) * pw, 2) for ix in sample_idx]
    lbl_meta = [
        str(x_labels[int(ix)]) if (x_labels is not None and int(ix) < len(x_labels)) else str(int(ix))
        for ix in sample_idx
    ]
    series_meta: List[Dict[str, Any]] = []
    for label, arr, color in series_list:
        a = np.asarray(arr, dtype=np.float64)
        idx_use = sample_idx[sample_idx < a.size]
        vals_use = a[idx_use]
        series_meta.append(
            {
                "name": label,
                "color": color,
                "vals": _safe_num_list(vals_use),
            }
        )
    chart_meta = {
        "w": width,
        "h": height,
        "ml": ml,
        "mr": mr,
        "mt": mt,
        "mb": mb,
        "yPct": y_pct,
        "zeroLine": zero_line,
        "canLog": can_log,
        "xs": xs_meta,
        "labels": lbl_meta,
        "series": series_meta,
    }
    meta_attr = escape(json.dumps(chart_meta, ensure_ascii=False, separators=(",", ":")))
    sync_attr = f' data-sync="{escape(sync_group)}"' if sync_group else ""

    wrapper_parts: List[str] = ['<div class="chart-wrap">']
    if can_log:
        wrapper_parts.append(
            '<div class="chart-toolbar">'
            '<button type="button" class="scale-btn active" data-scale="linear">线性</button>'
            '<button type="button" class="scale-btn" data-scale="log">对数</button>'
            "</div>"
        )

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg interactive-line" '
        f'role="img"{sync_attr} data-chart="{meta_attr}">'
    ]

    # 水平网格线与 Y 轴刻度（打上 class 以便对数切换时动态刷新刻度文字）
    parts.append('<g class="y-grid">')
    parts.extend(
        _render_y_grid(
            5,
            y_min,
            y_max,
            ml,
            mr,
            mt,
            width,
            ph,
            label_fn=lambda yv: _fmt(yv, pct=y_pct, digits=1 if y_pct else 2),
            tick_cls="y-tick",
        )
    )
    parts.append("</g>")

    if zero_line and y_min <= 0.0 <= y_max:
        zy = mt + (1.0 - (0.0 - y_min) / (y_max - y_min)) * ph
        parts.append(
            f'<line class="zero-line" x1="{ml}" y1="{zy:.1f}" x2="{width - mr}" y2="{zy:.1f}" '
            f'stroke="var(--muted)" stroke-width="1" stroke-dasharray="4 3"/>'
        )

    # 垂直参考分割线（如 T=0 事件日 / IS-OOS 切分日）
    if vlines:
        for v_idx, v_lbl in vlines:
            if 0 <= v_idx < total_x:
                vx = ml + (float(v_idx) / denom_x_all) * pw
                parts.append(
                    f'<line x1="{vx:.1f}" y1="{mt}" x2="{vx:.1f}" y2="{mt + ph}" '
                    f'stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5 3"/>'
                )
                if v_lbl:
                    parts.append(
                        f'<text x="{vx + 4:.1f}" y="{mt + 12}" font-size="10.5" '
                        f'fill="#d97706" font-weight="600">{escape(v_lbl)}</text>'
                    )

    # X 轴刻度
    if x_ticks:
        seen_pos = set()
        for ix, txt in x_ticks:
            if ix in seen_pos:
                continue
            seen_pos.add(ix)
            xp = ml + (ix / denom_x_all) * pw
            anchor = "start" if ix == 0 else ("end" if ix == total_x - 1 else "middle")
            parts.append(
                f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="{anchor}" '
                f'font-size="11" fill="var(--muted)">{escape(txt)}</text>'
            )

    # 可选置信阴影带（Event Study mean ± SE）
    if band is not None:
        lo_a = np.asarray(band[0], dtype=np.float64)
        hi_a = np.asarray(band[1], dtype=np.float64)
        b_color = band[2]
        n_b = min(lo_a.size, hi_a.size)
        b_idx = sample_idx[sample_idx < n_b]
        upper_pts: List[str] = []
        lower_pts: List[str] = []
        denom_y = y_max - y_min
        for ix in b_idx:
            lv, hv = float(lo_a[ix]), float(hi_a[ix])
            if np.isfinite(lv) and np.isfinite(hv):
                x = ml + (float(ix) / max(n_b - 1, 1)) * pw
                yu = mt + (1.0 - (hv - y_min) / denom_y) * ph
                yl = mt + (1.0 - (lv - y_min) / denom_y) * ph
                upper_pts.append(f"{x:.1f},{yu:.1f}")
                lower_pts.append(f"{x:.1f},{yl:.1f}")
        if len(upper_pts) >= 2:
            poly_band = " ".join([*upper_pts, *reversed(lower_pts)])
            parts.append(
                f'<polygon points="{poly_band}" fill="{b_color}" fill-opacity="0.16"/>'
            )

    # 曲线与可选填充区域
    for idx_s, (label, arr, color) in enumerate(series_list):
        a = np.asarray(arr, dtype=np.float64)
        idx_use = sample_idx[sample_idx < a.size]
        pts = _to_xy(idx_use, a[idx_use], a.size)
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
                parts.append(
                    f'<polygon class="series-area" data-series="{idx_s}" points="{poly}" '
                    f'fill="{color}" fill-opacity="0.16"/>'
                )
            parts.append(
                f'<polyline class="series-line" data-series="{idx_s}" fill="none" '
                f'stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>'
            )
        lx = ml + idx_s * 165
        if lx < width - 80:
            parts.append(
                f'<rect x="{lx}" y="6" width="12" height="4" rx="2" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{lx + 18}" y="12" font-size="11" fill="var(--text)">{escape(label)}</text>'
            )

    # 交互十字准星占位（由原生 JS 控制显示与移动）
    parts.append(
        f'<line class="crosshair-x" x1="0" y1="{mt}" x2="0" y2="{mt + ph}" '
        f'stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 2" style="display:none"/>'
    )
    parts.append("</svg>")
    wrapper_parts.append("\n".join(parts))
    wrapper_parts.append('<div class="chart-tooltip" style="display:none"></div></div>')
    return "\n".join(wrapper_parts)


def svg_bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    width: int = 860,
    height: int = 220,
    y_pct: bool = False,
    digits: int = 2,
    comma: bool = False,
    horizontal: bool = False,
    pos_color: str = "#dc2626",
    neg_color: str = "#16a34a",
) -> str:
    """渲染内联 SVG 柱状图（支持垂直正负柱状图与正负双向水平条形图）"""
    n = len(labels)
    if n == 0 or len(values) != n:
        return '<div class="empty-chart">暂无足够数据绘制柱状图</div>'

    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return '<div class="empty-chart">暂无足够数据绘制柱状图</div>'

    if horizontal:
        row_h = 26
        mt, mb = 14, 18
        ml, mr = 100, 96
        calc_h = max(height, mt + mb + n * row_h)
        pw = width - ml - mr
        v_min = min(float(np.min(fin)), 0.0)
        v_max = max(float(np.max(fin)), 0.0)
        if np.isclose(v_min, v_max):
            v_min, v_max = -1.0, 1.0
        elif v_min < 0.0:
            v_min -= max(abs(v_min), v_max - v_min) * 0.25
        span = v_max - v_min
        zero_x = ml + ((0.0 - v_min) / span) * pw

        parts = [f'<svg viewBox="0 0 {width} {calc_h}" class="chart-svg" role="img">']
        parts.append(
            f'<line x1="{zero_x:.1f}" y1="{mt}" x2="{zero_x:.1f}" y2="{calc_h - mb}" '
            f'stroke="var(--muted)" stroke-width="1"/>'
        )
        for i, (lbl, val) in enumerate(zip(labels, arr)):
            yc = mt + i * row_h + row_h / 2.0
            parts.append(
                f'<text x="{ml - 8}" y="{yc + 4:.1f}" text-anchor="end" '
                f'font-size="11.5" fill="var(--text)">{escape(str(lbl))}</text>'
            )
            if not np.isfinite(val):
                continue
            vx = ml + ((float(val) - v_min) / span) * pw
            bx = min(zero_x, vx)
            bw = max(abs(vx - zero_x), 1.5)
            color = pos_color if val >= 0.0 else neg_color
            parts.append(
                f'<rect x="{bx:.1f}" y="{yc - 8:.1f}" width="{bw:.1f}" height="16" '
                f'rx="3" fill="{color}" fill-opacity="0.85"/>'
            )
            txt = _fmt(val, pct=y_pct, digits=digits, comma=comma)
            tx = (vx + 6) if val >= 0.0 else (vx - 6)
            anchor = "start" if val >= 0.0 else "end"
            parts.append(
                f'<text x="{tx:.1f}" y="{yc + 4:.1f}" text-anchor="{anchor}" '
                f'font-size="11" fill="var(--muted)">{escape(txt)}</text>'
            )
        parts.append("</svg>")
        return "\n".join(parts)

    # 垂直柱状图
    ml, mr, mt, mb = 64, 20, 22, 34
    pw = width - ml - mr
    ph = height - mt - mb
    v_min = min(float(np.min(fin)), 0.0)
    v_max = max(float(np.max(fin)), 0.0)
    v_min, v_max = _pad_bounds(v_min, v_max, pad_ratio=0.12, min_pad=0.01, anchor_zero=True)
    span = v_max - v_min
    zero_y = mt + (1.0 - (0.0 - v_min) / span) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">']
    parts.extend(
        _render_y_grid(
            5,
            v_min,
            v_max,
            ml,
            mr,
            mt,
            width,
            ph,
            label_fn=lambda yv: _fmt(yv, pct=y_pct, digits=1 if y_pct else digits, comma=comma),
        )
    )
    parts.append(
        f'<line x1="{ml}" y1="{zero_y:.1f}" x2="{width - mr}" y2="{zero_y:.1f}" '
        f'stroke="var(--muted)" stroke-width="1"/>'
    )

    slot_w = pw / float(n)
    bar_w = min(slot_w * 0.62, 56.0)
    for i, (lbl, val) in enumerate(zip(labels, arr)):
        xc = ml + (i + 0.5) * slot_w
        parts.append(
            f'<text x="{xc:.1f}" y="{height - 10}" text-anchor="middle" '
            f'font-size="11" fill="var(--muted)">{escape(str(lbl))}</text>'
        )
        if not np.isfinite(val):
            continue
        vy = mt + (1.0 - (float(val) - v_min) / span) * ph
        by = min(zero_y, vy)
        bh = max(abs(vy - zero_y), 1.5)
        color = pos_color if val >= 0.0 else neg_color
        parts.append(
            f'<rect x="{xc - bar_w / 2.0:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
            f'height="{bh:.1f}" rx="3" fill="{color}" fill-opacity="0.85"/>'
        )
        txt = _fmt(val, pct=y_pct, digits=digits, comma=comma)
        ty = (by - 4) if val >= 0.0 else (by + bh + 12)
        parts.append(
            f'<text x="{xc:.1f}" y="{ty:.1f}" text-anchor="middle" '
            f'font-size="10.5" fill="var(--text)">{escape(txt)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _auto_histogram_bins(fin: np.ndarray, vmin: float, vmax: float) -> int:
    """
    自适应计算直方图分桶数（兼顾偏态密度与可读性）：
    - 低基数离散整数序列直接按唯一值数量分桶，避免人为锯齿空洞；
    - 连续分布取 Freedman–Diaconis (FD) 与 2*sqrt(n) 较大值，并钳位至 [6, 48]。
    """
    n = fin.size
    if n < 2:
        return 6
    if np.all(np.isfinite(fin)) and np.allclose(fin, np.round(fin)):
        n_uniq = int(np.unique(fin).size)
        if n_uniq <= 24:
            return max(n_uniq, 4)
    sqrt_k = int(np.ceil(np.sqrt(float(n)) * 2.0))
    q25, q75 = np.percentile(fin, [25.0, 75.0])
    iqr = float(q75 - q25)
    fd_k = 0
    if iqr > 0.0:
        h = 2.0 * iqr / (float(n) ** (1.0 / 3.0))
        if h > 0.0:
            fd_k = int(np.ceil((vmax - vmin) / h))
    return min(max(max(fd_k, sqrt_k), 6), 48)


def svg_histogram(
    values: np.ndarray,
    *,
    bins: Optional[int] = None,
    width: int = 480,
    height: int = 220,
    x_pct: bool = True,
    digits: int = 1,
    zero_split_color: bool = True,
    show_sigma: bool = False,
    pos_color: str = "#dc2626",
    neg_color: str = "#16a34a",
    neutral_color: str = "#2563eb",
) -> str:
    """渲染内联 SVG 分布直方图（统一单行顶部图例、密集自适应分桶、可选 ±1σ 背景带与零轴参考线）"""
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return '<div class="empty-chart">暂无足够样本绘制分布直方图</div>'

    vmin = float(np.min(fin))
    vmax = float(np.max(fin))
    if np.isclose(vmin, vmax):
        vmin -= 0.01 if x_pct else 0.5
        vmax += 0.01 if x_pct else 0.5
    n_bins = (
        max(int(bins), 4)
        if bins is not None
        else _auto_histogram_bins(fin, vmin, vmax)
    )
    counts, edges = np.histogram(fin, bins=n_bins, range=(vmin, vmax))
    max_cnt = max(int(np.max(counts)), 1)

    ml, mr, mt, mb = 44, 16, 24, 34
    pw = width - ml - mr
    ph = height - mt - mb
    span_x = edges[-1] - edges[0]

    mean_v = float(np.mean(fin))
    med_v = float(np.median(fin))
    std_v = float(np.std(fin, ddof=1)) if fin.size >= 2 else 0.0
    use_sigma = bool(show_sigma and np.isfinite(std_v) and std_v > 0.0)

    parts: List[str] = [f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">']
    parts.extend(
        _render_y_grid(
            4,
            0.0,
            float(max_cnt),
            ml,
            mr,
            mt,
            width,
            ph,
            label_fn=lambda yv: str(int(round(yv))),
            text_offset=6,
            font_size="10.5",
        )
    )

    # 可选 ±1σ 波动背景带（仅在收益等连续有符号分布开启，置于柱体下方）
    if use_sigma:
        s_lo = max(mean_v - std_v, float(edges[0]))
        s_hi = min(mean_v + std_v, float(edges[-1]))
        if s_hi > s_lo:
            sx0 = ml + ((s_lo - float(edges[0])) / span_x) * pw
            sx1 = ml + ((s_hi - float(edges[0])) / span_x) * pw
            parts.append(
                f'<rect class="sigma-band" x="{sx0:.1f}" y="{mt}" '
                f'width="{sx1 - sx0:.1f}" height="{ph}" fill="#2563eb" fill-opacity="0.08"/>'
            )

    # 零轴垂直参考线（正负盈亏边界）
    if zero_split_color and float(edges[0]) < 0.0 < float(edges[-1]):
        zx = ml + ((0.0 - float(edges[0])) / span_x) * pw
        parts.append(
            f'<line class="hist-zero-line" x1="{zx:.1f}" y1="{mt}" x2="{zx:.1f}" y2="{mt + ph}" '
            f'stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 2"/>'
        )

    for i in range(counts.size):
        c = int(counts[i])
        if c <= 0:
            continue
        x0 = ml + ((float(edges[i]) - float(edges[0])) / span_x) * pw
        x1 = ml + ((float(edges[i + 1]) - float(edges[0])) / span_x) * pw
        bw = max(x1 - x0 - 1.0, 1.5)
        bh = (c / float(max_cnt)) * ph
        by = mt + ph - bh
        mid = 0.5 * (float(edges[i]) + float(edges[i + 1]))
        color = (pos_color if mid >= 0.0 else neg_color) if zero_split_color else neutral_color
        parts.append(
            f'<rect x="{x0 + 0.5:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="1.5" fill="{color}" fill-opacity="0.82"/>'
        )

    # 均值与中位数参考竖线 + 统一单行顶部图例（对齐 svg_line_chart 风格）
    for val_ref, r_color in ((mean_v, "#2563eb"), (med_v, "#f59e0b")):
        rx = min(max(ml + ((val_ref - float(edges[0])) / span_x) * pw, ml), width - mr)
        parts.append(
            f'<line x1="{rx:.1f}" y1="{mt}" x2="{rx:.1f}" y2="{mt + ph}" '
            f'stroke="{r_color}" stroke-width="1.5" stroke-dasharray="4 2"/>'
        )

    legend_items: List[Tuple[str, str, str]] = [
        ("dash", "#2563eb", f"均值 {_fmt(mean_v, pct=x_pct, digits=digits)}"),
        ("dash", "#f59e0b", f"中位 {_fmt(med_v, pct=x_pct, digits=digits)}"),
    ]
    if use_sigma:
        out_3s = int(np.sum((fin < mean_v - 3.0 * std_v) | (fin > mean_v + 3.0 * std_v)))
        legend_items.append(
            ("band", "#2563eb", f"±1σ ({_fmt(std_v, pct=x_pct, digits=digits)}, >3σ:{out_3s})")
        )
    lx_cursor = float(ml)
    for kind, l_color, l_txt in legend_items:
        if kind == "band":
            parts.append(
                f'<rect x="{lx_cursor:.1f}" y="5" width="12" height="9" rx="1.5" '
                f'fill="{l_color}" fill-opacity="0.18" stroke="{l_color}" stroke-opacity="0.4" stroke-width="0.8"/>'
            )
        else:
            parts.append(
                f'<line x1="{lx_cursor:.1f}" y1="9" x2="{lx_cursor + 12:.1f}" y2="9" '
                f'stroke="{l_color}" stroke-width="2" stroke-dasharray="4 2"/>'
            )
        parts.append(
            f'<text x="{lx_cursor + 16:.1f}" y="12" font-size="10.5" fill="var(--text)" '
            f'font-weight="500">{escape(l_txt)}</text>'
        )
        lx_cursor += 122.0

    # X 轴首/中/尾刻度
    for frac, val_x, anchor in (
        (0.0, float(edges[0]), "start"),
        (0.5, 0.5 * (float(edges[0]) + float(edges[-1])), "middle"),
        (1.0, float(edges[-1]), "end"),
    ):
        xp = ml + frac * pw
        parts.append(
            f'<text x="{xp:.1f}" y="{height - 10}" text-anchor="{anchor}" '
            f'font-size="10.5" fill="var(--muted)">{escape(_fmt(val_x, pct=x_pct, digits=digits))}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def svg_scatter(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    color_vals: np.ndarray,
    *,
    width: int = 480,
    height: int = 240,
    x_label: str = "MAE",
    y_label: str = "MFE",
    pct: bool = True,
    max_points: int = 800,
    pos_color: str = "#dc2626",
    neg_color: str = "#16a34a",
) -> str:
    """渲染内联 SVG 二维散点图（用于 MAE vs MFE，按最终盈亏着色）"""
    xa = np.asarray(x_vals, dtype=np.float64)
    ya = np.asarray(y_vals, dtype=np.float64)
    ca = np.asarray(color_vals, dtype=np.float64)
    ok = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(ca)
    if not np.any(ok):
        return '<div class="empty-chart">暂无足够样本绘制散点图</div>'
    xf, yf, cf = xa[ok], ya[ok], ca[ok]
    if xf.size > max_points:
        step = np.linspace(0, xf.size - 1, max_points, dtype=np.int64)
        xf, yf, cf = xf[step], yf[step], cf[step]

    x_min, x_max = _pad_bounds(
        min(float(np.min(xf)), 0.0), max(float(np.max(xf)), 0.0), pad_ratio=0.08, min_pad=0.01
    )
    y_min, y_max = _pad_bounds(
        min(float(np.min(yf)), 0.0), max(float(np.max(yf)), 0.0), pad_ratio=0.08, min_pad=0.01
    )

    ml, mr, mt, mb = 52, 16, 20, 34
    pw = width - ml - mr
    ph = height - mt - mb

    parts: List[str] = [f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">']
    parts.extend(
        _render_y_grid(
            5,
            y_min,
            y_max,
            ml,
            mr,
            mt,
            width,
            ph,
            label_fn=lambda yv: _fmt(yv, pct=pct, digits=1),
            text_offset=6,
            font_size="10.5",
        )
    )

    # 零轴参考线
    if x_min <= 0.0 <= x_max:
        zx = ml + ((0.0 - x_min) / (x_max - x_min)) * pw
        parts.append(
            f'<line x1="{zx:.1f}" y1="{mt}" x2="{zx:.1f}" y2="{mt + ph}" '
            f'stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 2"/>'
        )
    if y_min <= 0.0 <= y_max:
        zy = mt + (1.0 - (0.0 - y_min) / (y_max - y_min)) * ph
        parts.append(
            f'<line x1="{ml}" y1="{zy:.1f}" x2="{width - mr}" y2="{zy:.1f}" '
            f'stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 2"/>'
        )

    for xv, yv, cv in zip(xf, yf, cf):
        cx = ml + ((float(xv) - x_min) / (x_max - x_min)) * pw
        cy = mt + (1.0 - (float(yv) - y_min) / (y_max - y_min)) * ph
        col = pos_color if cv >= 0.0 else neg_color
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="{col}" fill-opacity="0.65"/>'
        )

    # X 轴刻度与轴标题
    for frac, val_x, anchor in (
        (0.0, x_min, "start"),
        (0.5, 0.5 * (x_min + x_max), "middle"),
        (1.0, x_max, "end"),
    ):
        xp = ml + frac * pw
        parts.append(
            f'<text x="{xp:.1f}" y="{height - 16}" text-anchor="{anchor}" '
            f'font-size="10.5" fill="var(--muted)">{escape(_fmt(val_x, pct=pct, digits=1))}</text>'
        )
    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 3}" text-anchor="middle" '
        f'font-size="10.5" fill="var(--muted)">{escape(x_label)} (横轴) vs {escape(y_label)} (纵轴)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def html_monthly_heatmap(
    monthly_returns: List[Dict[str, Any]],
    yearly_returns: List[Dict[str, Any]],
) -> str:
    """渲染分年 × 12 月收益色块热力表（有 yearly_returns 时附带年度汇总列，无则仅显示月度）"""
    if not monthly_returns:
        return '<div class="empty-chart">暂无月度收益数据</div>'

    grid: Dict[int, Dict[int, float]] = {}
    for row in monthly_returns:
        grid.setdefault(int(row["year"]), {})[int(row["month"])] = float(row["return"])
    show_yearly = bool(yearly_returns)
    yr_map = {int(r["year"]): float(r["return"]) for r in yearly_returns}

    headers = "".join(f"<th>{m}月</th>" for m in range(1, 13))
    yr_th = "<th>年度</th>" if show_yearly else ""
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
                bg = (
                    f"rgba(220,38,38,{alpha:.2f})"
                    if v > 0
                    else (f"rgba(22,163,74,{alpha:.2f})" if v < 0 else "transparent")
                )
                cells.append(f'<td style="background:{bg}">{_fmt(v, pct=True, digits=1)}</td>')
        if show_yearly:
            yv = yr_map.get(y)
            cells.append(f"<td><strong>{_fmt(yv, pct=True, digits=1)}</strong></td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    return (
        '<table class="data-table heatmap">'
        f"<thead><tr><th>年份</th>{headers}{yr_th}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )
