"""
本地真实数据交叉验证公共底座 (cross_validation/common.py)

职责：
1. 从本地 D:\\QuantProd（可通过环境变量 CQ_XVAL_DATA_ROOT 覆盖）加载真实主板 A 股样本；
2. 独立于 cq.engine 内部实现，直接由原始 OHLCV 与复权因子计算后复权价、涨跌停/停牌掩码、
   MA5/MA20 连续因子、金叉(+1)/死叉(-1)/混合(-1/0/+1)触发与 Top-K 目标权重（杜绝循环论证）；
3. 同步构造被测 Panel 对象供各验证套件对比，并提供严格的 CheckResult / VerificationSuite
   （防假阳性：NaN/Inf/空样本一律判定 FAIL，JSON 序列化强制 allow_nan=False）。
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import cq.data
from cq.engine import Panel, backtest, infer_limit_masks

DEFAULT_DATA_ROOT = os.environ.get("CQ_XVAL_DATA_ROOT", r"D:\QuantProd")
DEFAULT_START_DATE = "2023-01-01"
DEFAULT_END_DATE = "2026-12-15"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _json_safe_val(val: Any) -> Any:
    """将非有限浮点转为字符串，确保 allow_nan=False 严格落盘合法 JSON"""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else str(f)
    if isinstance(val, (int, np.integer)):
        return int(val)
    return val


@dataclass
class CheckResult:
    """单项交叉验证断言结果"""

    suite: str
    case: str
    metric: str
    cq_value: Any
    ref_value: Any
    diff: Optional[float]
    tolerance: str
    passed: bool
    note: str = ""


@dataclass
class VerificationSuite:
    """单项验证套件收集器（严格防假阳性：NaN/Inf/空样本一律判定 FAIL）"""

    name: str
    results: List[CheckResult] = field(default_factory=list)
    started_at: float = field(default_factory=time.perf_counter)

    def check_equal(
        self,
        case: str,
        metric: str,
        cq_val: Any,
        ref_val: Any,
        *,
        note: str = "",
    ) -> None:
        passed = bool(cq_val == ref_val)
        diff: Optional[float] = None
        if (
            not isinstance(cq_val, (bool, np.bool_))
            and not isinstance(ref_val, (bool, np.bool_))
            and isinstance(cq_val, (int, float, np.number))
            and isinstance(ref_val, (int, float, np.number))
        ):
            d = float(abs(cq_val - ref_val))
            diff = d if math.isfinite(d) else None
        self.results.append(
            CheckResult(
                suite=self.name,
                case=case,
                metric=metric,
                cq_value=_json_safe_val(cq_val),
                ref_value=_json_safe_val(ref_val),
                diff=diff,
                tolerance="exact",
                passed=passed,
                note=note,
            )
        )

    def check_close(
        self,
        case: str,
        metric: str,
        cq_val: float,
        ref_val: float,
        *,
        atol: float = 1e-12,
        rtol: float = 0.0,
        note: str = "",
    ) -> None:
        cq_f = float(cq_val)
        ref_f = float(ref_val)
        tol_str = f"atol={atol:.1e}" if rtol == 0.0 else f"atol={atol:.1e}, rtol={rtol:.1e}"
        if not (math.isfinite(cq_f) and math.isfinite(ref_f)):
            self.results.append(
                CheckResult(
                    suite=self.name,
                    case=case,
                    metric=metric,
                    cq_value=str(cq_f),
                    ref_value=str(ref_f),
                    diff=None,
                    tolerance=tol_str,
                    passed=False,
                    note="检测到非有限值 (NaN/Inf)，严禁伪通过",
                )
            )
            return
        diff = abs(cq_f - ref_f)
        bound = atol + rtol * abs(ref_f)
        passed = diff <= bound
        self.results.append(
            CheckResult(
                suite=self.name,
                case=case,
                metric=metric,
                cq_value=cq_f,
                ref_value=ref_f,
                diff=diff,
                tolerance=tol_str,
                passed=passed,
                note=note,
            )
        )

    def check_ge(
        self,
        case: str,
        metric: str,
        val: float,
        min_bound: float,
        *,
        note: str = "",
    ) -> None:
        v = float(val)
        passed = math.isfinite(v) and v >= min_bound
        self.results.append(
            CheckResult(
                suite=self.name,
                case=case,
                metric=metric,
                cq_value=_json_safe_val(v),
                ref_value=f">={min_bound}",
                diff=(v - min_bound) if math.isfinite(v) else None,
                tolerance=f">={min_bound}",
                passed=passed,
                note=note if math.isfinite(v) else "检测到非有限值 (NaN/Inf)",
            )
        )

    def check_le(
        self,
        case: str,
        metric: str,
        val: float,
        max_bound: float,
        *,
        note: str = "",
    ) -> None:
        v = float(val)
        passed = math.isfinite(v) and v <= max_bound
        self.results.append(
            CheckResult(
                suite=self.name,
                case=case,
                metric=metric,
                cq_value=_json_safe_val(v),
                ref_value=f"<={max_bound}",
                diff=(v - max_bound) if math.isfinite(v) else None,
                tolerance=f"<={max_bound}",
                passed=passed,
                note=note if math.isfinite(v) else "检测到非有限值 (NaN/Inf)",
            )
        )

    @property
    def n_total(self) -> int:
        return len(self.results)

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def n_failed(self) -> int:
        return self.n_total - self.n_passed

    @property
    def all_passed(self) -> bool:
        return self.n_total > 0 and self.n_failed == 0

    def print_summary(self) -> None:
        elapsed = time.perf_counter() - self.started_at
        status = "PASS" if self.all_passed else "FAIL"
        print(f"\n[{status}] {self.name}: {self.n_passed}/{self.n_total} checks passed ({elapsed:.2f}s)")
        for r in self.results:
            if not r.passed:
                print(
                    f"  [FAIL] {r.case} :: {r.metric} | cq={r.cq_value} vs ref={r.ref_value} "
                    f"(diff={r.diff}, tol={r.tolerance}) {r.note}"
                )


def rolling_mean_2d(arr: np.ndarray, window: int) -> np.ndarray:
    """严格因果滚动均值"""
    t_len, n_sym = arr.shape
    out = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    if t_len < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(arr, window, axis=0)
    valid = np.all(np.isfinite(windows), axis=2)
    means = np.mean(np.where(valid[:, :, None], windows, 0.0), axis=2)
    out[window - 1 :] = np.where(valid, means, np.nan)
    return out


def independent_limit_masks(
    raw_open: np.ndarray,
    raw_high: np.ndarray,
    raw_low: np.ndarray,
    raw_close: np.ndarray,
    volume: np.ndarray,
    adj_factors: np.ndarray,
    *,
    limit_pct: float = 0.098,
) -> Tuple[np.ndarray, np.ndarray]:
    """零 cq.engine 依赖的停牌与一字涨跌停可交易掩码计算"""
    t_len, n_sym = raw_close.shape
    base_tradable = (
        np.isfinite(raw_open)
        & (raw_open > 0.0)
        & np.isfinite(raw_close)
        & (raw_close > 0.0)
        & np.isfinite(volume)
        & (volume > 0.0)
    )
    can_buy = base_tradable.copy()
    can_sell = base_tradable.copy()
    if t_len < 2:
        return can_buy, can_sell

    adj_close = raw_close * adj_factors
    ffill_adj_close = np.full_like(adj_close, np.nan)
    for j in range(n_sym):
        last = np.nan
        for t in range(t_len):
            if np.isfinite(adj_close[t, j]) and adj_close[t, j] > 0.0:
                last = adj_close[t, j]
            ffill_adj_close[t, j] = last

    prev_c = ffill_adj_close[:-1]
    curr_c = adj_close[1:]
    valid_prev = np.isfinite(prev_c) & (prev_c > 0.0) & np.isfinite(curr_c) & (curr_c > 0.0)
    one_tick = (
        np.isfinite(raw_high[1:])
        & np.isfinite(raw_low[1:])
        & (raw_high[1:] > 0.0)
        & (np.abs(raw_high[1:] - raw_low[1:]) <= 1e-8)
    )
    ret = np.where(valid_prev, (curr_c - prev_c) / np.where(valid_prev, prev_c, 1.0), 0.0)
    can_buy[1:] &= ~(valid_prev & one_tick & (ret >= limit_pct))
    can_sell[1:] &= ~(valid_prev & one_tick & (ret <= -limit_pct))
    return can_buy, can_sell


def independent_top_k_weights(
    score: np.ndarray,
    k: int,
    *,
    rebalance_every: int = 1,
) -> np.ndarray:
    """零 cq.engine 依赖的 Top-K 等权目标权重构造"""
    t_len, n_sym = score.shape
    out = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    for t in range(0, t_len, rebalance_every):
        out[t, :] = 0.0
        row = score[t]
        cand = [j for j in range(n_sym) if np.isfinite(row[j])]
        if not cand:
            continue
        cand.sort(key=lambda j: (-float(row[j]), j))
        sel = cand[:k]
        w_val = 1.0 / float(len(sel))
        for j in sel:
            out[t, j] = w_val
    return out


@dataclass
class SampleDataset:
    """共享真实样本数据集（所有独立参考数组均直接由原始行情派生，不依赖 Panel 内部方法）"""

    symbols: List[str]
    dates: np.ndarray
    raw_open: np.ndarray
    raw_high: np.ndarray
    raw_low: np.ndarray
    raw_close: np.ndarray
    volume: np.ndarray
    adj_factors: np.ndarray
    adj_open: np.ndarray
    adj_high: np.ndarray
    adj_low: np.ndarray
    adj_close: np.ndarray
    ind_can_buy: np.ndarray
    ind_can_sell: np.ndarray
    benchmark: np.ndarray
    panel_base: Panel
    panel_tradable: Panel
    ma5: np.ndarray
    ma20: np.ndarray
    ma_spread: np.ndarray
    golden_cross: np.ndarray
    death_cross: np.ndarray
    mixed_cross: np.ndarray


_DATASET_CACHE: Dict[Tuple[str, str, str, int], SampleDataset] = {}


def load_sample_dataset(
    *,
    root: str = DEFAULT_DATA_ROOT,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    n_symbols: int = 50,
    use_cache: bool = True,
) -> SampleDataset:
    """从本地 QuantProd 数据库加载真实高流动性主板 A 股样本（按参数隔离缓存）"""
    cache_key = (str(Path(root).resolve()), start_date, end_date, int(n_symbols))
    if use_cache and cache_key in _DATASET_CACHE:
        return _DATASET_CACHE[cache_key]

    data_root = Path(root)
    if not data_root.exists():
        raise FileNotFoundError(
            f"本地行情库路径不存在: {data_root}。请设置环境变量 CQ_XVAL_DATA_ROOT 指向本地 QuantProd 目录。"
        )

    cq.data.configure(
        root=str(data_root),
        mounts=["data/offline", "data/external"],
        logs={"level": "WARNING", "console": True, "file": False},
    )

    # 流动性选股窗口与 start_date 联动（取前 180 天，避免与参数脱节）
    dt_start = datetime.strptime(start_date, "%Y-%m-%d")
    liq_end = min(
        (dt_start + timedelta(days=180)).strftime("%Y-%m-%d"),
        end_date,
    )

    liq_df = (
        cq.data.timeseries.scan(
            table_id="ashare.kline.1d.raw.qmt",
            start_date=start_date,
            end_date=liq_end,
            columns=["symbol", "amount", "volume"],
            sort=False,
        )
        .filter(
            pl.col("symbol").str.starts_with("sh.60")
            | pl.col("symbol").str.starts_with("sz.00")
        )
        .group_by("symbol")
        .agg(
            pl.col("amount").sum().alias("total_amount"),
            (pl.col("volume") > 0).sum().alias("active_days"),
        )
        .filter(pl.col("active_days") >= 100)
        .sort("total_amount", descending=True)
        .head(n_symbols)
        .collect()
    )
    symbols = sorted(liq_df["symbol"].to_list())
    if len(symbols) < n_symbols:
        raise RuntimeError(f"有效流动性标的不足 {n_symbols} 只，实际仅 {len(symbols)} 只。")

    raw_mat = cq.data.timeseries.matrix(
        fields=["open", "high", "low", "close", "volume", "amount"],
        table_id="ashare.kline.1d.raw.qmt",
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
    )
    adj_obj = cq.data.DataAdjuster.load_factors(
        dates=raw_mat.dates,
        symbols=raw_mat.symbols,
        factor_table_id="ashare.adj_factor.qmt",
    )
    adj_factors = np.asarray(adj_obj.for_dates(raw_mat.dates), dtype=np.float64)

    bench_mat = cq.data.timeseries.matrix(
        fields=["close"],
        table_id="aindex.kline.1d.raw.qmt",
        symbols=["sh.000300"],
        start_date=start_date,
        end_date=end_date,
    )
    bench_map = dict(zip(bench_mat.dates.tolist(), bench_mat["close"][:, 0].tolist()))
    bench_arr = np.array([bench_map.get(int(d), np.nan) for d in raw_mat.dates], dtype=np.float64)

    raw_open = raw_mat["open"].astype(np.float64)
    raw_high = raw_mat["high"].astype(np.float64)
    raw_low = raw_mat["low"].astype(np.float64)
    raw_close = raw_mat["close"].astype(np.float64)
    volume = raw_mat["volume"].astype(np.float64)

    # 独立计算后复权价与涨跌停/停牌掩码（不依赖 Panel 内部方法）
    adj_open = raw_open * adj_factors
    adj_high = raw_high * adj_factors
    adj_low = raw_low * adj_factors
    adj_close = raw_close * adj_factors
    ind_can_buy, ind_can_sell = independent_limit_masks(
        raw_open, raw_high, raw_low, raw_close, volume, adj_factors
    )

    # 被测 Panel 实例（仅用于传入被测 API）
    panel_base = Panel.from_matrix(raw_mat, adj_factors=adj_obj, benchmark=bench_arr)
    cq_can_buy, cq_can_sell = infer_limit_masks(panel_base)
    panel_tradable = panel_base.with_tradable(can_buy=cq_can_buy, can_sell=cq_can_sell)

    # 由独立后复权收盘价计算连续因子与多/空/混合离散触发
    ma5 = rolling_mean_2d(adj_close, 5)
    ma20 = rolling_mean_2d(adj_close, 20)
    ma_spread = np.where(
        np.isfinite(ma5) & np.isfinite(ma20) & (ma20 > 0.0),
        ma5 / ma20 - 1.0,
        np.nan,
    )

    golden_cross = np.zeros_like(ma_spread, dtype=np.float64)
    death_cross = np.zeros_like(ma_spread, dtype=np.float64)
    prev_diff = ma5[:-1] - ma20[:-1]
    curr_diff = ma5[1:] - ma20[1:]
    valid_pair = np.isfinite(prev_diff) & np.isfinite(curr_diff)
    golden_cross[1:][valid_pair & (prev_diff <= 0.0) & (curr_diff > 0.0)] = 1.0
    death_cross[1:][valid_pair & (prev_diff >= 0.0) & (curr_diff < 0.0)] = -1.0
    mixed_cross = golden_cross + death_cross

    ds = SampleDataset(
        symbols=symbols,
        dates=raw_mat.dates.astype(np.int64),
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        volume=volume,
        adj_factors=adj_factors,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        ind_can_buy=ind_can_buy,
        ind_can_sell=ind_can_sell,
        benchmark=bench_arr,
        panel_base=panel_base,
        panel_tradable=panel_tradable,
        ma5=ma5,
        ma20=ma20,
        ma_spread=ma_spread,
        golden_cross=golden_cross,
        death_cross=death_cross,
        mixed_cross=mixed_cross,
    )
    if use_cache:
        _DATASET_CACHE[cache_key] = ds
    return ds


def verify_common_primitives(ds: SampleDataset) -> VerificationSuite:
    """独立校验 Panel 后复权视图、infer_limit_masks 与 top_k_weights，彻底消除循环论证"""
    suite = VerificationSuite(name="verify_primitives (Panel / LimitMasks / TopKWeights)")

    # 1. 校验 Panel.adj_* 与独立 raw_* * adj_factors 逐元素一致
    for name, cq_arr, ref_arr in [
        ("adj_open", ds.panel_base.adj_open, ds.adj_open),
        ("adj_high", ds.panel_base.adj_high, ds.adj_high),
        ("adj_low", ds.panel_base.adj_low, ds.adj_low),
        ("adj_close", ds.panel_base.adj_close, ds.adj_close),
    ]:
        fin_eq = bool(np.array_equal(np.isfinite(cq_arr), np.isfinite(ref_arr)))
        suite.check_equal("panel_adj", f"{name}.finite_mask_equal", fin_eq, True)
        m = np.isfinite(ref_arr)
        max_diff = float(np.max(np.abs(cq_arr[m] - ref_arr[m]))) if np.any(m) else float("nan")
        suite.check_le("panel_adj", f"{name}.max_abs_diff", max_diff, 1e-12)

    # 2. 校验 infer_limit_masks 与独立涨跌停/停牌掩码逐元素一致
    cq_buy, cq_sell = infer_limit_masks(ds.panel_base)
    suite.check_equal("limit_masks", "can_buy_exact_match", bool(np.array_equal(cq_buy, ds.ind_can_buy)), True)
    suite.check_equal("limit_masks", "can_sell_exact_match", bool(np.array_equal(cq_sell, ds.ind_can_sell)), True)

    # 3. 校验 top_k_weights 与独立 Top-K 权重构造逐元素一致（含周频与日频）
    pos_factor = np.where(np.isfinite(ds.ma_spread) & (ds.ma_spread > 0.0), ds.ma_spread, np.nan)
    for rebal in (1, 5):
        cq_w = backtest.top_k_weights(pos_factor, k=10, rebalance_every=rebal)
        ref_w = independent_top_k_weights(pos_factor, k=10, rebalance_every=rebal)
        nan_eq = bool(np.array_equal(np.isnan(cq_w), np.isnan(ref_w)))
        suite.check_equal(f"top_k_weights(rebal={rebal})", "nan_mask_equal", nan_eq, True)
        fin = np.isfinite(ref_w)
        max_w_diff = float(np.max(np.abs(cq_w[fin] - ref_w[fin]))) if np.any(fin) else float("nan")
        suite.check_le(f"top_k_weights(rebal={rebal})", "max_abs_diff", max_w_diff, 1e-15)

    return suite


def save_suite_json(suites: List[VerificationSuite], path: Path) -> None:
    """保存结构化交叉验证结果 JSON（强制 allow_nan=False 杜绝非法 JSON）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "all_passed": all(s.all_passed for s in suites),
        "total_checks": sum(s.n_total for s in suites),
        "passed_checks": sum(s.n_passed for s in suites),
        "failed_checks": sum(s.n_failed for s in suites),
        "suites": [
            {
                "name": s.name,
                "passed": s.all_passed,
                "n_passed": s.n_passed,
                "n_total": s.n_total,
                "checks": [asdict(r) for r in s.results],
            }
            for s in suites
        ],
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
