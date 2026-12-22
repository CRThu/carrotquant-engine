"""
离散触发信号多条件交叉验证 (cross_validation/verify_trigger.py)

参考实现：SciPy (scipy.stats.ttest_1samp) + 纯 NumPy 逐笔复算。
完全使用 common.py 独立派生的 adj_* 与 ind_can_buy/ind_can_sell，杜绝循环论证。
覆盖条件：
- 方向覆盖：纯多头金叉 (+1)、纯空头死叉 (-1)、多空混合 (-1/0/+1)
- 时机与可交易性：entry ∈ ("open", "close") × respect_tradable ∈ (True, False)
- 全量核验：total_triggers/total_long/total_short、active_days、coverage、peak_horizon、
  n_triggers、mean/median/std_return、t_stat、win_rate、profit_factor、payoff_ratio、
  p10/p90、avg_mae/avg_mfe、月度时间等权 time_weighted_mean_return/win_rate/n_active_months、
  以及导出 report.json / triggers.csv 逐笔数值一致性。
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from scipy import stats

from cq.engine import BacktestConfig, EngineConfig, ReportConfig, trigger

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import SampleDataset, VerificationSuite, load_sample_dataset
else:
    from .common import SampleDataset, VerificationSuite, load_sample_dataset


def _verify_single_trigger_case(
    suite: VerificationSuite,
    ds: SampleDataset,
    signal_mat: np.ndarray,
    *,
    case: str,
    entry: Literal["open", "close"],
    respect_tradable: bool,
    horizons: Tuple[int, ...],
    check_bundle: bool,
) -> None:
    panel = ds.panel_tradable
    adj_open = ds.adj_open
    adj_high = ds.adj_high
    adj_low = ds.adj_low
    adj_close = ds.adj_close
    ind_can_buy = ds.ind_can_buy
    ind_can_sell = ds.ind_can_sell
    t_len, n_sym = panel.shape
    tz_sh = ZoneInfo("Asia/Shanghai")
    month_keys = [
        datetime.fromtimestamp(int(ts) / 1000.0, tz=timezone.utc).astimezone(tz_sh).strftime("%Y-%m")
        for ts in ds.dates
    ]

    trig_run = trigger.run(
        signal_mat,
        panel,
        config=EngineConfig(backtest=BacktestConfig(matching_mode=entry, tz="Asia/Shanghai")),
        horizons=horizons,
        respect_tradable=respect_tradable,
    )
    trig_res = trig_run.result

    # 独立构造方向与可交易掩码（多头受 can_buy 过滤，空头受 can_sell 过滤）
    sig_dir = np.where(np.isfinite(signal_mat), np.sign(signal_mat), 0.0)
    if respect_tradable:
        if entry == "open":
            buy_ok = np.zeros_like(ind_can_buy, dtype=bool)
            sell_ok = np.zeros_like(ind_can_sell, dtype=bool)
            buy_ok[:-1] = ind_can_buy[1:]
            sell_ok[:-1] = ind_can_sell[1:]
        else:
            buy_ok = ind_can_buy
            sell_ok = ind_can_sell
        sig_eff = np.where((sig_dir > 0.0) & buy_ok, 1.0, np.where((sig_dir < 0.0) & sell_ok, -1.0, 0.0))
    else:
        sig_eff = sig_dir.copy()
        if entry == "open":
            sig_eff[-1, :] = 0.0

    t_idx, s_idx = np.where(sig_eff != 0.0)
    dirs = sig_eff[t_idx, s_idx]
    ref_total = int(t_idx.size)
    ref_long = int(np.sum(dirs > 0.0))
    ref_short = int(np.sum(dirs < 0.0))
    ref_active_days = int(np.unique(t_idx).size)
    cov_slice = np.mean(sig_eff != 0.0, axis=1, dtype=np.float64)
    ref_cov = float(np.mean(cov_slice[:-1] if entry == "open" else cov_slice))

    suite.check_ge(case, "total_triggers_non_trivial", ref_total, 1000)
    suite.check_equal(case, "total_triggers", trig_res.total_triggers, ref_total)
    suite.check_equal(case, "total_long", trig_res.total_long, ref_long)
    suite.check_equal(case, "total_short", trig_res.total_short, ref_short)
    suite.check_equal(case, "active_days", trig_res.active_days, ref_active_days)
    suite.check_close(case, "coverage", trig_res.coverage, ref_cov, atol=1e-12)

    ref_tw_means: Dict[int, float] = {}
    ref_h5_rets: List[float] = []

    for h in horizons:
        rets: List[float] = []
        maes: List[float] = []
        mfes: List[float] = []
        monthly_buckets: Dict[str, List[float]] = defaultdict(list)

        for t, j, d in zip(t_idx, s_idx, dirs):
            t_i, j_i = int(t), int(j)
            if entry == "open":
                in_t = t_i + 1
                out_t = t_i + 1 + h
                if out_t >= t_len:
                    continue
                p_in = adj_open[in_t, j_i]
                p_out = adj_open[out_t, j_i]
                hi_win = adj_high[in_t:out_t, j_i]
                lo_win = adj_low[in_t:out_t, j_i]
            else:
                in_t = t_i
                out_t = t_i + h
                if out_t >= t_len:
                    continue
                p_in = adj_close[in_t, j_i]
                p_out = adj_close[out_t, j_i]
                hi_win = adj_high[in_t + 1 : out_t + 1, j_i]
                lo_win = adj_low[in_t + 1 : out_t + 1, j_i]

            if not (np.isfinite(p_in) and p_in > 0.0 and np.isfinite(p_out) and p_out > 0.0):
                continue

            raw_ret = (p_out - p_in) / p_in
            signed_ret = raw_ret * float(d)
            rets.append(signed_ret)
            monthly_buckets[month_keys[t_i]].append(signed_ret)
            if h == 5:
                ref_h5_rets.append(signed_ret)

            # 无条件纳入 p_in 与 p_out，确保停牌窗口口径与 trigger.py 一致
            hi_fin = hi_win[np.isfinite(hi_win)]
            lo_fin = lo_win[np.isfinite(lo_win)]
            win_hi = max(float(p_in), float(p_out), float(np.max(hi_fin)) if hi_fin.size > 0 else float(p_in))
            win_lo = min(float(p_in), float(p_out), float(np.min(lo_fin)) if lo_fin.size > 0 else float(p_in))
            if d > 0.0:
                mfe_v = max(0.0, (win_hi - p_in) / p_in, signed_ret)
                mae_v = min(0.0, (win_lo - p_in) / p_in, signed_ret)
            else:
                mfe_v = max(0.0, (p_in - win_lo) / p_in, signed_ret)
                mae_v = min(0.0, (p_in - win_hi) / p_in, signed_ret)
            mfes.append(mfe_v)
            maes.append(mae_v)

        arr = np.asarray(rets, dtype=np.float64)
        ref_n = int(arr.size)
        ref_mean = float(np.mean(arr))
        ref_med = float(np.median(arr))
        ref_std = float(np.std(arr, ddof=1))
        ref_t = float(stats.ttest_1samp(arr, 0.0).statistic)
        ref_win = float(np.mean(arr > 0.0))
        wins_arr = arr[arr > 0.0]
        losses_arr = arr[arr < 0.0]
        ref_pf = float(np.sum(wins_arr) / np.abs(np.sum(losses_arr)))
        ref_payoff = float(np.mean(wins_arr) / np.abs(np.mean(losses_arr)))
        ref_p10 = float(np.percentile(arr, 10))
        ref_p90 = float(np.percentile(arr, 90))
        ref_mae = float(np.mean(maes))
        ref_mfe = float(np.mean(mfes))

        m_means = np.array([float(np.mean(v)) for v in monthly_buckets.values()], dtype=np.float64)
        m_wins = np.array([float(np.mean(np.asarray(v) > 0.0)) for v in monthly_buckets.values()], dtype=np.float64)
        ref_tw_mean = float(np.mean(m_means))
        ref_tw_win = float(np.mean(m_wins))
        ref_n_months = int(len(monthly_buckets))
        ref_tw_means[h] = ref_tw_mean

        st = trig_res.horizon_stats[h]
        suite.check_ge(case, f"h={h}.n_triggers_non_trivial", ref_n, 1000)
        suite.check_equal(case, f"h={h}.n_triggers", int(st["n_triggers"]), ref_n)
        suite.check_close(case, f"h={h}.mean_return", st["mean_return"], ref_mean, atol=1e-12)
        suite.check_close(case, f"h={h}.median_return", st["median_return"], ref_med, atol=1e-12)
        suite.check_close(case, f"h={h}.std_return", st["std_return"], ref_std, atol=1e-12)
        suite.check_close(case, f"h={h}.t_stat", st["t_stat"], ref_t, atol=1e-11)
        suite.check_close(case, f"h={h}.win_rate", st["win_rate"], ref_win, atol=1e-12)
        suite.check_close(case, f"h={h}.profit_factor", st["profit_factor"], ref_pf, atol=1e-11)
        suite.check_close(case, f"h={h}.payoff_ratio", st["payoff_ratio"], ref_payoff, atol=1e-11)
        suite.check_close(case, f"h={h}.p10_return", st["p10_return"], ref_p10, atol=1e-12)
        suite.check_close(case, f"h={h}.p90_return", st["p90_return"], ref_p90, atol=1e-12)
        suite.check_close(case, f"h={h}.avg_mae", st["avg_mae"], ref_mae, atol=1e-12)
        suite.check_close(case, f"h={h}.avg_mfe", st["avg_mfe"], ref_mfe, atol=1e-12)
        suite.check_close(case, f"h={h}.time_weighted_mean_return", st["time_weighted_mean_return"], ref_tw_mean, atol=1e-12)
        suite.check_close(case, f"h={h}.time_weighted_win_rate", st["time_weighted_win_rate"], ref_tw_win, atol=1e-12)
        suite.check_equal(case, f"h={h}.n_active_months", int(st["n_active_months"]), ref_n_months)

    ref_peak_h = max(horizons, key=lambda hh: ref_tw_means[hh])
    suite.check_equal(case, "peak_horizon", trig_res.peak_horizon, ref_peak_h)

    if check_bundle:
        with tempfile.TemporaryDirectory() as tmpdir:
            files = trig_run.export(
                Path(tmpdir) / "csv", config=EngineConfig(report=ReportConfig(data_format="csv"))
            )
            rep_json = json.loads(files["json"].read_text(encoding="utf-8"))
            trig_df = pl.read_csv(files["triggers"])
            suite.check_equal(case, "bundle.report_type", rep_json["metadata"]["type"], "trigger")
            suite.check_equal(case, "bundle.schema_version", rep_json["metadata"]["version"]["schema"], "1.0")
            suite.check_equal(case, "bundle.triggers_rows", trig_df.height, ref_total)
            suite.check_close(
                case,
                "bundle.json_mean_ret_h5",
                rep_json["tables"]["horizons"]["5"]["mean"],
                trig_res.horizon_stats[5]["mean_return"],
                atol=1e-12,
            )
            csv_r5 = trig_df.filter(pl.col("ret_5").is_finite())["ret_5"].to_numpy()
            suite.check_le(
                case,
                "bundle.csv_ret_5_max_diff",
                float(np.max(np.abs(csv_r5 - np.asarray(ref_h5_rets, dtype=np.float64)))),
                1e-12,
            )
            # 独立校验事件研究锚点、可交易拦截统计与同标的聚簇间隔统计及 Parquet 导出
            es_offsets = trig_res.event_study.get("offsets", [])
            if 0 in es_offsets:
                z_i = es_offsets.index(0)
                suite.check_close(case, "event_study.t0_zero", trig_res.event_study["mean_return"][z_i], 0.0, atol=1e-12)
            raw_sig_mask = (sig_dir != 0.0).copy()
            if entry == "open":
                raw_sig_mask[-1, :] = False
            ref_raw = int(np.sum(raw_sig_mask))
            ref_blocked = max(ref_raw - ref_total, 0)
            ref_block_rate = ref_blocked / float(ref_raw) if ref_raw > 0 else 0.0
            suite.check_equal(case, "filter_stats.raw_triggers", int(trig_res.filter_stats["raw_triggers"]), ref_raw)
            suite.check_equal(case, "filter_stats.tradable_eq_total", int(trig_res.filter_stats["tradable_triggers"]), ref_total)
            suite.check_equal(case, "filter_stats.blocked_triggers", int(trig_res.filter_stats["blocked_triggers"]), ref_blocked)
            suite.check_close(case, "filter_stats.block_rate", float(trig_res.filter_stats["block_rate"]), ref_block_rate, atol=1e-12)
            # 独立复算同标的触发间隔均值
            ref_gaps: List[int] = []
            by_sym: Dict[int, List[int]] = defaultdict(list)
            for ti_g, si_g in zip(t_idx, s_idx):
                by_sym[int(si_g)].append(int(ti_g))
            for steps_list in by_sym.values():
                steps_list.sort()
                for a_s, b_s in zip(steps_list[:-1], steps_list[1:]):
                    ref_gaps.append(b_s - a_s)
            if ref_gaps:
                suite.check_close(case, "cluster.mean_gap", float(trig_res.cluster_stats["mean_gap"]), float(np.mean(ref_gaps)), atol=1e-12)
                suite.check_close(
                    case,
                    "cluster.next_bar_repeat_rate",
                    float(trig_res.cluster_stats["next_bar_repeat_rate"]),
                    float(np.mean(np.asarray(ref_gaps) == 1)),
                    atol=1e-12,
                )
            pq_files = trig_run.export(
                Path(tmpdir) / "pq", config=EngineConfig(report=ReportConfig(data_format="parquet"))
            )
            suite.check_equal(case, "bundle.pq_triggers_rows", pl.read_parquet(pq_files["triggers"]).height, ref_total)
            # 独立核对逐 Bar long_count / short_count 拆分与 trigger_count 守恒
            sf_df = pl.read_parquet(pq_files["series"])
            ref_long_cnt = np.zeros(t_len, dtype=np.int64)
            ref_short_cnt = np.zeros(t_len, dtype=np.int64)
            np.add.at(ref_long_cnt, t_idx[dirs > 0.0], 1)
            np.add.at(ref_short_cnt, t_idx[dirs < 0.0], 1)
            suite.check_equal(
                case,
                "series.long_count_exact",
                bool(np.array_equal(sf_df["long_count"].to_numpy(), ref_long_cnt)),
                True,
            )
            suite.check_equal(
                case,
                "series.short_count_exact",
                bool(np.array_equal(sf_df["short_count"].to_numpy(), ref_short_cnt)),
                True,
            )
            suite.check_equal(
                case,
                "series.count_conservation",
                bool(np.array_equal(sf_df["trigger_count"].to_numpy(), ref_long_cnt + ref_short_cnt)),
                True,
            )


def run_trigger_verification(ds: SampleDataset) -> VerificationSuite:
    suite = VerificationSuite(name="verify_trigger (SciPy + Pure NumPy, Long/Short/Mixed)")
    horizons = (1, 3, 5, 10, 20)

    # 1. 纯多头金叉 (+1)：覆盖 open/close × tradable=True/False
    for entry in ("open", "close"):
        for respect_tradable in (True, False):
            _verify_single_trigger_case(
                suite,
                ds,
                ds.golden_cross,
                case=f"long(+1), matching_mode={entry}, tradable={respect_tradable}",
                entry=entry,
                respect_tradable=respect_tradable,
                horizons=horizons,
                check_bundle=True,
            )

    # 2. 纯空头死叉 (-1)：覆盖 can_sell 过滤与做空方向 MAE/MFE 翻转
    _verify_single_trigger_case(
        suite,
        ds,
        ds.death_cross,
        case="short(-1), matching_mode=open, tradable=True",
        entry="open",
        respect_tradable=True,
        horizons=horizons,
        check_bundle=False,
    )

    # 3. 多空混合 (-1/0/+1)：覆盖双向混合统计与 close 入场
    _verify_single_trigger_case(
        suite,
        ds,
        ds.mixed_cross,
        case="mixed(-1/+1), matching_mode=close, tradable=True",
        entry="close",
        respect_tradable=True,
        horizons=horizons,
        check_bundle=True,
    )

    return suite


def main() -> int:
    ds = load_sample_dataset()
    suite = run_trigger_verification(ds)
    suite.print_summary()
    return 0 if suite.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
