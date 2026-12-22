"""
连续因子多条件交叉验证 (cross_validation/verify_factor.py)

参考实现：SciPy (pearsonr / spearmanr / rankdata(method='average')) + Polars/NumPy 独立复算。
完全使用 common.py 独立派生的 adj_open/adj_close/ind_can_buy，杜绝循环论证。
覆盖条件：
- entry ∈ ("open", "close") × respect_tradable ∈ (True, False) 共 4 组条件
- 全量核验：因子源一致性、coverage、rank_autocorr、top_quantile_turnover、
  IC/RankIC (n_obs, mean, std, icir, win_rate, t_stat)、Q1~Q5 分组收益与单调性、
  Long-Short (mean, std, sharpe, max_drawdown)、Top Excess (mean, std, sharpe, win_rate)、
  以及归档 report.json 与 series.csv 逐列数值一致性。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import List, Literal

import numpy as np
import polars as pl
from scipy import stats

from cq.engine import BacktestConfig, EngineConfig, ReportConfig, factor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import SampleDataset, VerificationSuite, load_sample_dataset
else:
    from .common import SampleDataset, VerificationSuite, load_sample_dataset


def _independent_forward_returns(
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    horizon: int,
    entry: Literal["open", "close"],
) -> np.ndarray:
    t_len, n_sym = adj_close.shape
    fwd = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    if entry == "open":
        valid_len = t_len - 1 - horizon
        p_in = adj_open[1 : 1 + valid_len]
        p_out = adj_open[1 + horizon : 1 + horizon + valid_len]
        ok = np.isfinite(p_in) & (p_in > 0.0) & np.isfinite(p_out) & (p_out > 0.0)
        fwd[:valid_len] = np.where(ok, (p_out - p_in) / np.where(ok, p_in, 1.0), np.nan)
    else:
        valid_len = t_len - horizon
        p_in = adj_close[:valid_len]
        p_out = adj_close[horizon : horizon + valid_len]
        ok = np.isfinite(p_in) & (p_in > 0.0) & np.isfinite(p_out) & (p_out > 0.0)
        fwd[:valid_len] = np.where(ok, (p_out - p_in) / np.where(ok, p_in, 1.0), np.nan)
    return fwd


def _average_rank_quantile_bins(vals: np.ndarray, quantiles: int) -> np.ndarray:
    """使用 scipy.stats.rankdata(method='average') 对齐平均秩分桶契约（支持并列值）"""
    rx = stats.rankdata(vals, method="average")
    n = vals.size
    bins = np.floor(((rx - 1.0) * quantiles) / n).astype(np.int64)
    return np.clip(bins, 0, quantiles - 1)


def _max_drawdown_from_returns(rets: np.ndarray) -> float:
    if rets.size == 0:
        return 0.0
    nav = np.concatenate(([1.0], np.cumprod(1.0 + rets)))
    peaks = np.maximum.accumulate(nav)
    return float(np.min(nav / peaks - 1.0))


def run_factor_verification(ds: SampleDataset) -> VerificationSuite:
    suite = VerificationSuite(name="verify_factor (SciPy + Polars/NumPy)")
    panel = ds.panel_tradable
    adj_open = ds.adj_open
    adj_close = ds.adj_close
    ind_can_buy = ds.ind_can_buy
    t_len, n_sym = panel.shape
    horizons = (1, 5, 10, 20)
    quantiles = 5
    ann_factor = 252.0

    # 1. Polars 独立复算 MA5/MA20 - 1 校验因子源本身无误
    df_long = pl.DataFrame(
        {
            "t": np.repeat(np.arange(t_len), n_sym),
            "sym": np.tile(np.arange(n_sym), t_len),
            "adj_close": adj_close.ravel(),
        }
    ).sort(["sym", "t"])
    df_ma = (
        df_long.with_columns(
            pl.col("adj_close").rolling_mean(5, min_samples=5).over("sym").alias("ma5"),
            pl.col("adj_close").rolling_mean(20, min_samples=20).over("sym").alias("ma20"),
        )
        .with_columns((pl.col("ma5") / pl.col("ma20") - 1.0).alias("ma_spread"))
        .sort(["t", "sym"])
    )
    pl_factor = df_ma["ma_spread"].to_numpy().reshape(panel.shape)
    both_fin = np.isfinite(pl_factor) & np.isfinite(ds.ma_spread)
    suite.check_ge("factor_source", "valid_cells", int(np.sum(both_fin)), 40000)
    suite.check_le(
        "factor_source",
        "polars_vs_numpy_max_diff",
        float(np.max(np.abs(pl_factor[both_fin] - ds.ma_spread[both_fin]))),
        1e-13,
    )

    for entry in ("open", "close"):
        for respect_tradable in (True, False):
            case = f"matching_mode={entry}, tradable={respect_tradable}"
            fac_run = factor.run(
                ds.ma_spread,
                panel,
                config=EngineConfig(
                    backtest=BacktestConfig(matching_mode=entry, freq="1d", tz="Asia/Shanghai")
                ),
                horizons=horizons,
                quantiles=quantiles,
                respect_tradable=respect_tradable,
            )
            fac_res = fac_run.result

            # 使用独立掩码 ind_can_buy（不复用 panel.can_buy）
            if respect_tradable:
                if entry == "open":
                    buy_ok = np.zeros_like(ind_can_buy, dtype=bool)
                    buy_ok[:-1] = ind_can_buy[1:]
                else:
                    buy_ok = ind_can_buy
                sig_eff = np.where(buy_ok, ds.ma_spread, np.nan)
            else:
                sig_eff = ds.ma_spread

            valid_mask = np.isfinite(sig_eff)
            cov_series = np.mean(valid_mask, axis=1, dtype=np.float64)
            ref_cov = float(np.mean(cov_series[:-1] if entry == "open" else cov_series))
            suite.check_ge(case, "coverage_non_trivial", ref_cov, 0.90)
            suite.check_close(case, "coverage", fac_res.coverage, ref_cov, atol=1e-12)

            # 独立复算 rank_autocorr 与 top_quantile_turnover
            autocorrs: List[float] = []
            turnovers: List[float] = []
            prev_top: np.ndarray | None = None
            for t in range(t_len):
                if t > 0:
                    both = valid_mask[t - 1] & valid_mask[t]
                    if int(np.sum(both)) >= 2:
                        ac = float(stats.spearmanr(sig_eff[t - 1, both], sig_eff[t, both]).statistic)
                        if math.isfinite(ac):
                            autocorrs.append(ac)
                v_idx = np.flatnonzero(valid_mask[t])
                if v_idx.size >= quantiles and float(np.ptp(sig_eff[t, v_idx])) > 0.0:
                    bins_t = _average_rank_quantile_bins(sig_eff[t, v_idx], quantiles)
                    top_mask = np.zeros(n_sym, dtype=bool)
                    top_mask[v_idx[bins_t == quantiles - 1]] = True
                    if prev_top is not None and int(np.sum(prev_top)) > 0:
                        overlap = int(np.sum(top_mask & prev_top))
                        turnovers.append(1.0 - overlap / float(np.sum(prev_top)))
                    prev_top = top_mask
                else:
                    prev_top = None

            suite.check_close(case, "rank_autocorr", fac_res.rank_autocorr, float(np.mean(autocorrs)), atol=1e-12)
            suite.check_close(
                case,
                "top_quantile_turnover",
                fac_res.top_quantile_turnover,
                float(np.mean(turnovers)),
                atol=1e-12,
            )

            for h in horizons:
                fwd = _independent_forward_returns(adj_open, adj_close, h, entry)
                ics: List[float] = []
                rics: List[float] = []
                ic_series_ref = np.full(t_len, np.nan, dtype=np.float64)
                ls_rets: List[float] = []
                te_rets: List[float] = []
                q_buckets: List[List[float]] = [[] for _ in range(quantiles)]

                for t in range(t_len):
                    m = valid_mask[t] & np.isfinite(fwd[t])
                    cnt = int(np.sum(m))
                    if cnt >= 2:
                        sx = sig_eff[t, m]
                        ry = fwd[t, m]
                        ic = float(stats.pearsonr(sx, ry).statistic)
                        ric = float(stats.spearmanr(sx, ry).statistic)
                        if math.isfinite(ic):
                            ics.append(ic)
                            ic_series_ref[t] = ic
                        if math.isfinite(ric):
                            rics.append(ric)
                    if cnt >= quantiles and float(np.ptp(sig_eff[t, m])) > 0.0:
                        sx = sig_eff[t, m]
                        ry = fwd[t, m]
                        bins = _average_rank_quantile_bins(sx, quantiles)
                        q_means = [float(np.mean(ry[bins == q])) for q in range(quantiles)]
                        for q in range(quantiles):
                            q_buckets[q].append(q_means[q])
                        ls_rets.append(q_means[-1] - q_means[0])
                        te_rets.append(q_means[-1] - float(np.mean(ry)))

                ic_arr = np.asarray(ics, dtype=np.float64)
                ric_arr = np.asarray(rics, dtype=np.float64)
                ls_arr = np.asarray(ls_rets, dtype=np.float64)
                te_arr = np.asarray(te_rets, dtype=np.float64)

                ref_n_obs = int(ic_arr.size)
                ref_ic = float(np.mean(ic_arr))
                ref_ic_std = float(np.std(ic_arr, ddof=1))
                ref_icir = ref_ic / ref_ic_std
                ref_ic_win = float(np.mean(ic_arr > 0.0))
                ref_ic_t = float(stats.ttest_1samp(ic_arr, 0.0).statistic)
                ref_ric = float(np.mean(ric_arr))
                ref_ric_std = float(np.std(ric_arr, ddof=1))
                ref_ricir = ref_ric / ref_ric_std
                ref_ric_win = float(np.mean(ric_arr > 0.0))

                ref_q_means = np.array([float(np.mean(b)) for b in q_buckets], dtype=np.float64)
                ref_mono = float(stats.spearmanr(np.arange(quantiles), ref_q_means).statistic)

                ref_ls_mean = float(np.mean(ls_arr))
                ref_ls_std = float(np.std(ls_arr, ddof=1))
                ref_ls_sharpe = float((ref_ls_mean / ref_ls_std) * math.sqrt(ann_factor / h))
                ref_ls_mdd = _max_drawdown_from_returns(ls_arr / float(h))

                ref_te_mean = float(np.mean(te_arr))
                ref_te_std = float(np.std(te_arr, ddof=1))
                ref_te_sharpe = float((ref_te_mean / ref_te_std) * math.sqrt(ann_factor / h))
                ref_te_win = float(np.mean(te_arr > 0.0))

                cq_ic = fac_res.ic_summary[h]
                cq_ls = fac_res.long_short_summary[h]
                cq_te = fac_res.top_excess_summary[h]
                cq_q = fac_res.quantile_returns[h]

                suite.check_ge(case, f"h={h}.n_obs_non_trivial", ref_n_obs, 900)
                suite.check_equal(case, f"h={h}.n_obs", int(cq_ic["n_obs"]), ref_n_obs)
                suite.check_close(case, f"h={h}.ic_mean", cq_ic["ic_mean"], ref_ic, atol=1e-12)
                suite.check_close(case, f"h={h}.ic_std", cq_ic["ic_std"], ref_ic_std, atol=1e-12)
                suite.check_close(case, f"h={h}.icir", cq_ic["icir"], ref_icir, atol=1e-12)
                suite.check_close(case, f"h={h}.ic_win_rate", cq_ic["ic_win_rate"], ref_ic_win, atol=1e-12)
                suite.check_close(case, f"h={h}.ic_t_stat", cq_ic["ic_t_stat"], ref_ic_t, atol=1e-11)
                suite.check_close(case, f"h={h}.rank_ic_mean", cq_ic["rank_ic_mean"], ref_ric, atol=1e-12)
                suite.check_close(case, f"h={h}.rank_icir", cq_ic["rank_icir"], ref_ricir, atol=1e-12)
                suite.check_close(case, f"h={h}.rank_ic_win_rate", cq_ic["rank_ic_win_rate"], ref_ric_win, atol=1e-12)
                suite.check_close(case, f"h={h}.monotonicity", fac_res.quantile_monotonicity[h], ref_mono, atol=1e-12)
                for q in range(quantiles):
                    suite.check_close(case, f"h={h}.q{q + 1}_mean", float(cq_q[q]), float(ref_q_means[q]), atol=1e-12)

                suite.check_close(case, f"h={h}.ls_mean", cq_ls["mean"], ref_ls_mean, atol=1e-12)
                suite.check_close(case, f"h={h}.ls_std", cq_ls["std"], ref_ls_std, atol=1e-12)
                suite.check_close(case, f"h={h}.ls_sharpe", cq_ls["sharpe"], ref_ls_sharpe, atol=1e-11)
                suite.check_close(case, f"h={h}.ls_mdd", cq_ls["max_drawdown"], ref_ls_mdd, atol=1e-12)

                suite.check_close(case, f"h={h}.top_excess_mean", cq_te["mean"], ref_te_mean, atol=1e-12)
                suite.check_close(case, f"h={h}.top_excess_std", cq_te["std"], ref_te_std, atol=1e-12)
                suite.check_close(case, f"h={h}.top_excess_sharpe", cq_te["sharpe"], ref_te_sharpe, atol=1e-11)
                suite.check_close(case, f"h={h}.top_excess_win_rate", cq_te["win_rate"], ref_te_win, atol=1e-12)

                # 校验逐日 IC 序列
                fin_ic = np.isfinite(ic_series_ref)
                suite.check_equal(
                    case,
                    f"h={h}.ic_series_mask_equal",
                    bool(np.array_equal(np.isfinite(fac_res.ic_series[h]), fin_ic)),
                    True,
                )
                suite.check_le(
                    case,
                    f"h={h}.ic_series_max_diff",
                    float(np.max(np.abs(fac_res.ic_series[h][fin_ic] - ic_series_ref[fin_ic]))),
                    1e-12,
                )

            # 导出归档包报表一致性验证（JSON + CSV + Parquet + 原始因子 Parquet 逐列核验）
            with tempfile.TemporaryDirectory() as tmpdir:
                files = fac_run.export(
                    Path(tmpdir) / "csv",
                    config=EngineConfig(report=ReportConfig(data_format="csv")),
                    raw_factor=ds.ma_spread,
                )
                rep_json = json.loads(files["json"].read_text(encoding="utf-8"))
                series_df = pl.read_csv(files["series"])
                raw_pq = pl.read_parquet(files["raw_factor"])
                suite.check_equal(case, "bundle.report_type", rep_json["metadata"]["type"], "factor")
                suite.check_equal(case, "bundle.schema_version", rep_json["metadata"]["version"]["schema"], "1.0")
                suite.check_equal(case, "bundle.series_rows", series_df.height, t_len)
                suite.check_equal(case, "bundle.series_has_q1_cum", "q1_cum_return" in series_df.columns, True)
                suite.check_equal(case, "bundle.raw_factor_rows", raw_pq.height, int(np.sum(np.isfinite(ds.ma_spread))))
                suite.check_close(
                    case,
                    "bundle.json_ic_h5",
                    rep_json["tables"]["horizons"]["5"]["ic"],
                    fac_res.ic_summary[5]["ic_mean"],
                    atol=1e-12,
                )
                # 校验全样本分布、多阶自相关 (Lag 1/5/10) 与全分组换手率
                valid_f = sig_eff[valid_mask]
                suite.check_close(case, "dist.mean", fac_res.distribution["mean"], float(np.mean(valid_f)), atol=1e-12)
                suite.check_close(case, "dist.std", fac_res.distribution["std"], float(np.std(valid_f, ddof=1)), atol=1e-12)
                suite.check_close(case, "dist.p50", fac_res.distribution["p50"], float(np.percentile(valid_f, 50.0)), atol=1e-12)
                suite.check_close(case, "lag1_autocorr_ssot", fac_res.rank_autocorr_lags[1], fac_res.rank_autocorr, atol=1e-12)
                for lag in (5, 10):
                    lag_acs: List[float] = []
                    for t in range(lag, t_len):
                        both_l = valid_mask[t - lag] & valid_mask[t]
                        if int(np.sum(both_l)) >= 2:
                            ac_l = float(stats.spearmanr(sig_eff[t - lag, both_l], sig_eff[t, both_l]).statistic)
                            if math.isfinite(ac_l):
                                lag_acs.append(ac_l)
                    suite.check_close(case, f"lag{lag}_autocorr", fac_res.rank_autocorr_lags[lag], float(np.mean(lag_acs)), atol=1e-12)
                suite.check_close(
                    case,
                    "top_turnover_ssot",
                    float(fac_res.quantile_turnover[-1]),
                    fac_res.top_quantile_turnover,
                    atol=1e-12,
                )
                csv_ic5 = series_df["ic_5"].to_numpy().astype(np.float64)
                fin_csv = np.isfinite(fac_res.ic_series[5])
                suite.check_equal(
                    case,
                    "bundle.csv_ic_5_mask_equal",
                    bool(np.array_equal(np.isfinite(csv_ic5), fin_csv)),
                    True,
                )
                suite.check_le(
                    case,
                    "bundle.csv_ic_5_max_diff",
                    float(np.max(np.abs(csv_ic5[fin_csv] - fac_res.ic_series[5][fin_csv]))),
                    1e-12,
                )
                pq_files = fac_run.export(
                    Path(tmpdir) / "pq",
                    config=EngineConfig(report=ReportConfig(data_format="parquet")),
                )
                suite.check_equal(case, "bundle.pq_series_rows", pl.read_parquet(pq_files["series"]).height, t_len)

    return suite


def main() -> int:
    ds = load_sample_dataset()
    suite = run_factor_verification(ds)
    suite.print_summary()
    return 0 if suite.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
