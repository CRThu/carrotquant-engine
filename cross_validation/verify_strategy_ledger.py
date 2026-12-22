"""
策略回测 vs 独立纯 Python 逐日撮合账本交叉验证 (cross_validation/verify_strategy_ledger.py)

零 cq.engine 内核依赖的纯 Python/NumPy 逐日账本独立实现：
- 完整独立实现：T+1 解冻、除权扩股、除权停牌估值折算、量比截断、
  卖出费用不透支现金、双边等率手续费/滑点、独立 FIFO 队列已实现/未实现盈亏配对。
覆盖条件：
1. matching_mode="open"  + 交易约束（原始价 + adj_factors + T+1 + 涨跌停）
2. matching_mode="close" + 交易约束（含首步 initial_cash 前接回撤口径）
3. 专项压力场景：日频调仓 (rebalance_every=1) + 高资金/严苛量比上限，显式断言 T+1 锁仓与量比截断实际触发 > 0
4. 事件循环轨 backtest_strategy vs 向量化轨 backtest_weights（净值/现金/笔数双轨核验）
5. 独立 FIFO 指标、全量绩效指标、沪深 300 基准归因与归档 CSV/JSON 数值一致性核验。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from cq.engine import (
    BacktestConfig,
    BarContext,
    EngineConfig,
    Panel,
    ReportConfig,
    backtest,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import SampleDataset, VerificationSuite, independent_top_k_weights, load_sample_dataset
else:
    from .common import SampleDataset, VerificationSuite, independent_top_k_weights, load_sample_dataset


def _simulate_pure_python_ledger(
    weights: np.ndarray,
    ds: SampleDataset,
    *,
    matching_mode: Literal["open", "close"],
    initial_cash: float = 1_000_000.0,
    comm_rate: float = 0.0003,
    slip: float = 0.0005,
    max_vol_ratio: float = 0.1,
    enable_t1: bool = True,
) -> Dict[str, object]:
    """零 cq.engine/Numba 依赖的纯 Python 逐日撮合账本 + 独立 FIFO 队列"""
    open_ = ds.raw_open
    close = ds.raw_close
    volume = ds.volume
    adj_factors = ds.adj_factors
    can_buy = ds.ind_can_buy
    can_sell = ds.ind_can_sell
    t_len, n_sym = close.shape

    # 停牌日原始价按 ffill(adj_close) / adj_factors 折算（对齐除权停牌估值契约）
    ffill_adj_close = np.full_like(ds.adj_close, np.nan)
    for j in range(n_sym):
        last = np.nan
        for t in range(t_len):
            if np.isfinite(ds.adj_close[t, j]) and ds.adj_close[t, j] > 0.0:
                last = ds.adj_close[t, j]
            ffill_adj_close[t, j] = last
    ffill_close = np.where(
        np.isfinite(ffill_adj_close) & np.isfinite(adj_factors) & (adj_factors > 0.0),
        ffill_adj_close / np.where(adj_factors > 0.0, adj_factors, 1.0),
        np.nan,
    )

    tz_sh = ZoneInfo("Asia/Shanghai")
    day_keys = [
        (
            dt.year * 10000 + dt.month * 100 + dt.day
            if (dt := datetime.fromtimestamp(int(ts) / 1000.0, tz=timezone.utc).astimezone(tz_sh))
            else 0
        )
        for ts in ds.dates
    ]

    cash = initial_cash
    shares = np.zeros(n_sym, dtype=np.float64)
    locked_shares = np.zeros(n_sym, dtype=np.float64)
    locked_day = np.full(n_sym, -1, dtype=np.int64)

    # 独立 FIFO 队列：每个元素为 [adj_shares, adj_entry_price, rem_buy_fee, entry_step]
    fifo_queues: List[Deque[List[float]]] = [deque() for _ in range(n_sym)]
    rt_pnls: List[float] = []
    rt_rets: List[float] = []
    rt_holds: List[int] = []

    sim_equity = np.zeros(t_len, dtype=np.float64)
    sim_cash = np.zeros(t_len, dtype=np.float64)
    sim_cum_fees = np.zeros(t_len, dtype=np.float64)
    n_trades = 0
    non_dust_trades = 0
    total_fees = 0.0
    t1_blocked_count = 0
    vol_capped_count = 0

    for t in range(t_len):
        cur_day = day_keys[t]

        # T+1 解冻
        if enable_t1:
            for j in range(n_sym):
                if locked_shares[j] > 0.0 and locked_day[j] < cur_day:
                    locked_shares[j] = 0.0
                    locked_day[j] = -1

        # 开盘前除权扩股
        if t > 0:
            for j in range(n_sym):
                if shares[j] > 0.0:
                    f_prev = adj_factors[t - 1, j]
                    f_curr = adj_factors[t, j]
                    if np.isfinite(f_prev) and f_prev > 0.0 and np.isfinite(f_curr) and f_curr > 0.0:
                        ratio = f_curr / f_prev
                        if abs(ratio - 1.0) > 1e-12:
                            shares[j] *= ratio
                            if locked_shares[j] > 0.0:
                                locked_shares[j] *= ratio

        if matching_mode == "open":
            w_row = weights[t - 1] if t > 0 else None
            exec_px_arr = open_[t]
        else:
            w_row = weights[t]
            exec_px_arr = close[t]

        if w_row is not None and np.any(np.isfinite(w_row)):
            exec_eq = cash
            for j in range(n_sym):
                if shares[j] > 0.0:
                    px_cur = exec_px_arr[j]
                    if np.isfinite(px_cur) and px_cur > 0.0:
                        px = px_cur
                    elif matching_mode == "open" and t > 0:
                        px = ffill_close[t - 1, j]
                        f_prev, f_curr = adj_factors[t - 1, j], adj_factors[t, j]
                        if np.isfinite(f_prev) and f_prev > 0.0 and np.isfinite(f_curr) and f_curr > 0.0:
                            px *= f_prev / f_curr
                    else:
                        px = ffill_close[t, j]
                    if np.isfinite(px) and px > 0.0:
                        exec_eq += shares[j] * px

            buy_orders = []
            for j in range(n_sym):
                w = w_row[j]
                if not np.isfinite(w):
                    continue
                px_ref = exec_px_arr[j]
                if not (np.isfinite(px_ref) and px_ref > 0.0):
                    continue
                target_val = exec_eq * w
                cur_val = shares[j] * px_ref
                diff_val = target_val - cur_val

                if (w == 0.0 or diff_val < 0.0) and shares[j] > 0.0:
                    if not can_sell[t, j]:
                        continue
                    sellable = max(0.0, shares[j] - (locked_shares[j] if enable_t1 else 0.0))
                    if enable_t1 and locked_shares[j] > 0.0:
                        want_qty = shares[j] if w == 0.0 else (-diff_val) / px_ref
                        if want_qty > sellable + 1e-9:
                            t1_blocked_count += 1
                    if sellable <= 0.0:
                        continue

                    req_qty = sellable if w == 0.0 else min(sellable, (-diff_val) / px_ref)
                    qty = req_qty
                    # 量比截断（对齐 kernel.py 顺序）
                    if np.isfinite(volume[t, j]) and volume[t, j] > 0.0:
                        vol_cap = volume[t, j] * max_vol_ratio
                        if qty > vol_cap:
                            qty = vol_cap
                            vol_capped_count += 1
                    else:
                        qty = 0.0

                    if qty <= 0.0:
                        continue

                    exec_px = px_ref * (1.0 - slip)
                    notional = qty * exec_px
                    fee = notional * comm_rate
                    if fee > cash + notional:
                        fee = cash + notional
                    shares[j] -= qty
                    if shares[j] < 1e-9:
                        shares[j] = 0.0
                    cash += notional - fee
                    n_trades += 1
                    if notional > 1e-6:
                        non_dust_trades += 1
                    total_fees += fee

                    # 独立 FIFO 配对（按 adj_factor 归一化，单笔卖出跨多批次时聚合为 1 笔闭环回合）
                    f_now = adj_factors[t, j] if (np.isfinite(adj_factors[t, j]) and adj_factors[t, j] > 0.0) else 1.0
                    rem_sell_adj = qty / f_now
                    sell_adj_px = exec_px * f_now
                    orig_sell_adj = rem_sell_adj
                    q = fifo_queues[j]
                    matched_total = 0.0
                    buy_notional_sum = 0.0
                    buy_fee_sum = 0.0
                    weighted_entry_step = 0.0
                    while rem_sell_adj > 1e-12 and q:
                        lot = q[0]
                        matched = min(rem_sell_adj, lot[0])
                        buy_fee_part = lot[2] * (matched / lot[0])
                        matched_total += matched
                        buy_notional_sum += matched * lot[1]
                        buy_fee_sum += buy_fee_part
                        weighted_entry_step += matched * lot[3]
                        lot[0] -= matched
                        lot[2] -= buy_fee_part
                        rem_sell_adj -= matched
                        if lot[0] <= 1e-12:
                            q.popleft()
                    if matched_total > 1e-12:
                        sell_fee_part = fee * (matched_total / orig_sell_adj)
                        pnl = matched_total * sell_adj_px - buy_notional_sum - buy_fee_sum - sell_fee_part
                        cost_basis = buy_notional_sum + buy_fee_sum
                        rt_pnls.append(pnl)
                        rt_rets.append(pnl / cost_basis if cost_basis > 0.0 else 0.0)
                        rt_holds.append(t - int(round(weighted_entry_step / matched_total)))
                elif diff_val > 0.0:
                    buy_orders.append((j, diff_val))

            for j, diff_val in buy_orders:
                if not can_buy[t, j] or cash <= 0.0:
                    continue
                px_ref = exec_px_arr[j]
                if not (np.isfinite(px_ref) and px_ref > 0.0):
                    continue
                if not (np.isfinite(volume[t, j]) and volume[t, j] > 0.0):
                    continue
                exec_px = px_ref * (1.0 + slip)
                qty = diff_val / px_ref
                vol_cap = volume[t, j] * max_vol_ratio
                if qty > vol_cap:
                    qty = vol_cap
                    vol_capped_count += 1
                if qty <= 0.0:
                    continue
                max_aff = cash / (exec_px * (1.0 + comm_rate))
                if qty > max_aff:
                    qty = max_aff
                if qty <= 0.0:
                    continue
                notional = qty * exec_px
                fee = notional * comm_rate
                if notional + fee > cash + 1e-9:
                    qty = max_aff * (1.0 - 1e-12)
                    if qty <= 0.0:
                        continue
                    notional = qty * exec_px
                    fee = notional * comm_rate
                cash -= notional + fee
                if -1e-9 < cash < 0.0:
                    cash = 0.0
                shares[j] += qty
                if enable_t1:
                    locked_shares[j] += qty
                    locked_day[j] = cur_day
                n_trades += 1
                if notional > 1e-6:
                    non_dust_trades += 1
                total_fees += fee

                f_now = adj_factors[t, j] if (np.isfinite(adj_factors[t, j]) and adj_factors[t, j] > 0.0) else 1.0
                fifo_queues[j].append([qty / f_now, exec_px * f_now, fee, float(t)])

        eq = cash
        for j in range(n_sym):
            if shares[j] > 0.0:
                px = ffill_close[t, j]
                if np.isfinite(px) and px > 0.0:
                    eq += shares[j] * px
        sim_equity[t] = eq
        sim_cash[t] = cash
        sim_cum_fees[t] = total_fees

    # 独立计算期末未平仓浮盈（绝不从 total_realized_pnl 反减，彻底杜绝同义反复）
    ref_unrealized_pnl = 0.0
    for j in range(n_sym):
        last_adj_px = ffill_adj_close[-1, j]
        for lot in fifo_queues[j]:
            if np.isfinite(last_adj_px) and last_adj_px > 0.0:
                ref_unrealized_pnl += lot[0] * (last_adj_px - lot[1]) - lot[2]

    return {
        "equity": sim_equity,
        "cash": sim_cash,
        "cum_fees": sim_cum_fees,
        "n_trades": n_trades,
        "non_dust_trades": non_dust_trades,
        "total_fees": total_fees,
        "rt_pnls": np.asarray(rt_pnls, dtype=np.float64),
        "rt_rets": np.asarray(rt_rets, dtype=np.float64),
        "rt_holds": np.asarray(rt_holds, dtype=np.float64),
        "realized_pnl": float(np.sum(rt_pnls)) if rt_pnls else 0.0,
        "unrealized_pnl": float(ref_unrealized_pnl),
        "t1_blocked_count": t1_blocked_count,
        "vol_capped_count": vol_capped_count,
    }


def _independent_benchmark_metrics(
    equity: np.ndarray,
    benchmark: np.ndarray,
    ann_factor: float = 252.0,
    rf: float = 0.02,
) -> Dict[str, float]:
    """独立复算沪深 300 基准归因指标"""
    valid = np.isfinite(benchmark) & (benchmark > 0.0)
    b = benchmark[valid]
    e = equity[valid]
    b_total = float(b[-1] / b[0] - 1.0)
    n_p = max(b.size - 1, 1)
    b_ann = float((1.0 + b_total) ** (ann_factor / n_p) - 1.0)
    s_ret = np.diff(e) / e[:-1]
    b_ret = np.diff(b) / b[:-1]
    ex_ret = s_ret - b_ret

    var_b = float(np.var(b_ret, ddof=1))
    cov_sb = float(np.cov(s_ret, b_ret, ddof=1)[0, 1])
    beta = cov_sb / var_b if var_b > 0.0 else 0.0
    rf_step = rf / ann_factor
    alpha = float((np.mean(s_ret - rf_step) - beta * np.mean(b_ret - rf_step)) * ann_factor)
    te = float(np.std(ex_ret, ddof=1) * math.sqrt(ann_factor))
    ir = float((np.mean(ex_ret) * ann_factor) / te) if te > 0.0 else 0.0
    return {
        "benchmark_return": b_total,
        "benchmark_annualized_return": b_ann,
        "excess_return": float((e[-1] / e[0] - 1.0) - b_total),
        "alpha": alpha,
        "beta": beta,
        "tracking_error": te,
        "information_ratio": ir,
    }


def run_strategy_ledger_verification(ds: SampleDataset) -> VerificationSuite:
    suite = VerificationSuite(name="verify_strategy_ledger (Pure-Python Ledger + FIFO + EventLoop)")
    panel = ds.panel_tradable
    pos_factor = np.where(np.isfinite(ds.ma_spread) & (ds.ma_spread > 0.0), ds.ma_spread, np.nan)
    weights_w5 = independent_top_k_weights(pos_factor, k=10, rebalance_every=5)

    for mode in ("open", "close"):
        case = f"mode={mode}, A-share full rules (rebal=5)"
        bt_cfg = BacktestConfig(
            initial_cash=1_000_000.0,
            matching_mode=mode,
            commission_rate=0.0003,
            slippage=0.0005,
            max_volume_ratio=0.1,
            enable_t1=True,
            freq="1d",
            tz="Asia/Shanghai",
        )
        cfg = EngineConfig(backtest=bt_cfg, report=ReportConfig(risk_free_rate=0.02))
        bt_run = backtest.weights(weights_w5, panel, config=cfg)
        bt_res = bt_run.result
        bt_m = bt_run.analyze(config=cfg)
        ref = _simulate_pure_python_ledger(weights_w5, ds, matching_mode=mode)

        ref_eq = ref["equity"]
        ref_cash = ref["cash"]
        max_eq_rel = float(np.max(np.abs(bt_res.equity_curve - ref_eq) / np.maximum(np.abs(ref_eq), 1.0)))
        max_cash_abs = float(np.max(np.abs(bt_res.cash_curve - ref_cash)))

        dust_df = bt_res.trades.filter(pl.col("value") <= 1e-6)
        dust_notional = float(dust_df["value"].sum()) if dust_df.height > 0 else 0.0
        cq_non_dust = int(bt_res.trades.height - dust_df.height)
        suite.check_ge(case, "n_trades_non_trivial", int(ref["non_dust_trades"]), 1500)
        suite.check_le(case, "dust_trades_total_notional", dust_notional, 1e-6)
        suite.check_equal(case, "n_trades_non_dust", cq_non_dust, int(ref["non_dust_trades"]))
        suite.check_close(case, "total_fees", bt_m.total_fees, float(ref["total_fees"]), atol=1e-6)
        suite.check_close(case, "final_equity", bt_m.final_equity, float(ref_eq[-1]), atol=1e-6)
        suite.check_le(case, "equity_curve_max_rel_diff", max_eq_rel, 1e-12)
        suite.check_le(case, "cash_curve_max_abs_diff", max_cash_abs, 1e-6)

        # 独立 FIFO 盈亏与回合指标交叉核验（彻底取代同义反复恒等式）
        rt_pnls = ref["rt_pnls"]
        rt_rets = ref["rt_rets"]
        rt_holds = ref["rt_holds"]
        wins_m = rt_pnls > 0.0
        losses_m = rt_pnls < 0.0
        ref_pf = float(np.sum(rt_pnls[wins_m]) / np.abs(np.sum(rt_pnls[losses_m])))
        ref_payoff = float(np.mean(rt_rets[wins_m]) / np.abs(np.mean(rt_rets[losses_m])))

        suite.check_equal(case, "fifo.n_closed_trades", bt_m.n_closed_trades, int(rt_pnls.size))
        suite.check_close(case, "fifo.total_realized_pnl", bt_m.total_realized_pnl, float(ref["realized_pnl"]), atol=1e-4)
        suite.check_close(case, "fifo.unrealized_pnl", bt_m.unrealized_pnl, float(ref["unrealized_pnl"]), atol=1e-4)
        suite.check_close(case, "fifo.win_rate", bt_m.win_rate, float(np.mean(wins_m)), atol=1e-12)
        suite.check_close(case, "fifo.profit_factor", bt_m.profit_factor, ref_pf, atol=1e-9)
        suite.check_close(case, "fifo.payoff_ratio", bt_m.payoff_ratio, ref_payoff, atol=1e-9)
        suite.check_close(case, "fifo.avg_holding_steps", bt_m.avg_holding_steps, float(np.mean(rt_holds)), atol=1e-12)

        # 独立组合绩效指标（含 mode='close' 首步 initial_cash 前接回撤）
        total_ret = float(ref_eq[-1] / bt_cfg.initial_cash - 1.0)
        ann_ret = float((1.0 + total_ret) ** (252.0 / (ref_eq.size - 1)) - 1.0)
        daily_ret = np.diff(ref_eq) / ref_eq[:-1]
        ann_vol = float(np.std(daily_ret, ddof=1) * math.sqrt(252.0))
        excess_r = daily_ret - 0.02 / 252.0
        ind_sharpe = float((np.mean(excess_r) / np.std(daily_ret, ddof=1)) * math.sqrt(252.0))
        downside = np.minimum(excess_r, 0.0)
        down_dev = float(np.sqrt(np.mean(downside * downside)))
        ind_sortino = float((np.mean(excess_r) / down_dev) * math.sqrt(252.0))
        eq_for_mdd = (
            np.concatenate(([bt_cfg.initial_cash], ref_eq))
            if (mode == "close" and ref_eq[0] < bt_cfg.initial_cash)
            else ref_eq
        )
        ind_mdd = float(np.min(eq_for_mdd / np.maximum.accumulate(eq_for_mdd) - 1.0))
        ind_calmar = float(ann_ret / abs(ind_mdd))

        suite.check_close(case, "annualized_return", bt_m.annualized_return, ann_ret, atol=1e-12)
        suite.check_close(case, "annualized_volatility", bt_m.annualized_volatility, ann_vol, atol=1e-12)
        suite.check_close(case, "sharpe_ratio", bt_m.sharpe_ratio, ind_sharpe, atol=1e-12)
        suite.check_close(case, "sortino_ratio", bt_m.sortino_ratio, ind_sortino, atol=1e-12)
        suite.check_close(case, "max_drawdown", bt_m.max_drawdown, ind_mdd, atol=1e-12)
        suite.check_close(case, "calmar_ratio", bt_m.calmar_ratio, ind_calmar, atol=1e-11)

        # 沪深 300 基准归因交叉核验
        bm_ref = _independent_benchmark_metrics(ref_eq, ds.benchmark, ann_factor=252.0, rf=0.02)
        assert bt_m.benchmark_metrics is not None
        for k in (
            "benchmark_return",
            "benchmark_annualized_return",
            "excess_return",
            "alpha",
            "beta",
            "tracking_error",
            "information_ratio",
        ):
            suite.check_close(case, f"benchmark.{k}", bt_m.benchmark_metrics[k], bm_ref[k], atol=1e-11)

        # 双轨一致性验证：backtest_strategy 事件循环轨 vs backtest_weights 向量化轨
        def _strategy_fn(ctx: BarContext) -> None:
            w_row = weights_w5[ctx.step]
            if np.any(np.isfinite(w_row)):
                ctx.order_target_weights(w_row)

        strat_res = backtest.strategy(_strategy_fn, panel, config=cfg).result
        strat_eq_rel = float(
            np.max(np.abs(strat_res.equity_curve - bt_res.equity_curve) / np.maximum(np.abs(bt_res.equity_curve), 1.0))
        )
        strat_cash_abs = float(np.max(np.abs(strat_res.cash_curve - bt_res.cash_curve)))
        suite.check_equal(case, "event_loop_vs_weights.n_trades", strat_res.trades.height, bt_res.trades.height)
        suite.check_le(case, "event_loop_vs_weights.equity_max_rel_diff", strat_eq_rel, 1e-12)
        suite.check_le(case, "event_loop_vs_weights.cash_max_abs_diff", strat_cash_abs, 1e-6)

        # 导出报表一致性验证（JSON + CSV + Parquet + positions 持仓明细 + 新增绩效字段核验）
        with tempfile.TemporaryDirectory() as tmpdir:
            files = bt_run.export(
                Path(tmpdir) / "csv", config=EngineConfig(report=ReportConfig(data_format="csv"))
            )
            rep_json = json.loads(files["json"].read_text(encoding="utf-8"))
            eq_df = pl.read_csv(files["equity"])
            tr_df = pl.read_csv(files["trades"])
            rt_df = pl.read_csv(files["round_trips"])
            pos_df = pl.read_csv(files["positions"])

            suite.check_equal(case, "bundle.report_type", rep_json["metadata"]["type"], "backtest")
            suite.check_equal(case, "bundle.schema_version", rep_json["metadata"]["version"]["schema"], "1.0")
            suite.check_equal(case, "bundle.equity_rows", eq_df.height, panel.n_steps)
            suite.check_equal(case, "bundle.trades_rows", tr_df.height, bt_m.n_trades)
            suite.check_equal(case, "bundle.round_trips_rows", rt_df.height, bt_m.n_closed_trades)
            suite.check_equal(
                case,
                "bundle.positions_rows_match_holding_sum",
                pos_df.height,
                int(np.sum(bt_res.holding_counts)),
            )
            suite.check_le(
                case,
                "bundle.csv_equity_max_diff",
                float(np.max(np.abs(eq_df["equity"].to_numpy() - ref_eq))),
                1e-6,
            )
            # 独立校验 cum_fees 与 gross_nav 逐日精度
            ref_cum_fees = ref["cum_fees"]
            ref_gross_nav = (ref_eq + ref_cum_fees) / cfg.initial_cash
            suite.check_le(
                case,
                "bundle.csv_cum_fees_max_diff",
                float(np.max(np.abs(eq_df["cum_fees"].to_numpy() - ref_cum_fees))),
                1e-6,
            )
            suite.check_le(
                case,
                "bundle.csv_gross_nav_max_diff",
                float(np.max(np.abs(eq_df["gross_nav"].to_numpy() - ref_gross_nav))),
                1e-12,
            )
            # 独立校验 trades.adj_factor 逐笔与面板一致
            tr_steps = tr_df["step"].to_numpy()
            sym_to_i = {s: idx for idx, s in enumerate(panel.symbols)}
            tr_sidx = np.array([sym_to_i[s] for s in tr_df["symbol"].to_list()], dtype=np.int32)
            ref_tr_af = panel.adj_factors[tr_steps, tr_sidx]
            suite.check_le(
                case,
                "bundle.trades_adj_factor_max_diff",
                float(np.max(np.abs(tr_df["adj_factor"].to_numpy() - ref_tr_af))),
                1e-12,
            )
            # 独立校验 round_trips 逐回合 MAE / MFE / mfe_efficiency
            ref_rt_mae = np.full(rt_df.height, np.nan, dtype=np.float64)
            ref_rt_mfe = np.full(rt_df.height, np.nan, dtype=np.float64)
            ref_rt_eff = np.full(rt_df.height, np.nan, dtype=np.float64)
            rt_syms = rt_df["symbol"].to_list()
            rt_e_steps = rt_df["entry_step"].to_numpy()
            rt_x_steps = rt_df["exit_step"].to_numpy()
            rt_ep_arr = rt_df["entry_price"].to_numpy()
            rt_xp_arr = rt_df["exit_price"].to_numpy()
            for r_i in range(rt_df.height):
                si_r = sym_to_i[rt_syms[r_i]]
                es_r = int(rt_e_steps[r_i])
                xs_r = int(rt_x_steps[r_i])
                ep_r = float(rt_ep_arr[r_i])
                xp_r = float(rt_xp_arr[r_i])
                max_h = max(ep_r, xp_r)
                min_l = min(ep_r, xp_r)
                if es_r < xs_r:
                    lo_r, hi_r = (es_r, xs_r) if mode == "open" else (es_r + 1, xs_r + 1)
                    if lo_r < hi_r:
                        sh_r = ds.adj_high[lo_r:hi_r, si_r]
                        sl_r = ds.adj_low[lo_r:hi_r, si_r]
                        fh_r = sh_r[np.isfinite(sh_r)]
                        fl_r = sl_r[np.isfinite(sl_r) & (sl_r > 0.0)]
                        if fh_r.size > 0:
                            max_h = max(max_h, float(np.max(fh_r)))
                        if fl_r.size > 0:
                            min_l = min(min_l, float(np.min(fl_r)))
                gain_r = max_h - ep_r
                ref_rt_mfe[r_i] = gain_r / ep_r
                ref_rt_mae[r_i] = (min_l - ep_r) / ep_r
                if gain_r > 1e-12:
                    ref_rt_eff[r_i] = (xp_r - ep_r) / gain_r
            suite.check_le(
                case,
                "bundle.rt_mae_max_diff",
                float(np.nanmax(np.abs(rt_df["mae"].to_numpy() - ref_rt_mae))),
                1e-12,
            )
            suite.check_le(
                case,
                "bundle.rt_mfe_max_diff",
                float(np.nanmax(np.abs(rt_df["mfe"].to_numpy() - ref_rt_mfe))),
                1e-12,
            )
            eff_mask = np.isfinite(ref_rt_eff)
            suite.check_equal(
                case,
                "bundle.rt_mfe_eff_finite_match",
                bool(np.array_equal(np.isfinite(rt_df["mfe_efficiency"].to_numpy()), eff_mask)),
                True,
            )
            suite.check_le(
                case,
                "bundle.rt_mfe_eff_max_diff",
                float(np.max(np.abs(rt_df["mfe_efficiency"].to_numpy()[eff_mask] - ref_rt_eff[eff_mask]))),
                1e-12,
            )
            suite.check_close(
                case,
                "bundle.csv_rt_pnl_sum",
                float(rt_df["pnl"].sum()),
                float(ref["realized_pnl"]),
                atol=1e-4,
            )
            # Top-5 最大回撤首位深度严格等于全局最大回撤
            if bt_m.top_drawdowns:
                suite.check_close(
                    case,
                    "top_drawdowns.rank1_eq_mdd",
                    float(bt_m.top_drawdowns[0]["depth"]),
                    bt_m.max_drawdown,
                    atol=1e-12,
                )
            pq_files = bt_run.export(
                Path(tmpdir) / "pq", config=EngineConfig(report=ReportConfig(data_format="parquet"))
            )
            suite.check_equal(case, "bundle.pq_positions_rows", pl.read_parquet(pq_files["positions"]).height, pos_df.height)

    # 专项压力场景 1：日频调仓 (rebalance_every=1) + 高资金 + 严苛量比上限 -> 显式触发量比截断
    case_vol = "mode=open, volume-cap stress (rebal=1, max_vol=0.001)"
    weights_d1 = independent_top_k_weights(pos_factor, k=10, rebalance_every=1)
    cfg_vol = EngineConfig(
        backtest=BacktestConfig(
            initial_cash=50_000_000.0,
            matching_mode="open",
            commission_rate=0.0003,
            slippage=0.0005,
            max_volume_ratio=0.001,
            enable_t1=True,
            freq="1d",
            tz="Asia/Shanghai",
        ),
        report=ReportConfig(risk_free_rate=0.02),
    )
    st_run = backtest.weights(weights_d1, panel, config=cfg_vol)
    st_res = st_run.result
    st_m = st_run.analyze(config=cfg_vol)
    ref_st = _simulate_pure_python_ledger(
        weights_d1,
        ds,
        matching_mode="open",
        initial_cash=50_000_000.0,
        max_vol_ratio=0.001,
        enable_t1=True,
    )
    ref_st_eq = ref_st["equity"]
    st_rel = float(np.max(np.abs(st_res.equity_curve - ref_st_eq) / np.maximum(np.abs(ref_st_eq), 1.0)))

    st_dust = st_res.trades.filter(pl.col("value") <= 1e-6)
    st_dust_notional = float(st_dust["value"].sum()) if st_dust.height > 0 else 0.0
    st_non_dust = int(st_res.trades.height - st_dust.height)
    suite.check_ge(case_vol, "vol_capped_triggered", int(ref_st["vol_capped_count"]), 50)
    suite.check_le(case_vol, "dust_trades_total_notional", st_dust_notional, 1e-6)
    suite.check_equal(case_vol, "n_trades_non_dust", st_non_dust, int(ref_st["non_dust_trades"]))
    suite.check_close(case_vol, "total_fees", st_m.total_fees, float(ref_st["total_fees"]), atol=1e-4)
    suite.check_le(case_vol, "equity_curve_max_rel_diff", st_rel, 1e-12)
    suite.check_close(case_vol, "fifo.total_realized_pnl", st_m.total_realized_pnl, float(ref_st["realized_pnl"]), atol=1e-3)
    suite.check_close(case_vol, "fifo.unrealized_pnl", st_m.unrealized_pnl, float(ref_st["unrealized_pnl"]), atol=1e-3)

    # 专项压力场景 2：同日多 Bar（上午/下午双 Bar）真实行情 -> 显式高频触发 T+1 当日卖出锁仓
    case_t1 = "mode=close, intraday same-day T+1 lock stress"
    n_days_t1 = 120
    # 每天拆成同一自然日 (Asia/Shanghai) 的 2 根 bar（-4h 与 0h，同属当日）
    dates_2bar = np.empty(n_days_t1 * 2, dtype=np.int64)
    dates_2bar[0::2] = ds.dates[:n_days_t1] - 4 * 3600 * 1000
    dates_2bar[1::2] = ds.dates[:n_days_t1]

    def _dup2(arr: np.ndarray) -> np.ndarray:
        return np.repeat(arr[:n_days_t1], 2, axis=0)

    # 上午 bar 满仓买入前 5 只，下午同日 bar 立即尝试全部清仓（必然触发 T+1 锁仓）
    w_t1 = np.full((n_days_t1 * 2, panel.n_symbols), np.nan, dtype=np.float64)
    for d_i in range(n_days_t1):
        w_t1[2 * d_i, :] = 0.0
        w_t1[2 * d_i, :5] = 0.2
        w_t1[2 * d_i + 1, :] = 0.0

    ds_t1 = SampleDataset(
        symbols=ds.symbols,
        dates=dates_2bar,
        raw_open=_dup2(ds.raw_open),
        raw_high=_dup2(ds.raw_high),
        raw_low=_dup2(ds.raw_low),
        raw_close=_dup2(ds.raw_close),
        volume=_dup2(ds.volume),
        adj_factors=_dup2(ds.adj_factors),
        adj_open=_dup2(ds.adj_open),
        adj_high=_dup2(ds.adj_high),
        adj_low=_dup2(ds.adj_low),
        adj_close=_dup2(ds.adj_close),
        ind_can_buy=_dup2(ds.ind_can_buy),
        ind_can_sell=_dup2(ds.ind_can_sell),
        benchmark=np.repeat(ds.benchmark[:n_days_t1], 2),
        panel_base=panel,
        panel_tradable=panel,
        ma5=ds.ma5,
        ma20=ds.ma20,
        ma_spread=ds.ma_spread,
        golden_cross=ds.golden_cross,
        death_cross=ds.death_cross,
        mixed_cross=ds.mixed_cross,
    )
    panel_t1 = Panel(
        dates=dates_2bar,
        symbols=ds.symbols,
        open=ds_t1.raw_open,
        high=ds_t1.raw_high,
        low=ds_t1.raw_low,
        close=ds_t1.raw_close,
        volume=ds_t1.volume,
        adj_factors=ds_t1.adj_factors,
        can_buy=ds_t1.ind_can_buy,
        can_sell=ds_t1.ind_can_sell,
    )
    cfg_t1 = EngineConfig(
        backtest=BacktestConfig(
            initial_cash=1_000_000.0,
            matching_mode="close",
            commission_rate=0.0003,
            slippage=0.0005,
            max_volume_ratio=0.1,
            enable_t1=True,
            freq="1d",
            tz="Asia/Shanghai",
        ),
        report=ReportConfig(risk_free_rate=0.02),
    )
    t1_run = backtest.weights(w_t1, panel_t1, config=cfg_t1)
    t1_res = t1_run.result
    t1_m = t1_run.analyze(config=cfg_t1)
    ref_t1 = _simulate_pure_python_ledger(w_t1, ds_t1, matching_mode="close", enable_t1=True)
    ref_t1_eq = ref_t1["equity"]
    t1_rel = float(np.max(np.abs(t1_res.equity_curve - ref_t1_eq) / np.maximum(np.abs(ref_t1_eq), 1.0)))

    suite.check_ge(case_t1, "t1_blocked_triggered", int(ref_t1["t1_blocked_count"]), 50)
    suite.check_equal(case_t1, "n_trades", t1_m.n_trades, int(ref_t1["n_trades"]))
    suite.check_close(case_t1, "final_equity", t1_m.final_equity, float(ref_t1_eq[-1]), atol=1e-6)
    suite.check_le(case_t1, "equity_curve_max_rel_diff", t1_rel, 1e-12)

    return suite


def main() -> int:
    ds = load_sample_dataset()
    suite = run_strategy_ledger_verification(ds)
    suite.print_summary()
    return 0 if suite.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
