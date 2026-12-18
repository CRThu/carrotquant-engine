"""
策略回测 vs Backtrader 第三方框架交叉验证 (cross_validation/verify_strategy_backtrader.py)

完全使用 common.py 独立派生的 adj_* 与 independent_top_k_weights，杜绝循环论证。
覆盖条件（全样本交易日 × 50 只主板 A 股）：
1. matching_mode="open" (cheat_on_open + broker.set_coo(True) + slip_match=True):
   - (1a) 同口径后复权价精确对齐 (lot_size=1)：校验 0 拒单、微单总额上限、有效笔数、总费用、全序列逐日净值误差与相关性
   - (1b) cq.engine【原始价 + adj_factors 除权扩股】vs Backtrader【后复权价】：校验全序列逐日净值误差与相关性
   - (1c) 整手交易场景 (lot_size=100)：零微单过滤，校验绝对精确成交笔数、净值曲线、总费用
2. matching_mode="close" (broker.set_coc(True) + slip_match=True):
   - (2a) 同口径后复权价精确对齐 (lot_size=1)：补齐全序列逐日收盘净值曲线误差与相关性校验
   - (2b) cq.engine【原始价 + adj_factors 除权扩股】vs Backtrader【后复权价】：校验全序列逐日收盘净值误差与相关性
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Literal

import backtrader as bt
import numpy as np
import pandas as pd
import polars as pl

from cq.engine import (
    BacktestConfig,
    MetricsConfig,
    Panel,
    backtest,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import SampleDataset, VerificationSuite, independent_top_k_weights, load_sample_dataset
else:
    from .common import SampleDataset, VerificationSuite, independent_top_k_weights, load_sample_dataset


class AShareCommission(bt.CommInfoBase):
    """A 股单边佣金 0.03% + 卖出印花税 0.05%"""

    params = (
        ("commission", 0.0003),
        ("stamp_duty", 0.0005),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
        ("percabs", True),
    )

    def _getcommission(self, size, price, pseudoexec):
        notional = abs(size) * price
        if size > 0:
            return notional * self.p.commission
        return notional * (self.p.commission + self.p.stamp_duty)


class _OpenAlignedStrategy(bt.Strategy):
    """匹配 cq.engine matching_mode='open'：在 t 日开盘读取 weights[t-1]，按 t 日开盘价先卖后买"""

    params = (
        ("weights", None),
        ("comm_rate", 0.0003),
        ("stamp_rate", 0.0005),
        ("slip", 0.0005),
        ("lot_size", 1),
    )

    def __init__(self):
        self.equity_curve: List[float] = []
        self.n_trades = 0
        self.n_rejected = 0
        self.total_fees = 0.0

    def notify_order(self, order):
        if order.status == order.Completed:
            self.n_trades += 1
            self.total_fees += float(order.executed.comm)
        elif order.status in (order.Margin, order.Rejected, order.Canceled):
            self.n_rejected += 1

    def next_open(self):
        t_prev = len(self) - 1
        w_row = self.p.weights[t_prev]
        if not np.any(np.isfinite(w_row)):
            return

        lot = int(self.p.lot_size)
        cash = float(self.broker.getcash())
        exec_eq = cash
        for d in self.datas:
            pos = float(self.getposition(d).size)
            if pos > 0.0:
                exec_eq += pos * float(d.open[0])

        buys = []
        for j, d in enumerate(self.datas):
            w = float(w_row[j])
            if not math.isfinite(w):
                continue
            px_open = float(d.open[0])
            if px_open <= 0.0 or float(d.volume[0]) <= 0.0:
                continue
            pos = float(self.getposition(d).size)
            diff_val = exec_eq * w - pos * px_open
            if w == 0.0 and pos > 0.0:
                self.sell(data=d, size=pos, exectype=bt.Order.Market)
                cash += pos * px_open * (1.0 - self.p.slip) * (1.0 - self.p.comm_rate - self.p.stamp_rate)
            elif diff_val < -1e-9 and pos > 0.0:
                qty = min(pos, (-diff_val) / px_open)
                if lot > 1:
                    qty = pos if qty >= pos - 1e-9 else math.floor(qty / lot) * lot
                if qty > 1e-12:
                    self.sell(data=d, size=qty, exectype=bt.Order.Market)
                    cash += qty * px_open * (1.0 - self.p.slip) * (1.0 - self.p.comm_rate - self.p.stamp_rate)
            elif diff_val > 1e-9:
                buys.append((d, diff_val, px_open))

        for d, diff_val, px_open in buys:
            exec_px = px_open * (1.0 + self.p.slip)
            qty = diff_val / px_open
            if lot > 1:
                qty = math.floor(qty / lot) * lot
            cost = qty * exec_px * (1.0 + self.p.comm_rate)
            if cost > cash - 1e-9:
                qty = max(0.0, ((cash - 1e-9) / (1.0 + self.p.comm_rate)) / exec_px)
                if lot > 1:
                    qty = math.floor(qty / lot) * lot
                cost = qty * exec_px * (1.0 + self.p.comm_rate)
            if qty > 1e-12:
                self.buy(data=d, size=qty, exectype=bt.Order.Market)
                cash -= cost

    def next(self):
        self.equity_curve.append(float(self.broker.getvalue()))


class _CloseAlignedStrategy(bt.Strategy):
    """
    匹配 cq.engine matching_mode='close'：
    在 t 日收盘 (set_coc=True) 读取 weights[t]，以 Order.Market 按当日收盘价先卖后买。
    利用 Backtrader broker 在进入 t+1 bar 时已完成 t 日 set_coc 成交的特性，
    在 t+1 bar next() 开头用 broker 实盘现金与持仓按 d.close[-1] 精确还原 t 日成交后收盘净值，
    并在最后一 bar 结束后由 broker.getvalue() 补齐末日净值，实现全序列逐日净值对齐。
    """

    params = (
        ("weights", None),
        ("comm_rate", 0.0003),
        ("stamp_rate", 0.0005),
        ("slip", 0.0005),
        ("lot_size", 1),
    )

    def __init__(self):
        self.post_close_equity: List[float] = []
        self.n_trades = 0
        self.n_rejected = 0
        self.total_fees = 0.0

    def notify_order(self, order):
        if order.status == order.Completed:
            self.n_trades += 1
            self.total_fees += float(order.executed.comm)
        elif order.status in (order.Margin, order.Rejected, order.Canceled):
            self.n_rejected += 1

    def next(self):
        t = len(self) - 1
        # 记录上一根 bar (t-1) 在 set_coc(True) 成交完成后的真实收盘净值
        if t > 0:
            prev_eq = float(self.broker.getcash())
            for d in self.datas:
                pos = float(self.getposition(d).size)
                if pos > 0.0:
                    prev_eq += pos * float(d.close[-1])
            self.post_close_equity.append(prev_eq)

        w_row = self.p.weights[t]
        if not np.any(np.isfinite(w_row)):
            return

        lot = int(self.p.lot_size)
        cash = float(self.broker.getcash())
        exec_eq = cash
        for d in self.datas:
            pos = float(self.getposition(d).size)
            if pos > 0.0:
                exec_eq += pos * float(d.close[0])

        buys = []
        for j, d in enumerate(self.datas):
            w = float(w_row[j])
            if not math.isfinite(w):
                continue
            px_close = float(d.close[0])
            if px_close <= 0.0 or float(d.volume[0]) <= 0.0:
                continue
            pos = float(self.getposition(d).size)
            diff_val = exec_eq * w - pos * px_close
            if w == 0.0 and pos > 0.0:
                self.sell(data=d, size=pos, exectype=bt.Order.Market)
                cash += pos * px_close * (1.0 - self.p.slip) * (1.0 - self.p.comm_rate - self.p.stamp_rate)
            elif diff_val < -1e-9 and pos > 0.0:
                qty = min(pos, (-diff_val) / px_close)
                if lot > 1:
                    qty = pos if qty >= pos - 1e-9 else math.floor(qty / lot) * lot
                if qty > 1e-12:
                    self.sell(data=d, size=qty, exectype=bt.Order.Market)
                    cash += qty * px_close * (1.0 - self.p.slip) * (1.0 - self.p.comm_rate - self.p.stamp_rate)
            elif diff_val > 1e-9:
                buys.append((d, diff_val, px_close))

        for d, diff_val, px_close in buys:
            exec_px = px_close * (1.0 + self.p.slip)
            qty = diff_val / px_close
            if lot > 1:
                qty = math.floor(qty / lot) * lot
            cost = qty * exec_px * (1.0 + self.p.comm_rate)
            if cost > cash - 1e-9:
                qty = max(0.0, ((cash - 1e-9) / (1.0 + self.p.comm_rate)) / exec_px)
                if lot > 1:
                    qty = math.floor(qty / lot) * lot
                cost = qty * exec_px * (1.0 + self.p.comm_rate)
            if qty > 1e-12:
                self.buy(data=d, size=qty, exectype=bt.Order.Market)
                cash -= cost


def _build_bt_feeds(ds: SampleDataset) -> List[pd.DataFrame]:
    """完全基于独立计算的 ds.adj_* 构造 Backtrader 行情源（不复用 Panel.adj_*）"""
    dt_index = pd.to_datetime(ds.dates, unit="ms", utc=True).tz_convert("Asia/Shanghai").tz_localize(None)
    feeds: List[pd.DataFrame] = []
    for j in range(len(ds.symbols)):
        df_s = pd.DataFrame(
            {
                "open": ds.adj_open[:, j],
                "high": ds.adj_high[:, j],
                "low": ds.adj_low[:, j],
                "close": ds.adj_close[:, j],
                "volume": np.where(np.isfinite(ds.volume[:, j]), ds.volume[:, j], 0.0),
            },
            index=dt_index,
        )
        df_s["close"] = df_s["close"].ffill().bfill()
        for col in ("open", "high", "low"):
            df_s[col] = df_s[col].fillna(df_s["close"])
        feeds.append(df_s)
    return feeds


def _run_bt(
    feeds: List[pd.DataFrame],
    symbols: List[str],
    weights: np.ndarray,
    mode: Literal["open", "close"],
    *,
    lot_size: int = 1,
) -> Dict[str, object]:
    if mode == "open":
        cerebro = bt.Cerebro(cheat_on_open=True, stdstats=False)
        cerebro.broker.set_coo(True)
        strat_cls = _OpenAlignedStrategy
    else:
        if np.any(np.isfinite(weights[-1])):
            raise ValueError("Backtrader set_coc(True) 要求末日无新调仓订单以确保末日估值对齐。")
        cerebro = bt.Cerebro(stdstats=False)
        cerebro.broker.set_coc(True)
        strat_cls = _CloseAlignedStrategy

    cerebro.broker.setcash(1_000_000.0)
    cerebro.broker.set_checksubmit(False)
    cerebro.broker.addcommissioninfo(AShareCommission())
    cerebro.broker.set_slippage_perc(
        0.0005, slip_open=True, slip_limit=True, slip_match=True, slip_out=True
    )
    for j, df_s in enumerate(feeds):
        cerebro.adddata(bt.feeds.PandasData(dataname=df_s), name=symbols[j])
    cerebro.addstrategy(strat_cls, weights=weights, lot_size=lot_size)
    strat = cerebro.run()[0]

    final_eq = float(cerebro.broker.getvalue())
    if mode == "open":
        eq_curve = np.asarray(strat.equity_curve, dtype=np.float64)
    else:
        # 补齐最后一根 bar 在 run() 结束后的真实收盘净值
        eq_curve = np.asarray(strat.post_close_equity + [final_eq], dtype=np.float64)

    return {
        "equity_curve": eq_curve,
        "final_equity": final_eq,
        "n_trades": int(strat.n_trades),
        "n_rejected": int(strat.n_rejected),
        "total_fees": float(strat.total_fees),
    }


def run_strategy_backtrader_verification(ds: SampleDataset) -> VerificationSuite:
    suite = VerificationSuite(name=f"verify_strategy_backtrader (Backtrader v{bt.__version__})")
    panel_raw = ds.panel_base
    panel_adj = Panel(
        dates=ds.dates,
        symbols=ds.symbols,
        open=ds.adj_open,
        high=ds.adj_high,
        low=ds.adj_low,
        close=ds.adj_close,
        volume=ds.volume,
    )
    pos_factor = np.where(np.isfinite(ds.ma_spread) & (ds.ma_spread > 0.0), ds.ma_spread, np.nan)
    weights = independent_top_k_weights(pos_factor, k=10, rebalance_every=5)
    bt_feeds = _build_bt_feeds(ds)

    for mode in ("open", "close"):
        cfg = BacktestConfig(
            initial_cash=1_000_000.0,
            matching_mode=mode,
            commission_rate=0.0003,
            min_commission=0.0,
            stamp_duty_rate=0.0005,
            slippage=0.0005,
            lot_size=1,
            max_volume_ratio=1.0,
            enable_t1=False,
            freq="1d",
            tz="Asia/Shanghai",
        )
        cq_adj_run = backtest.weights(weights, panel_adj, config=cfg)
        cq_adj = cq_adj_run.result
        cq_adj_m = cq_adj_run.analyze(config=MetricsConfig(risk_free_rate=0.02))
        cq_raw_run = backtest.weights(weights, panel_raw, config=cfg)
        cq_raw = cq_raw_run.result
        cq_raw_m = cq_raw_run.analyze(config=MetricsConfig(risk_free_rate=0.02))

        bt_out = _run_bt(bt_feeds, ds.symbols, weights, mode, lot_size=1)
        bt_eq = bt_out["equity_curve"]

        # (a) 同口径后复权价：Backtrader vs cq.engine(adj_only) 严格对齐
        dust_df = cq_adj.trades.filter(pl.col("value") <= 1e-6)
        dust_notional = float(dust_df["value"].sum()) if dust_df.height > 0 else 0.0
        cq_non_dust_trades = int(cq_adj.trades.height - dust_df.height)

        case_a = f"mode={mode}, adj_exact (lot=1, BT vs cq.engine)"
        suite.check_equal(case_a, "bt_zero_rejected", bt_out["n_rejected"], 0)
        suite.check_equal(case_a, "equity_curve_len", int(bt_eq.size), panel_adj.n_steps)
        suite.check_le(case_a, "dust_trades_count", dust_df.height, 5)
        suite.check_le(case_a, "dust_trades_total_notional", dust_notional, 1e-4)
        suite.check_ge(case_a, "n_trades_non_trivial", bt_out["n_trades"], 2000)
        suite.check_equal(case_a, "n_trades", cq_non_dust_trades, bt_out["n_trades"])
        suite.check_close(case_a, "final_equity", cq_adj_m.final_equity, bt_out["final_equity"], rtol=1e-9, atol=1e-4)
        suite.check_close(case_a, "total_fees", cq_adj_m.total_fees, bt_out["total_fees"], rtol=1e-9, atol=1e-4)

        max_rel_a = float(np.max(np.abs(cq_adj.equity_curve - bt_eq) / np.maximum(np.abs(bt_eq), 1.0)))
        corr_a = float(np.corrcoef(cq_adj.equity_curve, bt_eq)[0, 1])
        suite.check_le(case_a, "equity_curve_max_rel_diff", max_rel_a, 1e-10)
        suite.check_ge(case_a, "equity_curve_corr", corr_a, 0.9999999999)

        # (b) 除权扩股等价性：cq.engine(原始价 + adj_factors) vs Backtrader(后复权价)
        case_b = f"mode={mode}, raw+adj_factors vs BT(adj)"
        max_rel_b = float(np.max(np.abs(cq_raw.equity_curve - bt_eq) / np.maximum(np.abs(bt_eq), 1.0)))
        corr_b = float(np.corrcoef(cq_raw.equity_curve, bt_eq)[0, 1])
        suite.check_close(case_b, "final_equity", cq_raw_m.final_equity, bt_out["final_equity"], rtol=1e-9, atol=1e-4)
        suite.check_close(case_b, "total_fees", cq_raw_m.total_fees, bt_out["total_fees"], rtol=1e-9, atol=1e-4)
        suite.check_le(case_b, "equity_curve_max_rel_diff", max_rel_b, 1e-10)
        suite.check_ge(case_b, "equity_curve_corr", corr_b, 0.9999999999)

    # (c) 整手交易场景 (lot_size=100)：零微单过滤，绝对精确比对笔数与全序列净值
    case_c = "mode=open, adj_exact (lot=100, zero dust filter)"
    cfg_lot100 = BacktestConfig(
        initial_cash=1_000_000.0,
        matching_mode="open",
        commission_rate=0.0003,
        min_commission=0.0,
        stamp_duty_rate=0.0005,
        slippage=0.0005,
        lot_size=100,
        max_volume_ratio=1.0,
        enable_t1=False,
        freq="1d",
        tz="Asia/Shanghai",
    )
    cq_100_run = backtest.weights(weights, panel_adj, config=cfg_lot100)
    cq_100 = cq_100_run.result
    cq_100_m = cq_100_run.analyze(config=MetricsConfig(risk_free_rate=0.02))
    bt_100 = _run_bt(bt_feeds, ds.symbols, weights, "open", lot_size=100)
    bt_100_eq = bt_100["equity_curve"]
    max_rel_100 = float(np.max(np.abs(cq_100.equity_curve - bt_100_eq) / np.maximum(np.abs(bt_100_eq), 1.0)))

    suite.check_equal(case_c, "bt_zero_rejected", bt_100["n_rejected"], 0)
    suite.check_ge(case_c, "n_trades_non_trivial", bt_100["n_trades"], 1500)
    suite.check_equal(case_c, "n_trades_exact", cq_100_m.n_trades, bt_100["n_trades"])
    suite.check_close(case_c, "final_equity", cq_100_m.final_equity, bt_100["final_equity"], rtol=1e-10, atol=1e-4)
    suite.check_close(case_c, "total_fees", cq_100_m.total_fees, bt_100["total_fees"], rtol=1e-10, atol=1e-4)
    suite.check_le(case_c, "equity_curve_max_rel_diff", max_rel_100, 1e-10)

    return suite


def main() -> int:
    ds = load_sample_dataset()
    suite = run_strategy_backtrader_verification(ds)
    suite.print_summary()
    return 0 if suite.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
