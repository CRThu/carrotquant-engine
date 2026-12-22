"""
CarrotQuant Engine 端到端研究闭环示例

覆盖核心基本用法：
1. 构建带 extra / events / fields 的内存 Panel，并按板块回调推导涨跌停掩码；
2. 路线一（连续因子）：动量因子 + check_lookahead 防未来自检 + cqe.factor.run；
3. 路线二（离散触发）：带冷却期的突破信号 generate_signal + cqe.trigger.run；
4. 路线三（双实现回测）：cqe.backtest.weights（top_k_weights）与 cqe.backtest.strategy（order_target_weights 批量下单）；
5. 统一句柄归因（.metrics）+ Agent Markdown 摘要（.to_markdown）+ 可选离线单文件 HTML 报告（.to_html）。
"""

from pathlib import Path
import numpy as np
import polars as pl

import cq.engine as cqe


def build_demo_panel(n_steps: int = 120, n_symbols: int = 8, seed: int = 42) -> cqe.Panel:
    rng = np.random.default_rng(seed)
    day_ms = 86_400_000
    dates = np.arange(n_steps, dtype=np.int64) * day_ms + 1_704_067_200_000
    symbols = [f"sh.{600000 + i}" for i in range(n_symbols - 2)] + ["sz.300001", "sh.688001"]

    rets = rng.normal(0.0008, 0.018, size=(n_steps, n_symbols))
    close = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_ = close * (1.0 + rng.normal(0.0, 0.004, size=(n_steps, n_symbols)))
    high = np.maximum(open_, close) * 1.015
    low = np.minimum(open_, close) * 0.985
    volume = rng.uniform(500_000.0, 3_000_000.0, size=(n_steps, n_symbols))
    benchmark = 3000.0 * np.cumprod(1.0 + np.mean(rets, axis=1))

    # 扩展数值列 (extra)、静态行业表 (fields) 与离散事件表 (events)
    pe = rng.uniform(8.0, 35.0, size=(n_steps, n_symbols))
    fields_df = pl.DataFrame({
        "symbol": symbols,
        "industry": ["银行", "银行", "电子", "电子", "医药", "医药", "科技", "科技"],
    })
    events_df = pl.DataFrame({
        "timestamp": [int(dates[20]), int(dates[50]), int(dates[80])],
        "symbol": [symbols[0], symbols[2], symbols[6]],
        "net_buy": [1.5e7, 2.2e7, -5.0e6],
    })

    panel = (
        cqe.Panel(
            dates=dates,
            symbols=symbols,
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            benchmark=benchmark,
            extra={"pe": pe},
        )
        .add_event("lhb", events_df)
        .add_field("info", fields_df)
    )
    # 按板块代码自动区分主板 10% / 双创 20% 推导一字涨跌停掩码
    can_buy, can_sell = cqe.infer_limit_masks(
        panel,
        limit_pct=lambda s: 0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098,
    )
    return panel.with_tradable(can_buy=can_buy, can_sell=can_sell)


def momentum_factor(panel: cqe.Panel) -> np.ndarray:
    """向量化 5 日动量因子（严格仅使用历史与当前步后复权价）"""
    out = np.full(panel.shape, np.nan, dtype=np.float64)
    if panel.n_steps > 5:
        out[5:] = panel.adj_close[5:] / panel.adj_close[:-5] - 1.0
    return out


def breakout_with_cooldown(ctx: cqe.SignalContext) -> np.ndarray:
    """状态机循环信号：创 5 日新高 + 低估值过滤 + 3 日冷却期"""
    cd = ctx.state.setdefault("cd", np.zeros(ctx.n_symbols, dtype=np.int64))
    out = np.zeros(ctx.n_symbols, dtype=np.float64)
    if ctx.step >= 5:
        prev_high = np.nanmax(ctx.adj_high[-6:-1], axis=0)
        low_pe = ctx["pe", -1] < 28.0
        hit = (ctx.adj_close[-1] > prev_high) & low_pe & (cd == 0)
        out[hit] = 1.0
        ctx.state["cd"] = np.where(hit, 3, np.maximum(cd - 1, 0))
    return out


def main() -> None:
    panel = build_demo_panel()

    # 0. 多源容器统一取数与正/反查示意
    tech_syms = panel.fields["info"].query(industry="科技")["symbol"].to_list()
    print(f"[Fields 反查] 科技行业标的: {tech_syms}")
    print(f"[Panel 索引] {tech_syms[0]} 末日收盘价: {panel['close', -1, tech_syms[0]]:.2f}\n")

    # 1. 路线一：连续因子研究（向量化 + check_lookahead + cqe.factor.run）
    score = cqe.check_lookahead(momentum_factor, panel, sample_steps=5)
    fac = cqe.factor.run(score, panel, horizons=(1, 5, 10), quantiles=4)
    print(fac.to_markdown(title="5D Momentum Factor"))
    print()

    # 2. 路线二：离散触发研究（状态机循环 + cqe.trigger.run）
    discrete_sig = cqe.generate_signal(breakout_with_cooldown, panel, default_value=0.0)
    trig = cqe.trigger.run(discrete_sig, panel, horizons=(1, 5, 10))
    print(trig.to_markdown(title="5D Breakout Trigger"))
    print()

    # 3. 路线三（实现 A）：目标权重矩阵回测（每 5 日调仓 Top-3 等权）
    bt_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(initial_cash=1_000_000.0, matching_mode="open")
    )
    weights = cqe.backtest.top_k_weights(score, k=3, rebalance_every=5)
    bt_weights = cqe.backtest.weights(weights, panel, config=bt_cfg)
    print(bt_weights.to_markdown(title="Route A: 5D Momentum Top-3 (Weights)"))
    print()

    # 4. 路线三（实现 B）：事件循环策略回测（演示 BarContext.order_target_weights 宽标的池向量化下单）
    def on_bar(ctx: cqe.BarContext) -> None:
        if ctx.step < 5 or ctx.step % 5 != 0:
            return
        mom = ctx.adj_close[-1] / ctx.adj_close[-6] - 1.0
        valid = np.isfinite(mom) & ctx.can_buy[-1]
        w = np.zeros(ctx.n_symbols, dtype=np.float64)
        idx = np.flatnonzero(valid)
        if idx.size > 0:
            top = idx[np.argsort(mom[idx])[-3:]]
            w[top] = 1.0 / top.size
        ctx.order_target_weights(w)

    bt_strat = cqe.backtest.strategy(on_bar, panel, config=bt_cfg)
    print(bt_strat.to_markdown(title="Route B: 5D Momentum Top-3 (Strategy)"))

    # 5. 可选：导出单文件离线 HTML 报告
    out_dir = Path("reports")
    if out_dir.exists():
        bt_weights.to_html(path=out_dir / "demo_backtest.html", title="5D Momentum Top-3")
        fac.to_html(path=out_dir / "demo_factor.html", title="5D Momentum Factor")
        trig.to_html(path=out_dir / "demo_trigger.html", title="5D Breakout Trigger")
        print(f"\n已导出离线 HTML 报告至: {out_dir.resolve()}")
    else:
        print("\n提示：当前目录不存在 reports/，跳过 HTML 导出（创建 reports/ 后重跑即可生成）。")


if __name__ == "__main__":
    main()
