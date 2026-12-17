---
name: cqengine
description: Lightweight, anti-lookahead quant signal discovery, dual-route backtesting (vectorized target-weights & event-loop strategy), performance attribution, and Markdown/HTML report generation using CarrotQuant Engine (`cq.engine`). Use when evaluating factors/signals (IC/RankIC/quantile/discrete MAE/MFE), running fast spot-long backtests with A-share T+1/lot-size/limit-up-down rules, or generating strategy reports on local market data from `cq.data`.
---

# CarrotQuant Engine (`cq.engine`)

面向 AI Agent 与量化研究的轻量级防未来信号发掘、双路线回测与双受众报表引擎。与 `cq.data` 通过 `MatrixData` 鸭子类型零拷贝对接，零硬依赖。

## 1. 核心数据底座 (`Panel` + `EventTable` + `FieldTable`)

```python
import cq.data
import cq.engine as cqe

# 对接 cq.data（原始价 + 复权因子 + 基准 + 离散事件 + 静态板块）
m_raw = cq.data.timeseries.matrix(
    ["open", "high", "low", "close", "volume"],
    market="ashare", domain="kline", freq="1d", source="baostock",
    start_date="2023-01-01", end_date="2024-12-31",
)
factors = cq.data.DataAdjuster.load_factors(
    dates=m_raw.dates, symbols=m_raw.symbols, factor_table_id="ashare.adj_factor.baostock",
)
m_bench = cq.data.timeseries.matrix(
    ["close"], market="aindex", domain="kline", freq="1d",
    symbols=["sh.000300"], start_date="2023-01-01", end_date="2024-12-31",
)
df_lhb = cq.data.events.read(market="ashare", domain="dragon_tiger", start_date="2023-01-01", end_date="2024-12-31")
df_ind = cq.data.fields.read(market="ashare", domain="industry", source="baostock")

panel = cqe.Panel.from_matrix(
    raw=m_raw,
    adj_factors=factors,         # 支持 AdjustmentFactors / 稀疏事件表 DataFrame / (T, N) 矩阵；或日线+ adj_from_pre_close=True（分钟线须用 adj_factors）
    adj_tz="Asia/Shanghai",      # 稀疏事件表按自然日对齐的时区（默认 "UTC"）
    benchmark=m_bench,
    events={"lhb": df_lhb},
    fields={"industry": df_ind},
    event_align_by="day",        # 日线事件含盘中/盘后时间戳时用 "day"（默认 "exact" 需毫秒精确相等）
    event_tz="Asia/Shanghai",
)
# 独立脚本/内存构造可直接用：panel = cqe.Panel.from_df(df, adj_factor_col="adj_factor")
# 推导非对称涨跌停掩码（支持 float / Callable[[str], float] / (N,) / (T, N)，+np.inf 表示无限制）
can_buy, can_sell = cqe.infer_limit_masks(
    panel,
    limit_pct=lambda s: 0.298 if s.startswith("bj.") else (
        0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098
    ),
)
panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)
```

### 统一取数契约
- **矩阵模态 (`Panel` / `ctx`)**：axis 0 永远是时间，axis 1 永远是标的。
  - `panel.close` / `panel.adj_close`（未传 `adj_factors` 且未开启 `adj_from_pre_close` 时零拷贝共享 `close`，`panel.has_adj=False`）
  - `panel["adj_close"]`、`panel["pe"]`、`panel["adj_close", -20:, "sh.600000"]`
  - 在 `SignalContext` / `BarContext` 中，所有行情、掩码与 `extra` 均为截至当前步 `[:step+1]` 的零拷贝只读视图：
    - `ctx.close[-1]`（当前步 `(N,)`）、`ctx.adj_close[-20:]`（近 20 步 `(<=20, N)`）
    - `ctx["pe", -1]`、`ctx["close", -1, "sh.600000"]`、`ctx["adj_close", -20:, "sh.600000"]`
- **表格模态 (`FieldTable` / `EventTable`)**：
  - 通用正/反查直接返回标准 `pl.DataFrame`：`ft.query(symbol="sh.600000")["industry"]`、`ft.query(industry="银行")["symbol"]`，复杂筛选直接用 `ft.df` / `et.df`（`ctx.event_history(name).df` 严格截断至 `[:step+1]`）。
  - 向量化对齐导出：`ft.mask("industry", ["银行", "非银"])`、`ft.labels("industry")`、`et.to_mask(where=lambda r: r["net_buy"] is not None and r["net_buy"] > 1e7)`、`et.to_matrix("net_buy", agg="sum")`。

---

## 2. 信号发掘与防未来自检

### 路线 A：向量化信号 + `check_lookahead`
```python
import numpy as np

def momentum_20d(panel: cqe.Panel) -> np.ndarray:
    out = np.full(panel.shape, np.nan, dtype=np.float64)
    if panel.n_steps > 20:
        out[20:] = panel.adj_close[20:] / panel.adj_close[:-20] - 1.0
    return out

# 截断前缀一致性检验（捕获任何未来函数，直接返回全量矩阵）
score = cqe.check_lookahead(momentum_20d, panel, sample_steps=5)
```

### 路线 B：状态机循环信号 (`generate_signal`)
```python
def breakout_cooldown(ctx: cqe.SignalContext) -> np.ndarray:
    cd = ctx.state.setdefault("cd", np.zeros(ctx.n_symbols, dtype=np.int64))
    out = np.zeros(ctx.n_symbols, dtype=np.float64)
    if ctx.step >= 5:
        prev_high = np.nanmax(ctx.adj_high[-6:-1], axis=0)
        hit = (ctx.adj_close[-1] > prev_high) & (cd == 0)
        out[hit] = 1.0
        ctx.state["cd"] = np.where(hit, 3, np.maximum(cd - 1, 0))
    return out

sig = cqe.generate_signal(breakout_cooldown, panel, default_value=0.0)
```

### 统一信号统计评估 (`analyze_signal`)
```python
sig_res = cqe.analyze_signal(
    score, panel,
    mode="auto",              # "auto" | "continuous" | "discrete"
    horizons=(1, 5, 10, 20),
    quantiles=5,
    entry="open",             # 默认 t 信号 t+1 开盘入场（防未来）
    respect_tradable=True,
    freq="1d",                # 显式周期："1d"|"1w"|"1M"|"1m"|"5m"|"15m"|"30m"|"60m"|"1h"（非 A 股分钟线可显式传 annualization_factor 覆盖）
)
print(cqe.signal_to_markdown(sig_res, title="20D Momentum"))  # Agent 紧凑摘要（或 sig_res.to_markdown() / sig_res.to_dict()）
```

---

## 3. 双路线回测（共享单一 Numba 撮合内核）

### 路线 A：向量化目标权重回测 (`backtest_weights`)
- 权重语义：`NaN` = Hold 不调仓，`0.0` = 主动清仓，正数 = 目标占比（默认 `normalize=False`，超仓即抛 `ValueError`）。

```python
cfg = cqe.BacktestConfig(initial_cash=1_000_000.0, matching_mode="open", freq="1d", tz="Asia/Shanghai")
# 也支持 BacktestConfig.from_dict(yaml_dict)；非 A 股可设 enable_t1=False, lot_size=1；大池可设 record_positions=False
weights = cqe.top_k_weights(score, k=10, rebalance_every=5, ascending=False)
# 离散信号转权重：weights = cqe.signals_to_weights(sig, max_positions=20)
bt_res = cqe.backtest_weights(weights, panel, config=cfg)  # 超仓自动缩放传 normalize=True
```

### 路线 B：事件循环策略回测 (`backtest_strategy`)
- 账户只读状态：`ctx.cash`、`ctx.portfolio_value`、`ctx.positions`、`ctx.available_positions`、`ctx.avg_costs`、`ctx.position(sym)`、`ctx.available_position(sym)`。
- 宽标的池优先用 `ctx.order_target_weights(weights_1d)` 向量化下单（零 Python 逐股循环）；精细单股逻辑用 `buy`/`sell`/`order_target_amount`/`order_target_value`/`order_target_percent`（同 Bar 目标权重之和 `> 1.0` 同样抛 `ValueError`）。

```python
def on_bar(ctx: cqe.BarContext) -> None:
    if ctx.step < 20 or ctx.step % 5 != 0:
        return
    mom = ctx.adj_close[-1] / ctx.adj_close[-21] - 1.0
    valid = np.isfinite(mom) & ctx.can_buy[-1]
    w = np.zeros(ctx.n_symbols, dtype=np.float64)
    idx = np.flatnonzero(valid)
    if idx.size > 0:
        top = idx[np.argsort(mom[idx])[-10:]]
        w[top] = 1.0 / top.size
    ctx.order_target_weights(w)

bt_res = cqe.backtest_strategy(on_bar, panel, config=cfg)
```

---

## 4. 绩效归因与双受众报表

```python
metrics = cqe.analyze_backtest(bt_res)  # 自动继承 BacktestConfig 中的 freq 与 tz
# 程序化解析：metrics.to_dict()（基准归因在 metrics.benchmark_metrics / to_dict()["benchmark"]）

# Agent / CLI 直接阅读
print(cqe.backtest_to_markdown(bt_res, metrics, title="20D Momentum Top-10"))
print(cqe.signal_to_markdown(sig_res, title="20D Momentum Factor"))

# 人类审阅：零外部 CDN 单文件离线 HTML（内联 SVG 净值/回撤曲线 + 月度收益热力图）
cqe.backtest_to_html(bt_res, metrics, path="reports/bt.html", title="20D Momentum Top-10")
cqe.signal_to_html(sig_res, path="reports/sig.html", title="20D Momentum Factor")
```

---

## 5. 核心物理不变量与避坑红线
1. **原始价交割 + 除权自动调整 vs 快捷模式**：传入 `adj_factors` 或 `adj_from_pre_close=True` 时 `has_adj=True`，资金交割与盯市用 `open`/`close`/`ffill_close`、除权日自动扩股调均价并归一化 FIFO、指标/信号用 `adj_*`；两者均省略（如直接传后复权行情快速研究）时走快捷模式，`has_adj=False` 零拷贝共享 `close` 且不触发除权扩股。
2. **防未来默认 `open` 撮合**：`t` 步信号/挂单默认在 `t+1` 开盘成交，执行期估值回退 `ffill_close[t-1]` 绝不偷看 `close[t]`。
3. **A 股自然日 T+1**：按 `tz` 时区自然日切换解冻可卖持仓，日内分钟线同日买入不可同日卖出。
4. **先卖后买 & 整手零股**：同 Bar 先执行全部卖出释放现金，再按 `sym_idx` 升序买入；清仓全部可用持仓允许整笔卖清不足一手零股。
5. **详细文档**：按需查阅仓库 `docs/`（`panel.md`、`signal.md`、`backtest.md`、`report.md`）。
