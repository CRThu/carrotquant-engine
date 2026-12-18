---
name: cqengine
description: Lightweight, anti-lookahead quant signal discovery, dual-route backtesting (vectorized target-weights & event-loop strategy), performance attribution, and Markdown/HTML report generation using CarrotQuant Engine (`cq.engine`). Use when evaluating factors/signals (IC/RankIC/quantile/discrete MAE/MFE), running fast spot-long backtests with A-share T+1/lot-size/limit-up-down rules, or generating strategy reports on local market data from `cq.data`.
---

# CarrotQuant Engine (`cq.engine`)

面向 AI Agent 与量化研究的轻量级防未来研究引擎（与 `cq.data` 通过 `MatrixData` 鸭子类型零拷贝对接，零硬依赖）。

顶层收敛为**三条独立研究路线**，各自支持**向量化**与**循环状态机**两种实现，均返回统一句柄（`.result` 取数据、`.to_markdown()`/`.to_json()`/`.to_html()` 渲染、`.export(...)` 一键归档）：
- `cqe.factor.run(...) -> FactorRun`（连续横截面因子：IC / RankIC / 分层 / 多空）
- `cqe.trigger.run(...) -> TriggerRun`（离散触发事件 `-1/0/+1` 或 `bool`：胜率 / 盈亏比 / MAE / MFE）
- `cqe.backtest.weights(...)` / `cqe.backtest.strategy(...) -> BacktestRun`（现货多头撮合回测 + `.metrics` / `.analyze(...)` 归因）

- **独立研究环境安装**（`uv`）：
  - `carrotquant-engine`: `https://github.com/CRThu/carrotquant-engine.git`
  - `carrotquant-data`: `https://github.com/CRThu/carrotquant-data.git`

---

## 1. 共享底座 (`Panel` + `EngineConfig`)

```python
import numpy as np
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

panel = (
    cqe.Panel.from_matrix(
        raw=m_raw,
        adj_factors=factors,         # 支持 AdjustmentFactors / 稀疏事件表 DataFrame / (T, N) 矩阵；或日线+ adj_from_pre_close=True
        adj_tz="Asia/Shanghai",      # 稀疏事件表按自然日对齐的时区（默认 "UTC"）
        benchmark=m_bench,
    )
    # 平行数据源统一经不可变 add_* 链式挂载（返回新 Panel，不修改原对象；默认 filter_symbols=False 保留跨市场/全局事件）
    # 仅在入库时间戳 != 真实可用时刻时传 offset（Yahoo/FRED 传 "16h" 的前提是 source.dates 已为美东 00:00 对应 UTC 毫秒；负 offset 不会被 check_lookahead 捕获）
    # .add_matrix("us", m_us, offset="16h")
    # .add_matrix("us_rate", fred_df, offset="16h")  # 无 symbol 列自动 M=1
    .add_event("lhb", df_lhb, align_by="day", tz="Asia/Shanghai", filter_symbols=True)  # "asof" 支持 offset="3h"（早于 dates[0] 的事件会挂到 step=0）
    .add_field("industry", df_ind)
)
# 独立脚本/内存构造可直接用：panel = cqe.Panel.from_df(df, adj_factor_col="adj_factor")
can_buy, can_sell = cqe.infer_limit_masks(
    panel,
    limit_pct=lambda s: 0.298 if s.startswith("bj.") else (
        0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098
    ),
)
panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

# 统一配置中心（EngineConfig / BacktestConfig / MetricsConfig / ReportConfig）
# 均支持 from_dict / from_json(text) / from_yaml(text) / from_file(path) 单入口，零路径猜测
# ReportConfig 按大类（Tab 级）bool 开关控制（如 bt_trades=False），或 ReportConfig.compact(theme="dark")
eng_cfg = cqe.EngineConfig.from_file("configs/exp.yaml")  # 或直接默认构造 cqe.EngineConfig()
```

### 统一取数契约
- **矩阵模态 (`Panel` / `ctx`)**：axis 0 为时间，axis 1 为标的。
  - `panel.close` / `panel.adj_close`（未传 `adj_factors` 且未开启 `adj_from_pre_close` 时零拷贝共享 `close`，`panel.has_adj=False`）
  - `panel["adj_close"]`、`panel["pe"]`、`panel["adj_close", -20:, "sh.600000"]`、`panel.matrix_to_frame({"alpha": score})`
  - 在 `SignalContext` / `BarContext` 中，所有行情、掩码与 `extra` 均为截至当前步 `[:step+1]` 的零拷贝只读视图：`ctx.close[-1]`、`ctx.adj_close[-20:]`、`ctx["pe", -1]`、`ctx["adj_close", -20:, "sh.600000"]`。
- **平行容器（`Panel` 与 `Context` 100% 对称 `[]` 下标）**：
  - `Matrix`（严守二维 `(T, M)`）：`panel.matrix["us"]["close", -20:, "us.aapl"]` ↔ `ctx.matrix["us"]["close", -1]`（`[:step+1]` 只读）。
  - `EventTable`：`panel.events["lhb"].at(-1)` ↔ `ctx.events["lhb"].at(-1)` / `.at_symbol(-1, sym)` / `.df` / `.query()`（`ctx` 自动 `[:step+1]` 截断只读）。
  - `FieldTable`：`ft.query(symbol="sh.600000")["industry"]`、`ft.query(industry="银行")["symbol"]`、`ft.mask("industry", ["银行", "非银"])`、`ft.labels("industry")`（`ctx.fields["industry"]` 只读）。
  - 向量化事件对齐：`et.to_mask(where=...)`、`et.to_matrix("net_buy", agg="sum")`。
  - 时间切片统一为 `slice(end, *, start=0)`（`start` 强制关键字，防位置误传）。

---

## 2. 路线一：连续因子研究 (`cqe.factor`)

### 实现 A：向量化 + `check_lookahead`
```python
def momentum_20d(p: cqe.Panel) -> np.ndarray:
    out = np.full(p.shape, np.nan, dtype=np.float64)
    if p.n_steps > 20:
        out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
    return out

score = cqe.check_lookahead(momentum_20d, panel, sample_steps=5)
```

### 实现 B：状态机循环 (`generate_signal`)
```python
def momentum_20d_loop(ctx: cqe.SignalContext) -> np.ndarray:
    if ctx.step < 20:
        return np.full(ctx.n_symbols, np.nan, dtype=np.float64)
    return ctx.adj_close[-1] / ctx.adj_close[-21] - 1.0

score = cqe.generate_signal(momentum_20d_loop, panel, default_value=np.nan)
```

### 评估与导出 (`FactorRun`)
```python
fac = cqe.factor.run(
    score, panel,
    horizons=(1, 5, 10, 20),
    quantiles=5,
    entry="open",             # 默认 t 步因子 t+1 开盘入场（防未来）
    respect_tradable=True,
    freq="1d",                # "1d"|"1w"|"1M"|"1m"|"5m"|"15m"|"30m"|"60m"|"1h"（可传 annualization_factor 覆盖）
    tz="Asia/Shanghai",
)
# 取数：fac.result（FactorResult，含 ic_summary / to_dict() / series_frame）
print(fac.to_markdown(config=eng_cfg.report, title="20D Momentum"))
fac.to_json(path="reports/factor.json")
fac.to_html(config=eng_cfg.report, path="reports/factor.html")
fac.export("artifacts/factor", config=eng_cfg.report, data_format="parquet", raw_factor=score)
```

---

## 3. 路线二：离散触发研究 (`cqe.trigger`)

### 实现 A：向量化 + `check_lookahead`
```python
def breakout_vec(p: cqe.Panel) -> np.ndarray:
    out = np.zeros(p.shape, dtype=np.float64)
    for t in range(5, p.n_steps):
        prev_high = np.nanmax(p.adj_high[t - 5 : t], axis=0)
        out[t, p.adj_close[t] > prev_high] = 1.0
    return out

sig = cqe.check_lookahead(breakout_vec, panel, sample_steps=5)
```

### 实现 B：状态机循环 (`generate_signal`)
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

### 评估与导出 (`TriggerRun`)
```python
trig = cqe.trigger.run(
    sig, panel,               # 有限值限定为 -1/0/+1 或 bool
    horizons=(1, 5, 10, 20),
    entry="open",
    respect_tradable=True,
    tz="Asia/Shanghai",
)
# 取数：trig.result（TriggerResult，含 horizon_stats / to_dict() / triggers / series_frame）
print(trig.to_markdown(config=eng_cfg.report, title="5D Breakout"))
trig.to_json(path="reports/trigger.json")
trig.to_html(config=eng_cfg.report, path="reports/trigger.html")
trig.export("artifacts/trigger", config=eng_cfg.report, data_format="parquet")
```

---

## 4. 路线三：策略回测研究 (`cqe.backtest`，共享单一 Numba 撮合内核)

```python
cfg = cqe.BacktestConfig(
    initial_cash=1_000_000.0,
    matching_mode="open",        # "open" | "close"
    commission_rate=0.0003,      # 双边佣金率（min_commission=5.0）
    stamp_duty_rate=0.0005,      # 卖出印花税率
    slippage=0.0002,             # 单边滑点比例（非 bps）
    lot_size=100,                # 交易手数（非 A 股可设 1）
    max_volume_ratio=0.1,        # 单 Bar 最大成交量占比
    enable_t1=True,              # A 股自然日 T+1（非 A 股可设 False）
    freq="1d",
    tz="Asia/Shanghai",
    record_positions=True,       # 大标的池可设 False 省内存
)
```

### 实现 A：向量化目标权重 (`cqe.backtest.weights`)
- 权重语义：`NaN` = Hold 不调仓，`0.0` = 主动清仓，正数 = 目标占比（默认 `normalize=False`，超仓即抛 `ValueError`）。

```python
weights = cqe.backtest.top_k_weights(score, k=10, rebalance_every=5, ascending=False)
# 离散信号转权重：weights = cqe.backtest.signals_to_weights(sig, max_positions=20)
bt = cqe.backtest.weights(weights, panel, config=cfg)  # 超仓自动缩放传 normalize=True
```

### 实现 B：事件循环策略 (`cqe.backtest.strategy`)
- 账户只读状态：`ctx.cash`、`ctx.portfolio_value`、`ctx.positions`、`ctx.available_positions`、`ctx.avg_costs`、`ctx.position(sym)`、`ctx.available_position(sym)`。
- 宽标的池优先用 `ctx.order_target_weights(weights_1d)` 向量化下单；精细单股逻辑用 `buy`/`sell`/`order_target_amount`/`order_target_value`/`order_target_percent`（同 Bar 目标权重之和 `> 1.0` 同样抛 `ValueError`）。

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

bt = cqe.backtest.strategy(on_bar, panel, config=cfg)
```

### 归因与导出 (`BacktestRun`)
```python
# 取数：bt.result（BacktestResult：trades / equity_frame / positions）
# 归因：bt.metrics（按默认 MetricsConfig 惰性计算），或自定义重算：
metrics = bt.analyze(config=eng_cfg.metrics)  # 含 round_trips / benchmark_metrics / is_oos_summary

# 报表与一键归档（自动带入 bt.result + bt.metrics，无需手传两个对象）
print(bt.to_markdown(config=eng_cfg.report, title="20D Momentum Top-10"))
bt.to_json(path="reports/bt.json")
bt.to_html(config=eng_cfg.report, path="reports/bt.html")
bt.export("artifacts/bt", config=eng_cfg.report, data_format="parquet")
```

---

## 5. 核心物理不变量与避坑红线
1. **原始价交割 + 除权自动调整 vs 快捷模式**：传入 `adj_factors` 或 `adj_from_pre_close=True` 时 `has_adj=True`，资金交割与盯市用 `open`/`close`/`ffill_close`、除权日自动扩股调均价并归一化 FIFO、指标/信号用 `adj_*`；两者均省略时走快捷模式，`has_adj=False` 零拷贝共享 `close` 且不触发除权扩股。
2. **防未来默认 `open` 撮合**：`t` 步信号/挂单默认在 `t+1` 开盘成交，执行期估值回退 `ffill_close[t-1]` 绝不偷看 `close[t]`。
3. **A 股自然日 T+1**：按 `tz` 时区自然日切换解冻可卖持仓，日内分钟线同日买入不可同日卖出。
4. **先卖后买 & 整手零股**：同 Bar 先执行全部卖出释放现金，再按 `sym_idx` 升序买入；清仓全部可用持仓允许整笔卖清不足一手零股。
5. **详细文档**：按需查阅仓库 `docs/`（`panel.md`、`signal.md`、`backtest.md`、`report.md`）。
