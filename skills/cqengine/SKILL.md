---
name: cqengine
description: Lightweight, anti-lookahead quant signal discovery, dual-route backtesting (vectorized target-weights & event-loop strategy), performance attribution, and Markdown/HTML report generation using CarrotQuant Engine (`cq.engine`). Use when evaluating factors/signals (IC/RankIC/quantile/discrete MAE/MFE), running fast spot-long backtests with A-share T+1/limit-up-down rules, or generating strategy reports on local market data from `cq.data`.
---

# CarrotQuant Engine (`cq.engine`)

面向 AI Agent 与量化研究的轻量级防未来研究引擎（与 `cq.data` 通过 `MatrixData` 鸭子类型零拷贝对接，零硬依赖）。

顶层收敛为**三条独立研究路线**，各自支持**向量化**与**循环状态机**两种实现，均返回统一句柄（`.result` 取数据、`.to_markdown()`/`.to_json()`/`.to_html()` 渲染、`.export(...)` 一键归档）：
- `cqe.factor.run(score_or_fn, panel, ...) -> FactorRun`（连续横截面因子：支持矩阵或向量化函数 `fn(panel)`，函数默认 `check_lookahead=True`）
- `cqe.trigger.run(sig_or_fn, panel, ...) -> TriggerRun`（离散触发事件 `-1/0/+1` 或 `bool`：对称支持矩阵或向量化函数 `fn(panel)`，函数默认 `check_lookahead=True`）
- `cqe.backtest.weights(weights_or_fn, panel, ...)` / `cqe.backtest.strategy(...) -> BacktestRun`（现货多头撮合回测：权重路线对称支持矩阵或函数 `fn(panel)`，函数默认 `check_lookahead=True` + `.metrics` / `.analyze(...)` 归因）

- **独立研究环境安装**（`uv`）：
  - 仅核心回测引擎（零 `cq.data` 依赖）：`carrotquant-engine`（`https://github.com/CRThu/carrotquant-engine.git`）
  - 搭配本地只读 `cq.data`（推荐，`load_panel()` 所需；不含采集/Web/Living 重依赖）：`carrotquant-engine[data]`（或单独安装无 extra 的 `carrotquant-data`: `https://github.com/CRThu/carrotquant-data.git`）

---

## 1. 标准研究 SOP（推荐默认，直接复制复用）

### 1.1 标准公共配置 `research.yaml`（外部单点维护，所有策略共用）

```yaml
data:
  # cqdata_config: D:/QuantProd/config/cqdata.yaml # 可选；不填则复用环境变量 CQDATA_CONFIG
  # source: qmt                                  # 单源简写示例；多源时用下方精确 {表全称: 数据源} 映射（无 resolve/前缀回退）
  source:
    ashare.kline.1d: qmt
    ashare.adj_factor: qmt
    aindex.kline.1d: qmt
    # ashare.dragon_tiger: eastmoney             # 龙虎榜等其他表直接用 cfg.data.source["ashare.dragon_tiger"]
  benchmark:                                     # 可选：1D 参考线（配了就自动拉，不用时注释掉）
    table: aindex.kline.1d
    symbol: sh.000300
    # source: baostock                           # 可选：单独覆盖基准源

backtest:
  freq: 1d
  # start_date: 2024-01-01                       # 可选回测起始日期（不填则加载全部可用日期）
  # end_date: 2025-12-31                         # 可选回测结束日期
  # initial_cash: 1000000.0
  # matching_mode: open                          # open | close
  # commission_rate: 0.0003                      # 双边等率手续费
  # slippage: 0.0002
  # max_volume_ratio: 0.1
  # enable_t1: true
  # tz: null                                     # null 时自动读取主表 metadata timezone

report:
  dir: ./outputs
  # data_format: parquet                         # parquet | csv | json
  # theme: light                                 # light | dark
  # risk_free_rate: 0.0
  # rolling_window: 60
  # top_n_symbols: 10
  # max_chart_points: 500
```

### 1.2 简化复用策略文件 `strategy_ma_top10.py`（策略只管逻辑，换源/改导出只改 YAML）

```python
import numpy as np
import cq.engine as cqe

STRATEGY_NAME = "ma_top10"
LIMIT_PCT = lambda s: 0.298 if s.startswith("bj.") else (
    0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098
)


def mom_20d(p: cqe.Panel) -> np.ndarray:
    out = np.full(p.shape, np.nan, dtype=np.float64)
    if p.n_steps > 20:
        out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
    return out


def main() -> None:
    cfg = cqe.load_config()  # 默认读 CQENGINE_CONFIG，也可显式传 "research.yaml"
    panel = cqe.load_panel(cfg, table="ashare.kline.1d", adj_factor="ashare.adj_factor")
    can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=LIMIT_PCT)
    panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

    def weights_fn(p: cqe.Panel) -> np.ndarray:
        return cqe.backtest.top_k_weights(mom_20d(p), k=10, rebalance_every=5)

    bt = cqe.backtest.weights(weights_fn, panel, config=cfg.backtest, name=STRATEGY_NAME)
    bt.analyze(config=cfg.report)
    bt.export(config=cfg)  # 自动落盘至 ./outputs/ma_top10/


if __name__ == "__main__":
    main()
```

### 1.3 临时快测单文件（不落 YAML、不污染导出目录）

```python
import numpy as np
import cq.engine as cqe

# 方式 A：纯内存 DataFrame（零外部依赖）
panel = cqe.Panel.from_df(df, adj_factor_col="adj_factor")

# 方式 B：直连本地 cq.data（不写外部研究 YAML）
# panel = cqe.load_panel(table="ashare.kline.1d", source="qmt", start_date="2024-01-01", end_date="2024-12-31")

score = np.full(panel.shape, np.nan, dtype=np.float64)
if panel.n_steps > 5:
    score[5:] = panel.adj_close[5:] / panel.adj_close[:-5] - 1.0

weights = cqe.backtest.top_k_weights(score, k=10, rebalance_every=5)
bt = cqe.backtest.weights(weights, panel)
print(bt.to_markdown(title="Quick Check"))
```

---

## 2. 数据底座与多模态挂载（进阶）

```python
import cq.data
import cq.engine as cqe

# 平行数据源统一经不可变 add_* 链式挂载（默认 filter_symbols=False 保留跨市场/全局事件）
df_lhb = cq.data.events.read(market="ashare", domain="dragon_tiger", start_date="2023-01-01", end_date="2024-12-31")
df_ind = cq.data.fields.read(market="ashare", domain="industry", source="baostock")

panel = (
    panel
    # 仅在入库时间戳 != 真实可用时刻时传 offset（负 offset 不会被 check_lookahead 捕获）
    # .add_matrix("us", m_us, offset="16h")
    # .add_matrix("us_rate", fred_df, offset="16h")  # 无 symbol 列自动 M=1
    .add_event("lhb", df_lhb, align_by="day", tz="Asia/Shanghai", filter_symbols=True)  # "asof" 支持 offset="3h"（早于 dates[0] 的事件挂到 step=0）
    .add_field("industry", df_ind)
)
# 手动组装主面板时可用：Panel.from_matrix(raw=m_raw, adj_factors=factors, tz="Asia/Shanghai", benchmark=m_bench)
# （adj_factors 支持 AdjustmentFactors / 稀疏事件表 DataFrame / (T, N) 矩阵；或日线开启 adj_from_pre_close=True）
```

> 配置模型（`EngineConfig` / `DataConfig` / `BenchmarkConfig` / `BacktestConfig` / `ReportConfig`）均支持 `from_dict / from_json(text) / from_yaml(text) / from_file(path)` 单入口，未知键立即 Fail-Fast；`EngineConfig` 仅包含 `data` / `backtest` / `report` 三段。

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

## 3. 路线一：连续因子研究 (`cqe.factor`)

### 实现 A：向量化函数（默认自动防未来校验）
```python
def momentum_20d(p: cqe.Panel) -> np.ndarray:
    out = np.full(p.shape, np.nan, dtype=np.float64)
    if p.n_steps > 20:
        out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
    return out

# 直接传函数，默认 check_lookahead=True 自动截断校验；亦可单独调用 cqe.check_lookahead(momentum_20d, panel)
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
    momentum_20d, panel,      # 或传已生成的 score 矩阵；传函数时默认 check_lookahead=True
    horizons=(1, 5, 10, 20),
    quantiles=5,
    entry="open",             # 默认 t 步因子 t+1 开盘入场（防未来）
    respect_tradable=True,
    freq="1d",                # "1d"|"1w"|"1M"|"1m"|"5m"|"15m"|"30m"|"60m"|"1h"
    tz="Asia/Shanghai",
)
# 取数：fac.result（FactorResult，含 ic_summary / to_dict() / series_frame）
print(fac.to_markdown(config=cfg.report, title="20D Momentum"))
fac.to_json(path="reports/factor.json")
fac.to_html(config=cfg.report, path="reports/factor.html")
fac.export(config=cfg)  # 默认 save_raw=True 自动附带 factor.parquet；大面板可传 save_raw=False 关闭
```

---

## 4. 路线二：离散触发研究 (`cqe.trigger`)

### 实现 A：向量化函数（默认自动防未来校验）
```python
def breakout_vec(p: cqe.Panel) -> np.ndarray:
    out = np.zeros(p.shape, dtype=np.float64)
    for t in range(5, p.n_steps):
        prev_high = np.nanmax(p.adj_high[t - 5 : t], axis=0)
        out[t, p.adj_close[t] > prev_high] = 1.0
    return out

# 直接传函数，默认 check_lookahead=True 自动截断校验；亦可单独调用 cqe.check_lookahead(breakout_vec, panel)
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
    breakout_vec, panel,      # 或传已生成的 sig 矩阵（有限值限定为 -1/0/+1 或 bool）；传函数时默认 check_lookahead=True
    horizons=(1, 5, 10, 20),
    entry="open",
    respect_tradable=True,
    tz="Asia/Shanghai",
)
# 取数：trig.result（TriggerResult，含 horizon_stats / to_dict() / triggers / series_frame）
print(trig.to_markdown(config=cfg.report, title="5D Breakout"))
trig.to_json(path="reports/trigger.json")
trig.to_html(config=cfg.report, path="reports/trigger.html")
trig.export(config=cfg)  # 或显式传目录 trig.export("artifacts/trigger", config=cfg.report, data_format="parquet")
```

---

## 5. 路线三：策略回测研究 (`cqe.backtest`，共享单一 Numba 撮合内核)

```python
cfg = cqe.BacktestConfig(
    initial_cash=1_000_000.0,
    matching_mode="open",        # "open" | "close"
    commission_rate=0.0003,      # 双边等率手续费
    slippage=0.0002,             # 单边滑点比例（非 bps）
    max_volume_ratio=0.1,        # 单 Bar 最大成交量占比
    enable_t1=True,              # A 股自然日 T+1（非 A 股可设 False）
    freq="1d",
    tz=None,                     # None 时自动沿用 Panel.tz，否则 "UTC"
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
# 归因：bt.metrics（按默认 ReportConfig 惰性计算），或自定义重算：
metrics = bt.analyze(config=cfg.report)  # 或 bt.analyze(risk_free_rate=0.02)

# 报表与一键归档（自动带入 bt.result + bt.metrics，支持挂载 name 与直接传 EngineConfig）
# bt = cqe.backtest.weights(weights, panel, config=cfg.backtest, name="ma_top10/qmt")
print(bt.to_markdown(config=cfg.report, title="20D Momentum Top-10"))
bt.to_json(path="reports/bt.json")
bt.to_html(config=cfg.report, path="reports/bt.html")
bt.export(config=cfg)  # 或显式传目录 bt.export("artifacts/bt", config=cfg, data_format="parquet")
```

---

## 6. 核心物理不变量与避坑红线
1. **原始价交割 + 除权自动调整 vs 快捷模式**：传入 `adj_factors` 或 `adj_from_pre_close=True` 时 `has_adj=True`，资金交割与盯市用 `open`/`close`/`ffill_close`、除权日自动扩股调均价并归一化 FIFO、指标/信号用 `adj_*`；两者均省略时走快捷模式，`has_adj=False` 零拷贝共享 `close` 且不触发除权扩股。
2. **防未来默认 `open` 撮合**：`t` 步信号/挂单默认在 `t+1` 开盘成交，执行期估值回退 `ffill_close[t-1]` 绝不偷看 `close[t]`。
3. **A 股自然日 T+1**：按 `tz` 时区自然日切换解冻可卖持仓，日内分钟线同日买入不可同日卖出。
4. **先卖后买**：同 Bar 先执行全部卖出释放现金，再按 `sym_idx` 升序买入。
5. **详细文档**：按需查阅仓库 `docs/`（`panel.md`、`signal.md`、`backtest.md`、`report.md`）。
