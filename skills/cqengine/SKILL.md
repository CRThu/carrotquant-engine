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

## 1. 标准研究 SOP（推荐默认：策略工作区 + 版本内聚）

推荐按策略建独立工作区，每个版本目录自包含 `research.yaml` + 代码 + `./report/`（`cqdata.yaml` 与行情数据保留在策略目录外部共享）：

```text
QuantStrategies/
├── mom_rotation_a/            # 【工作区 A】回测类
│   └── v1_mom10_top2/         # 版本目录（在此目录作为 CWD 运行）
│       ├── research.yaml      # report.dir: ./report，data.cqdata_config 指向外部共享数据
│       ├── common.py
│       ├── run_backtest.py
│       └── report/            # report.json / report.md / report.html + *.parquet
└── factor_alpha_01/           # 【工作区 B】因子类
    └── v1_raw_factor/
        ├── research.yaml
        ├── run_factor.py
        └── report/
```

### 1.1 版本内配置 `research.yaml`（每个版本目录一份，独立可复现）

> 相对路径规则：经 `load_config()` / `from_file()` 加载的配置，`data.cqdata_config` 与 `report.dir` 中的相对路径以**配置文件所在目录（`_base_dir`）**为锚点解析；纯内存构造的 `EngineConfig`、显式 `run.export(directory=...)` 与传给 `load_config()` 的相对路径按**当前工作目录（CWD）**解析，绝对路径原样保留。

```yaml
data:
  cqdata_config: D:/QuantProd/config/cqdata.yaml # 指向外部共享 cqdata.yaml（留空则不调用 cq.data.configure()，沿用 cq.data 既有配置：已设 CQDATA_CONFIG 时自动加载，否则使用默认配置）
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
  dir: ./report                                  # export(config=cfg) 直接落盘至此（不额外追加子目录）
  # data_format: parquet                         # parquet | csv | json
  # theme: light                                 # light | dark
  # risk_free_rate: 0.0
  # rolling_window: 60
  # top_n_symbols: 10
  # max_chart_points: 500
```

### 1.2 版本内策略脚本 `run_backtest.py`（在版本目录内作为 CWD 执行）

```python
import numpy as np
import cq.engine as cqe

STRATEGY_NAME = "v1_mom20_top10"
LIMIT_PCT = lambda s: 0.298 if s.startswith("bj.") else (
    0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098
)


def mom_20d(p: cqe.Panel) -> np.ndarray:
    out = np.full(p.shape, np.nan, dtype=np.float64)
    if p.n_steps > 20:
        out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
    return out


def main() -> None:
    cfg = cqe.load_config("research.yaml")
    panel = cqe.load_panel(cfg, table="ashare.kline.1d", adj_factor="ashare.adj_factor")
    can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=LIMIT_PCT)
    panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

    def weights_fn(p: cqe.Panel) -> np.ndarray:
        return cqe.backtest.top_k_weights(mom_20d(p), k=10, rebalance_every=5)

    bt = cqe.backtest.weights(weights_fn, panel, config=cfg, name=STRATEGY_NAME)
    bt.export(config=cfg)  # 全程统一传 cfg：自动按 cfg.report 算指标并直写 ./report/


if __name__ == "__main__":
    main()
```

### 1.3 临时快测单文件（不落 YAML、不污染导出目录）

```python
import numpy as np
import cq.engine as cqe

# 方式 A：纯内存 DataFrame（零外部依赖）
panel = cqe.Panel.from_df(df, adj_factor_col="adj_factor")

# 方式 B：直连本地 cq.data（不写 YAML 时用 EngineConfig 指定区间与数据源）
# panel = cqe.load_panel(cqe.EngineConfig(data=cqe.DataConfig(source="qmt"), backtest=cqe.BacktestConfig(start_date="2024-01-01", end_date="2024-12-31")), table="ashare.kline.1d")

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
    # usindex 已按美东 17:00 ET 入库、龙虎榜/机构已按 18:00 CST 入库，无需再传 offset；
    # usrate.1d.fred 为观测归属日 00:00 ET（非发布时间），须先按序列自行滞后后再挂载（负 offset 会触发 UserWarning，且不会被 check_lookahead 捕获）
    # .add_matrix("us", m_us)
    # .add_matrix("us_rate", fred_df_lagged)  # 无 symbol 列自动 M=1
    .add_event("lhb", df_lhb, align_by="day", tz="Asia/Shanghai", filter_symbols=True)  # 日线 open 撮合用 "day"；分钟线用 "asof"（早于 dates[0] 的事件挂到 step=0）
    .add_field("industry", df_ind)
)
# 手动组装主面板时可用：Panel.from_matrix(raw=m_raw, adj_factors=factors, tz="Asia/Shanghai", benchmark=m_bench)
# （adj_factors 支持 AdjustmentFactors / 稀疏事件表 DataFrame / (T, N) 矩阵；或日线开启 adj_from_pre_close=True）
```

> 配置模型（`EngineConfig` / `DataConfig` / `BenchmarkConfig` / `BacktestConfig` / `ReportConfig`）均支持 `from_dict / from_json(text) / from_yaml(text) / from_file(path)` 单入口，未知键立即 Fail-Fast；`EngineConfig` 仅包含 `data` / `backtest` / `report` 三段。顶层门面（`load_panel` / `factor.run` / `trigger.run` / `backtest.weights` / `backtest.strategy` / `BacktestRun.analyze` / `to_markdown` / `BacktestRun.to_json` / `to_html` / `export`）统一只接受 `Optional[EngineConfig]` 作为口径参数唯一入口（`FactorRun.to_json` / `TriggerRun.to_json` 仅接受 `path`/`indent`；`freq`/`tz`/`matching_mode`/`risk_free_rate`/`data_format` 均由 `config` 驱动，不再设散装覆盖参数亦不接受子配置对象直传；仅 `load_panel` 保留 `source=` 供多源交叉对比，`export` 保留 `directory=` 供显式分目录）。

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
    config=cfg,               # 统一读取 freq / tz / matching_mode（为 None 时默认 1d / panel.tz / open）
    horizons=(1, 5, 10, 20),
    quantiles=5,
    respect_tradable=True,
)
# 取数：fac.result（FactorResult，含 ic_summary / to_dict() / series_frame）
print(fac.to_markdown(config=cfg, title="20D Momentum"))
fac.to_json(path="report/factor.json")
fac.to_html(config=cfg, path="report/factor.html")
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
    config=cfg,               # 统一读取 tz / matching_mode（为 None 时默认 panel.tz / open）
    horizons=(1, 5, 10, 20),
    respect_tradable=True,
)
# 取数：trig.result（TriggerResult，含 horizon_stats / to_dict() / triggers / series_frame）
print(trig.to_markdown(config=cfg, title="5D Breakout"))
trig.to_json(path="report/trigger.json")
trig.to_html(config=cfg, path="report/trigger.html")
trig.export(config=cfg)  # 直接写入 cfg.report.dir；也可显式传目录 trig.export("./report/trigger", config=cfg)
```

---

## 5. 路线三：策略回测研究 (`cqe.backtest`，共享单一 Numba 撮合内核)

```python
cfg = cqe.EngineConfig(
    backtest=cqe.BacktestConfig(
        initial_cash=1_000_000.0,
        matching_mode="open",        # "open" | "close"
        commission_rate=0.0003,      # 双边等率手续费
        slippage=0.0002,             # 单边滑点比例（非 bps）
        max_volume_ratio=0.1,        # 单 Bar 最大成交量占比
        enable_t1=True,              # A 股自然日 T+1（非 A 股可设 False）
        freq="1d",
        tz=None,                     # None 时自动沿用 Panel.tz，否则 "UTC"
    )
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
# 归因：bt.metrics（惰性计算），首次导出/渲染传 config=cfg 自动按 cfg.report 计算并缓存，亦可手动重算：
metrics = bt.analyze(config=cfg)  # 亦支持传 EngineConfig(report=ReportConfig(risk_free_rate=0.02)) 或外部 benchmark=数组

# 报表与一键归档（全程统一传 config=cfg，name 写入 metadata.name 与标题）
# bt = cqe.backtest.weights(weights, panel, config=cfg, name="v1_ma_top10")
print(bt.to_markdown(config=cfg, title="20D Momentum Top-10"))
bt.to_json(config=cfg, path="report/report.json")
bt.to_html(config=cfg, path="report/report.html")
bt.export(config=cfg)  # 直接写入 cfg.report.dir；多路线并存时显式传目录 bt.export("./report/backtest", config=cfg)
```

---

## 6. 核心物理不变量与避坑红线
1. **原始价交割 + 除权自动调整 vs 快捷模式**：传入 `adj_factors` 或 `adj_from_pre_close=True` 时 `has_adj=True`，资金交割与盯市用 `open`/`close`/`ffill_close`、除权日自动扩股调均价并归一化 FIFO、指标/信号用 `adj_*`；两者均省略时走快捷模式，`has_adj=False` 零拷贝共享 `close` 且不触发除权扩股。
2. **防未来默认 `open` 撮合**：`t` 步信号/挂单默认在 `t+1` 开盘成交，执行期估值回退 `ffill_close[t-1]` 绝不偷看 `close[t]`。
3. **A 股自然日 T+1**：按 `tz` 时区自然日切换解冻可卖持仓，日内分钟线同日买入不可同日卖出。
4. **先卖后买**：同 Bar 先执行全部卖出释放现金，再按 `sym_idx` 升序买入。
5. **详细文档**：按需查阅仓库 `docs/`（`panel.md`、`signal.md`、`backtest.md`、`report.md`）。
