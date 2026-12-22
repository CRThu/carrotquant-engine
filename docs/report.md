# 绩效分析、配置复用、明细导出与多受众报表 (`config` / `metrics` / `report`)

`cq.engine` 采用**三层物理分层**与**配置单一事实来源（SSOT）**设计：

1. **摘要层（Summary）**：通过各路线运行句柄（`FactorRun` / `TriggerRun` / `BacktestRun`）统一调用：
   - **Markdown**：`run.to_markdown(config=..., path=..., title=...)`，面向 AI Agent 对话与终端阅读；
   - **JSON**：`run.to_json(path=..., indent=2)`，统一 4 段顶层信封（`schema: "1.0"`，严格 `allow_nan=False`，基础类型一维数组单行内联且保留全量浮点精度）：
     ```jsonc
     {
       "metadata": {"version": {"schema": "1.0", "engine": "2.2.0"}, "type": "backtest", "name": "...", "created_at": "...", "start": "...", "end": "...", "n_steps": 1212, "n_symbols": 5, "tz": "Asia/Shanghai", "config": {...}},
       "metrics": {...},   // 纯标量指标（按域分组，零数组混杂，计数值严格为 int）
       "tables": {...},    // 二维表 ({columns, rows})、monthly (年->12月矩阵) 与 horizons (按持有期聚合)
       "warnings": []
     }
     ```
     注：`metadata.config` 仅保留该路线实际生效的计算参数（不拉入 `cqdata_config`、`report.dir`、`theme` 等本地 I/O 与渲染字段），确保多策略对比口径纯净。
   - **HTML**：`run.to_html(config=..., path=..., title=...)`，单文件离线自包含多 Tab 交互式报告（Tab 1 为类 Markdown 高密度文本表格摘要页，其余 Tab 含内联 SVG 折线/柱状/直方图/散点图与月度热力图，指标与表格与 Markdown 一一对应，含累计手续费曲线、平仓回合 MAE vs MFE 散点图、双向触发多空分色曲线，换手率统一单边口径；内联零依赖原生 JS 实现联动十字准星、Tooltip、对数/线性切换、Light/Dark 主题切换与表头排序，零 CDN 依赖）。
2. **明细层与原始数据导出（全支持 CSV / JSON / Parquet）**：
   - 均以底层紧凑 NumPy 数组 + 惰性 `pl.DataFrame` 提供（含 `timestamp` UTC 毫秒与 `datetime` 时区格式化双列）：`bt.result.trades`（含 `adj_factor`）、`bt.result.equity_frame`（含 `holding_count`、`top5_weight`、`cum_fees`、`gross_nav`）、`bt.result.positions`（非零持仓明细）、`bt.metrics.round_trips`（含 `mae`、`mfe`、`mfe_efficiency`）、`fac.result.series_frame`（含 `q1..qN_cum_return`）、`trig.result.triggers`、`trig.result.series_frame`（含 `long_count`、`short_count`）。
   - `Panel.matrix_to_frame(matrices, drop_nan=True, drop_zero=False, float_dtype="float64", tz="UTC")` 可将任意 `(T, N)` 矩阵一键转为与 `cq.data.write` 兼容的标准长表。
3. **归档层（Bundle）**：
   - `run.export(directory=None, config=..., data_format=None, name=None, ...)`：支持直接传 `directory`，或传 `EngineConfig` 自动按 `report.dir / (name 或 run.name 或默认类型子目录)` 归档完整摘要（`report.md`/`json`/`html`）与全部明细表（默认 `parquet`；`FactorRun.export` 默认自动附带原始因子 `factor.parquet`，大面板可传 `save_raw=False` 关闭）。
   - `cqe.factor.run` / `cqe.trigger.run` / `cqe.backtest.weights` / `cqe.backtest.strategy` 均支持可选 `name: str` 挂到 `Run` 句柄上，供 `.export(config=eng_cfg)` 自动拼接子目录与默认报告标题。

---

## 1. 统一配置中心与可选数据加载 (`cq.engine.config` / `cq.engine.io`)

`DataConfig`（含可选 `BenchmarkConfig`）、`BacktestConfig`、`ReportConfig` 与顶层 3 段聚合根 `EngineConfig` 均支持 `to_dict / from_dict`、`to_json / from_json`（文本）、`to_yaml / from_yaml`（文本）与 `from_file`（按 `.json/.yaml/.yml` 加载文件，零路径猜测，未知键立即 Fail-Fast）。顶层提供 `cqe.load_config(path=None)`（显式路径优先，未传则读取环境变量 `CQENGINE_CONFIG`）与可选 `cqe.load_panel(cfg, ...)`（函数内延迟导入 `cq.data`，直接读取 YAML 中的主表、复权、基准与起止日期，并读取 `metadata.json["timezone"]` 写入 `Panel.tz`，自动透传给回测与指标）：

```python
import cq.engine as cqe

eng_cfg = cqe.EngineConfig(
    data=cqe.DataConfig(
        cqdata_config="D:/QuantProd/config/cqdata.yaml",  # 可选，不填则复用 CQDATA_CONFIG
        source={
            "ashare.kline.1d": "qmt",
            "ashare.adj_factor": "qmt",
            "aindex.kline.1d": "qmt",
            "ashare.dragon_tiger": "eastmoney",  # 精确查表：loaded.data.source["ashare.dragon_tiger"]
        },  # 单源也可简写 source="qmt"；无 resolve/前缀回退
        benchmark=cqe.BenchmarkConfig(
            table="aindex.kline.1d",
            symbol="sh.000300",
        ),
    ),
    backtest=cqe.BacktestConfig(
        initial_cash=1_000_000.0,
        freq="1d",
        start_date="2023-01-01",
        end_date="2026-12-15",
    ),
    report=cqe.ReportConfig(
        dir="./outputs",
        data_format="parquet",
        theme="light",
        risk_free_rate=0.02,
        rolling_window=60,
    ),
)
eng_cfg.to_yaml("configs/research.yaml")
loaded = cqe.load_config("configs/research.yaml")  # 或设置 CQENGINE_CONFIG 后 cqe.load_config()

# 外部循环多源交叉比对 + 策略挂载 name 自动导出
STRATEGY_NAME = "ma_top10"
for src_name in ("qmt", "baostock"):
    panel = cqe.load_panel(loaded, source=src_name)
    can_buy, can_sell = cqe.infer_limit_masks(panel)
    panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)
    # bt = run_strategy(panel, loaded.backtest, name=f"{STRATEGY_NAME}/{src_name}")
    # bt.analyze(config=loaded.report)
    # bt.export(config=loaded)  # 自动写入 ./outputs/ma_top10/<src_name>/
```

---

## 2. 绩效分析 (`bt.metrics` / `bt.analyze`)

默认全部扩展项全开（MFE 捕获效率、Exit Timing 卖出时机、标的盈亏归因榜、分年/分月收益表）。直接访问 `bt.metrics` 使用默认 `ReportConfig()` 惰性计算并缓存；需要自定义无风险利率或外部基准时调用 `bt.analyze(...)`（`freq` / `tz` 严格继承 `bt.result.config`）：

```python
metrics = bt.analyze(
    config=cqe.ReportConfig(risk_free_rate=0.0),
    # 或直接传 risk_free_rate=0.02
    benchmark=None,               # 默认透传 bt.result.benchmark
)

data = metrics.to_dict()          # 扁平 JSON 安全字典（含 merged config）
rt_df = metrics.round_trips       # 惰性 FIFO 配对回合表（height == n_closed_trades）
```

### 核心指标清单

| 类别 | 指标 | 说明 |
| :--- | :--- | :--- |
| **收益与风险** | `total_return`, `annualized_return`, `annualized_volatility`, `downside_volatility`, `sharpe_ratio`, `sortino_ratio`, `calmar_ratio` | 自动保护单 Bar、零波动、破产（`equity <= 0` 时 `annualized_return = -1.0`）等边界。 |
| **尾部与胜率** | `daily_var_95`, `daily_cvar_95`, `daily_win_rate`, `monthly_win_rate`, `best_step_return`, `worst_step_return` | VaR/CVaR 采用带符号收益率口径（负数为亏）。 |
| **回撤元信息** | `max_drawdown`, `max_drawdown_start`, `max_drawdown_end`, `max_drawdown_recovery_steps`, `max_underwater_steps`, `drawdown_series`, `top_drawdowns` | 精确记录最大回撤起止日、修复步数、最长水下步数与 Top-5 历史最大回撤区间。 |
| **仓位与摩擦** | `avg_exposure`, `max_exposure`, `avg_holding_count`, `avg_top5_weight`, `avg_daily_turnover`, `annualized_turnover`, `total_fees`, `fee_to_gross_profit`, `avg_fee_per_trade`, `unrealized_pnl`, `execution_stats` | 严格满足会计闭环，并记录每日持股广度、前 5 集中度与不可交易/现金/量比拦截次数。 |
| **Numba FIFO 统计** | `n_closed_trades`, `n_wins`, `n_losses`, `n_breakeven`, `win_rate`, `profit_factor`, `payoff_ratio`, `avg_trade_return`, `median_trade_return`, `avg_win_return`, `avg_loss_return`, `avg_holding_steps`, `avg_win_holding_steps`, `avg_loss_holding_steps`, `max_consecutive_wins`, `max_consecutive_losses`, `total_realized_pnl` | `O(M)` 单趟 FIFO 配对（除权自动归一化至后复权口径，双边精准分摊手续费）；`round_trips` 惰性输出逐回合表。 |
| **交易质量与归因** | `avg_trade_efficiency`, `median_trade_efficiency`, `exit_timing`, `symbol_attribution` | MFE 捕获效率、平仓后 1..K 步走势评估、标的盈亏贡献榜（按 `realized_pnl` 降序）。 |
| **基准归因** | `benchmark_metrics`：`benchmark_return`, `benchmark_annualized_return`, `excess_return`, `excess_annualized_return`, `alpha`, `beta`, `tracking_error`, `information_ratio`, `excess_win_rate`, `excess_max_drawdown`, `upside_capture`, `downside_capture` | 存在基准时自动计算（含上/下行捕获率），基准常数或缺失时安全退化。 |
| **分期与告警** | `yearly_returns`, `monthly_returns`, `warnings` | 分年/月度绩效汇总与自动诊断告警（样本内外对比直接通过两段 `start_date`/`end_date` 运行）。 |

---

## 3. 报表渲染与一键归档

```python
# 1. 回测报表（自动带入 bt.result + bt.metrics）
md = bt.to_markdown(config=cqe.ReportConfig(), title="Momentum Top-10")
js = bt.to_json(path="reports/bt.json")
html = bt.to_html(config=cqe.ReportConfig(theme="dark"), path="reports/bt.html")

# 2. 连续因子报表与离散触发报表
fac_md = fac.to_markdown(title="Momentum Factor")
fac_js = fac.to_json(path="reports/factor.json")
fac_html = fac.to_html(path="reports/factor.html")

trig_md = trig.to_markdown(title="Breakout Trigger")
trig_js = trig.to_json(path="reports/trigger.json")
trig_html = trig.to_html(path="reports/trigger.html")

# 3. 一键实验归档（支持显式目录，或直接传 EngineConfig 自动按 name 落盘）
bt_files = bt.export("artifacts/exp01/bt", data_format="parquet")
bt_files_cfg = bt.export(config=eng_cfg)  # 写入 eng_cfg.export.dir / (bt.name 或 "backtest")
fac_files = fac.export("artifacts/exp01/factor", data_format="parquet", raw_factor=score)
trig_files = trig.export("artifacts/exp01/trigger", data_format="parquet")
```
