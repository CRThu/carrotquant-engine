# 绩效分析、配置复用、明细导出与多受众报表 (`config` / `metrics` / `report`)

`cq.engine` 采用**三层物理分层**与**配置单一事实来源（SSOT）**设计：

1. **摘要层（Summary）**：通过各路线运行句柄（`FactorRun` / `TriggerRun` / `BacktestRun`）统一调用：
   - **Markdown**：`run.to_markdown(config=..., path=..., title=...)`，面向 AI Agent 对话与终端阅读；
   - **JSON**：`run.to_json(config=..., path=..., indent=2)`（`BacktestRun` 支持传 `config=` 对齐指标口径），统一 4 段顶层信封（`schema: "1.0"`，严格 `allow_nan=False`，基础类型一维数组单行内联且保留全量浮点精度）：
     ```jsonc
     {
       "metadata": {"version": {"schema": "1.0", "engine": "2.6.1"}, "type": "backtest", "name": "...", "created_at": "...", "start": "...", "end": "...", "n_steps": 1212, "n_symbols": 5, "tz": "Asia/Shanghai", "config": {...}},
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
   - `run.export(directory=None, config=..., name=None, ...)`：支持直接传 `directory`（按调用方字面路径/CWD 解析，不做占位符展开），或传 `EngineConfig` 落盘至 `report.dir`（相对路径以配置文件所在目录为锚点，纯内存 `EngineConfig` 回退 CWD；支持 `{name}` / `{type}` 白名单占位符与 `{{` / `}}` 字面量转义，未知占位符、缺失 `name` 或引用 `{name}` 时的路径穿越字符立即 Fail-Fast），归档完整摘要（`report.md`/`json`/`html`）与全部明细表（`data_format` 唯一取自 `report.data_format`，默认 `parquet`；`FactorRun.export` 默认自动附带原始因子 `factor.parquet`，大面板可传 `save_raw=False` 关闭）。
   - 顶层门面（`load_panel`、`cqe.factor.run`、`cqe.trigger.run`、`cqe.backtest.weights` / `strategy`、`BacktestRun.analyze`、`to_markdown`、`BacktestRun.to_json`、`to_html`、`export`）统一只接受 `Optional[EngineConfig]` 作为口径参数唯一入口（`FactorRun.to_json` / `TriggerRun.to_json` 仅接受 `path`/`indent`；`freq`/`tz`/`matching_mode`/`risk_free_rate`/`data_format` 不再提供散装覆盖参数，亦不接受子配置对象直传）；`load_panel` 保留 `source=` 供多源交叉对比；`BacktestRun` 未显式调用 `analyze()` 时自动按传入的 `config.report.risk_free_rate` 计算并缓存绩效指标（显式 `analyze()` 后锁定结果不被后续渲染/导出覆盖）。

---

## 1. 统一配置中心与可选数据加载 (`cq.engine.config` / `cq.engine.io`)

`DataConfig`（含可选 `BenchmarkConfig`）、`BacktestConfig`、`ReportConfig` 与顶层 3 段聚合根 `EngineConfig` 均支持 `to_dict / from_dict`、`to_json / from_json`（文本）、`to_yaml / from_yaml`（文本）与 `from_file`（按 `.json/.yaml/.yml` 加载文件，零路径猜测，未知键立即 Fail-Fast）。路径锚定规则：经 `from_file` / `load_config` 加载的配置会自动记录内部 `_base_dir`（不参与序列化与比较），`data.cqdata_config` 与 `report.dir` 中的相对路径均以**配置文件所在目录**为锚点解析（纯内存构造回退 CWD，绝对路径原样保留）；显式传入 `run.export(directory=...)` 时保持字面路径（相对 CWD，不展开占位符）。`report.dir` 支持 `{name}` 与 `{type}`（`"backtest"` / `"factor"` / `"trigger"`）白名单占位符，字面量花括号使用 `{{` / `}}` 转义；仅当实际引用 `{name}` 时校验 `name` 非空且不为 `.`/`..`、不以 `.` 结尾且不含 `/`, `\` 及 Windows 非法文件名字符。顶层提供 `cqe.load_config(path=None)`（显式路径优先，未传则读取环境变量 `CQENGINE_CONFIG`）与可选 `cqe.load_panel(cfg, ...)`（函数内延迟导入 `cq.data`，直接读取 YAML 中的主表、复权、基准与起止日期，并读取 `metadata.json["timezone"]` 写入 `Panel.tz`，自动透传给回测与指标）：

```python
import cq.engine as cqe

eng_cfg = cqe.EngineConfig(
    data=cqe.DataConfig(
        cqdata_config="D:/QuantProd/config/cqdata.yaml",  # 可选，留空则不调用 cq.data.configure()，沿用 cq.data 既有配置（已设 CQDATA_CONFIG 时自动加载，否则使用默认配置）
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
        dir="./report",
        data_format="parquet",
        theme="light",
        risk_free_rate=0.02,
        rolling_window=60,
    ),
)
eng_cfg.to_yaml("research.yaml")
loaded = cqe.load_config("research.yaml")

# 单版本策略自包含导出（全程统一传 config=loaded，首次导出自动按 loaded.report 算指标并直写 ./report/）
# bt = cqe.backtest.weights(weights, panel, config=loaded, name="v1_mom10_top2")
# bt.export(config=loaded)  # 直接写入 ./report/report.{json,md,html} 及明细

# 若需同目录多源交叉比对，显式传入分源目录避免覆盖
for src_name in ("qmt", "baostock"):
    panel = cqe.load_panel(
        loaded,
        table="ashare.kline.1d",
        adj_factor="ashare.adj_factor",
        source=src_name,
    )
    can_buy, can_sell = cqe.infer_limit_masks(panel)
    panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)
    # bt = cqe.backtest.weights(weights, panel, config=loaded, name=f"ma_top10/{src_name}")
    # bt.export(f"./report/{src_name}", config=loaded)
```

---

## 2. 绩效分析 (`bt.metrics` / `bt.analyze`)

默认全部扩展项全开（MFE 捕获效率、Exit Timing 卖出时机、标的盈亏归因榜、分年/分月收益表）。直接访问 `bt.metrics` 使用默认 `ReportConfig()` 惰性计算并缓存；需要自定义无风险利率或外部基准时调用 `bt.analyze(...)`（`freq` / `tz` 严格继承 `bt.result.config`）：

```python
metrics = bt.analyze(
    config=cqe.EngineConfig(report=cqe.ReportConfig(risk_free_rate=0.0)),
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
md = bt.to_markdown(config=cqe.EngineConfig(), title="Momentum Top-10")
js = bt.to_json(path="report/bt.json")
html = bt.to_html(config=cqe.EngineConfig(report=cqe.ReportConfig(theme="dark")), path="report/bt.html")

# 2. 连续因子报表与离散触发报表
fac_md = fac.to_markdown(title="Momentum Factor")
fac_js = fac.to_json(path="report/factor.json")
fac_html = fac.to_html(path="report/factor.html")

trig_md = trig.to_markdown(title="Breakout Trigger")
trig_js = trig.to_json(path="report/trigger.json")
trig_html = trig.to_html(path="report/trigger.html")

# 3. 一键实验归档（支持显式目录，或直接传 EngineConfig 落盘至 report.dir）
bt_files = bt.export("artifacts/exp01/bt", config=eng_cfg)
bt_files_cfg = bt.export(config=eng_cfg)  # 直接写入 eng_cfg.report.dir（不自动追加子目录）
fac_files = fac.export("artifacts/exp01/factor", config=eng_cfg, raw_factor=score)
trig_files = trig.export("artifacts/exp01/trigger", config=eng_cfg)
```
