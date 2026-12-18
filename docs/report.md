# 绩效分析、配置复用、明细导出与多受众报表 (`config` / `metrics` / `report`)

`cq.engine` 采用**三层物理分层**与**配置单一事实来源（SSOT）**设计：

1. **摘要层（Summary）**：通过各路线运行句柄（`FactorRun` / `TriggerRun` / `BacktestRun`）统一调用：
   - **Markdown**：`run.to_markdown(config=..., path=..., title=...)`，面向 AI Agent 对话与终端阅读；
   - **JSON**：`run.to_json(path=..., indent=2)`，固定顶层信封 `{"schema_version": "2.0", "report_type": "backtest" | "factor" | "trigger", "created_at_utc": "...", "summary": <to_dict()>}`（严格 `allow_nan=False`）；
   - **HTML**：`run.to_html(config=..., path=..., title=...)`，单文件离线自包含多 Tab 交互式报告（Tab 1 为类 Markdown 高密度文本表格摘要页，其余 Tab 含内联 SVG 折线/柱状/直方图/散点图与月度热力图，内联零依赖原生 JS 实现联动十字准星、Tooltip、对数/线性切换、Light/Dark 主题切换与表头排序，零 CDN 依赖）。
2. **明细层与原始数据导出（全支持 CSV / JSON / Parquet）**：
   - 均以底层紧凑 NumPy 数组 + 惰性 `pl.DataFrame` 提供（含 `timestamp` UTC 毫秒与 `datetime` 时区格式化双列）：`bt.result.trades`、`bt.result.equity_frame`（含 `holding_count`、`top5_weight`）、`bt.result.positions`（非零持仓明细）、`bt.metrics.round_trips`、`fac.result.series_frame`（含 `q1..qN_cum_return`）、`trig.result.triggers`、`trig.result.series_frame`。
   - `Panel.matrix_to_frame(matrices, drop_nan=True, drop_zero=False, float_dtype="float64", tz="UTC")` 可将任意 `(T, N)` 矩阵一键转为与 `cq.data.write` 兼容的标准长表。
3. **归档层（Bundle）**：
   - `run.export(directory, config=..., data_format="csv" | "json" | "parquet", ...)` 一键落盘摘要三件套 + 全量明细文件（`FactorRun.export` 支持可选 `raw_factor` 导出紧凑 `factor.parquet`）。

---

## 1. 统一配置中心 (`cq.engine.config`)

`BacktestConfig`、`MetricsConfig`、`ReportConfig` 与顶层聚合根 `EngineConfig` 均支持 `to_dict / from_dict`、`to_json / from_json`（文本）、`to_yaml / from_yaml`（文本）与 `from_file`（按 `.json/.yaml/.yml` 加载文件，零路径猜测，未知键立即 Fail-Fast）：

```python
import cq.engine as cqe

eng_cfg = cqe.EngineConfig(
    backtest=cqe.BacktestConfig(initial_cash=1_000_000.0, tz="Asia/Shanghai"),
    metrics=cqe.MetricsConfig(risk_free_rate=0.02, exit_timing_steps=10, split_date="2024-01-01"),
    report=cqe.ReportConfig(
        theme="light",
        rolling_window=60,
        bt_trades=True,   # 按大类（Tab 级）bool 开关控制
        bt_periods=False,
    ),  # 或 ReportConfig.compact(theme="dark")
)
eng_cfg.to_yaml("configs/exp01.yaml")
loaded = cqe.EngineConfig.from_file("configs/exp01.yaml")
```

---

## 2. 绩效分析 (`bt.metrics` / `bt.analyze`)

默认全部扩展项全开（MFE 捕获效率、Exit Timing 卖出时机、标的盈亏归因榜、分年/分月收益表）。直接访问 `bt.metrics` 使用默认 `MetricsConfig()` 惰性计算并缓存；需要自定义参数或外部基准时调用 `bt.analyze(...)`（`freq` / `tz` 缺省时自动继承 `bt.result.config`）：

```python
metrics = bt.analyze(
    config=cqe.MetricsConfig(
        risk_free_rate=0.0,
        split_date="2024-01-01",  # 可选样本内外 (IS/OOS) 切分日期
    ),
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
| **仓位与摩擦** | `avg_exposure`, `max_exposure`, `avg_holding_count`, `avg_top5_weight`, `avg_daily_turnover`, `annualized_turnover`, `total_fees`, `fee_to_gross_profit`, `avg_fee_per_trade`, `unrealized_pnl`, `execution_stats` | 严格满足会计闭环，并记录每日持股广度、前 5 集中度与不可交易/整手/现金/量比拦截次数。 |
| **Numba FIFO 统计** | `n_closed_trades`, `n_wins`, `n_losses`, `n_breakeven`, `win_rate`, `profit_factor`, `payoff_ratio`, `avg_trade_return`, `median_trade_return`, `avg_win_return`, `avg_loss_return`, `avg_holding_steps`, `avg_win_holding_steps`, `avg_loss_holding_steps`, `max_consecutive_wins`, `max_consecutive_losses`, `total_realized_pnl` | `O(M)` 单趟 FIFO 配对（除权自动归一化至后复权口径，双边精准分摊手续费）；`round_trips` 惰性输出逐回合表。 |
| **交易质量与归因** | `avg_trade_efficiency`, `median_trade_efficiency`, `exit_timing`, `symbol_attribution` | MFE 捕获效率、平仓后 1..K 步走势评估、标的盈亏贡献榜（按 `realized_pnl` 降序）。 |
| **基准归因** | `benchmark_metrics`：`benchmark_return`, `benchmark_annualized_return`, `excess_return`, `excess_annualized_return`, `alpha`, `beta`, `tracking_error`, `information_ratio`, `excess_win_rate`, `excess_max_drawdown`, `upside_capture`, `downside_capture` | 存在基准时自动计算（含上/下行捕获率），基准常数或缺失时安全退化。 |
| **分期与验证** | `yearly_returns`, `monthly_returns`, `is_oos_summary`, `warnings` | 支持可选 `split_date` 样本内外 (IS vs OOS) 对比与自动诊断告警。 |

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

# 3. 一键实验归档（摘要 3 件套 + 明细 CSV/JSON/Parquet + 可选原始因子/每日持仓）
bt_files = bt.export("artifacts/exp01/bt", data_format="parquet")
fac_files = fac.export("artifacts/exp01/factor", data_format="parquet", raw_factor=score)
trig_files = trig.export("artifacts/exp01/trigger", data_format="parquet")
```
