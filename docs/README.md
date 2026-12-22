# CarrotQuant Engine (`cq.engine`) API 文档导航

面向 Agent 信号发掘、轻量策略回测与报表生成的防未来研究引擎。

顶层按**三条独立研究路线**收敛为统一单入口门面（`cqe.factor` / `cqe.trigger` / `cqe.backtest`），返回对应运行句柄（`FactorRun` / `TriggerRun` / `BacktestRun`），统一通过 `.result`（回测另含 `.metrics` / `.analyze(...)`）取数、`.to_markdown()` / `.to_json()` / `.to_html()` 渲染报表、`.export(...)` 一键归档。

## 文档目录

- [数据面板与平行多数据源 (`panel.md`)](panel.md)：`Panel`、`Matrix`、`EventTable`、`FieldTable`、`infer_limit_masks` 及 `add_matrix` / `add_event` / `add_field` 链式接入方式。
- [信号生成、防未来自检与统计评估 (`signal.md`)](signal.md)：向量化自检 `check_lookahead`、循环状态机 `generate_signal` / `SignalContext`、连续因子 `cqe.factor.run(...) -> FactorRun` 与离散触发 `cqe.trigger.run(...) -> TriggerRun`。
- [双路线回测引擎 (`backtest.md`)](backtest.md)：统一配置 `BacktestConfig`、共享 Numba 撮合内核（`kernel.py`）、`cqe.backtest.weights`（配套 `top_k_weights` / `signals_to_weights`）、`cqe.backtest.strategy`（`BarContext`）与 `BacktestRun` / `BacktestResult`。
- [绩效分析、配置复用与多受众报表 (`report.md`)](report.md)：`EngineConfig` / `DataConfig` / `BenchmarkConfig` / `BacktestConfig` / `ReportConfig`、`load_config` / `load_panel`、`bt.metrics` / `bt.analyze(...)`（`PerformanceMetrics`）以及句柄 `.to_markdown()` / `.to_json()` / `.to_html()` / `.export(...)`。

## 模块分层（严格单向依赖）

```text
time_utils.py -> config.py
              -> tables.py / panel_ops.py -> matrix.py -> panel.py -> context.py -> signal/{common,factor,trigger}.py / strategy.py
                                                                                  -> guard.py
config.py + panel.py -> io.py (lazy import cq.data)
config.py + panel.py + result.py -> kernel.py -> weights.py / strategy.py
                                              -> metrics/{fifo,attribution,core}.py -> report/backtest.py
                                    (signal/factor.py  ------------------------------> report/factor.py)
                                    (signal/trigger.py ------------------------------> report/trigger.py)
io / signal / weights / strategy / metrics / report -> api.py (factor / trigger / backtest + Run handles) -> __init__.py
```
