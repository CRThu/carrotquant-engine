# CarrotQuant Engine (`cq.engine`) API 文档导航

面向 Agent 信号发掘、轻量策略回测与报表生成的防未来研究引擎。

## 文档目录

- [数据面板与三模态对接 (`panel.md`)](panel.md)：`Panel`、`EventTable`、`FieldTable`、`infer_limit_masks` 及与 `cq.data`（`timeseries` / `events` / `fields`）的零胶水接入方式。
- [信号生成、防未来自检与统计评估 (`signal.md`)](signal.md)：`check_lookahead`、`generate_signal` / `SignalContext`、`analyze_signal` / `SignalResult`（连续因子与离散触发双模态）。
- [双路线回测引擎 (`backtest.md`)](backtest.md)：共享 Numba 撮合内核与 `BacktestConfig`（`kernel.py`）、路线 A 权重回测（`weights.py`：`backtest_weights` / `top_k_weights` / `signals_to_weights`）、路线 B 事件策略（`strategy.py`：`backtest_strategy` / `BarContext`）与 `BacktestResult`。
- [绩效分析与双受众报表 (`report.md`)](report.md)：`analyze_backtest` / `PerformanceMetrics`（含 Numba FIFO 交易统计、基准 Alpha/Beta/IR、分年分月收益）与 `backtest_to_markdown` / `backtest_to_html` / `signal_to_markdown` / `signal_to_html`。

## 模块分层（严格单向依赖）

```text
time_utils.py -> tables.py -> panel.py -> context.py -> signal.py / strategy.py
                                       -> guard.py
                                       -> kernel.py -> weights.py / strategy.py
                                                    -> metrics.py -> report.py
                                       (signal.py -----------------> report.py)
```
