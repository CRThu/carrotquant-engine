# CarrotQuant Engine (`cq.engine`)

面向 **AI Agent 自动化信号发掘、轻量防未来策略回测与双受众报表生成** 的高性能量化研究引擎。

## 核心特性

- **零拷贝对接 `cq.data`（零硬依赖）**：`Panel.from_matrix()` 通过鸭子类型直接零拷贝复用 `cq.data.MatrixData` 的底层 NumPy 数组，同时内置 `EventTable`（1:N 离散事件）与 `FieldTable`（静态属性/行业分类），完整覆盖 `timeseries` / `events` / `fields` 三模态。
- **双轨防未来函数护城河**：
  - 向量化信号/权重函数：`check_lookahead(fn, panel)` 自动抽样截断前缀校验，拦截隐蔽未来函数；
  - 循环状态机/策略回调：`SignalContext` 与 `BarContext` 共享 `[:step+1]` 零拷贝只读物理切片，默认 `matching_mode="open"`（`t` 步信号 `t+1` 开盘成交）。
- **信号生成与统计评估 (`analyze_signal`)**：支持连续因子（IC/RankIC/ICIR、分层收益与单调性、多空净值与夏普、换手/覆盖率）与离散事件（触发统计、多期远期收益/胜率/盈亏比、持仓窗口 MAE/MFE）。
- **共享 Numba 撮合内核的双路线回测**：
  - `backtest_weights(weights, panel)`：全市场目标权重矩阵单趟 Numba 回测（`0.0=清仓`、`NaN=Hold`、`normalize=False` 超仓保护，配套 `top_k_weights` 与 `signals_to_weights`）；
  - `backtest_strategy(on_bar, panel)`：事件循环策略回测，与权重回测共享同一 `execute_trade_jit` 内核（费率、最低佣金、印花税、滑点、整手与零股清仓、非对称涨跌停掩码、量比上限、自然日 T+1 解冻），两条路线口径 100% 一致。
- **双受众报表输出**：
  - Agent 友好：`to_dict()`（严格 JSON 安全）与 `to_markdown()` / `backtest_to_markdown()` / `signal_to_markdown()`（紧凑表格 + 自动诊断告警）；
  - 人类复核：`backtest_to_html()` / `signal_to_html()` 生成纯内联 SVG 曲线图与月度收益热力图的单文件离线 HTML，零外部 CDN/JS 依赖。

## 快速上手

```python
import numpy as np
import cq.engine as cqe

# 1. 构建 Panel（支持 cq.data.MatrixData 或 Polars DataFrame）
panel = cqe.Panel.from_df(df)

# 2. 定义向量化因子并做防未来自检（直接接收全量输出，无需重复计算）
def mom5(p: cqe.Panel) -> np.ndarray:
    out = np.full(p.shape, np.nan)
    if p.n_steps > 5:
        out[5:] = p.adj_close[5:] / p.adj_close[:-5] - 1.0
    return out

score = cqe.check_lookahead(mom5, panel)

# 3. 信号统计评估
sig_res = cqe.analyze_signal(score, panel, horizons=(1, 5, 10))
print(sig_res.to_markdown())

# 4. 目标权重回测与报表生成
weights = cqe.top_k_weights(score, k=10, rebalance_every=5)
bt_res = cqe.backtest_weights(weights, panel, initial_cash=1_000_000.0)
metrics = cqe.analyze_backtest(bt_res)
print(cqe.backtest_to_markdown(bt_res, metrics))
cqe.backtest_to_html(bt_res, metrics, path="report.html")
```

## 性能基准

全市场 `T=250 × N=5000`（1,250,000 cells，Numba JIT 预热后 5 次运行中位数；参考环境：Intel Core i7-4770HQ @ 2.20GHz / Python 3.12 / Windows；复现：`uv run python examples/benchmark.py`）：

| 场景 | 向量化路线 | 循环路线 |
| :--- | ---: | ---: |
| 信号 — 空载 | 94,697.9M cells/s | 347.4M cells/s |
| 信号 — 简单（20D 动量） | 113.3M cells/s | 123.1M cells/s |
| 回测 — 空载 | 181.4M cells/s | 244.2M cells/s |
| 回测 — 简单（5D Top-20） | 154.0M cells/s | 51.4M cells/s |

## 文档与测试

- 完整 API 手册见 [`docs/README.md`](docs/README.md)（`panel.md`、`signal.md`、`backtest.md`、`report.md`）。
- AI Agent 速查 Skill 见 [`skills/cqengine/SKILL.md`](skills/cqengine/SKILL.md)。
- 示例与基准脚本：[`examples/run_backtest_demo.py`](examples/run_backtest_demo.py)、[`examples/cqdata_integration_demo.py`](examples/cqdata_integration_demo.py)、[`examples/benchmark.py`](examples/benchmark.py)。
- 运行全量测试：

```bash
uv run pytest
```
