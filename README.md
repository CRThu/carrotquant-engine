# CarrotQuant Engine (`cq.engine`)

面向 **AI Agent 自动化信号发掘、轻量防未来策略回测与双受众报表生成** 的高性能量化研究引擎。

## 核心特性

- **零拷贝对接 `cq.data`（零硬依赖）**：`Panel.from_matrix()` 通过鸭子类型直接零拷贝复用 `cq.data.MatrixData` 的底层 NumPy 数组（可按需安装 `uv add "carrotquant-engine[data]"` 引入纯读版 `carrotquant-data`），同时内置平行二维 `Matrix`、`EventTable`（1:N 离散事件）与 `FieldTable`（静态属性/行业分类），统一覆盖多源平行矩阵、事件表与属性表。
- **双轨防未来函数护城河**：
  - 向量化信号/权重函数：`check_lookahead(fn, panel)` 自动抽样截断前缀校验，拦截隐蔽未来函数；
  - 循环状态机/策略回调：`SignalContext` 与 `BarContext` 共享 `[:step+1]` 零拷贝只读物理切片，默认 `matching_mode="open"`（`t` 步信号 `t+1` 开盘成交）。
- **三条独立研究路线与统一单入口 (`cqe.factor` / `cqe.trigger` / `cqe.backtest`)**：
  - `cqe.factor.run(score_or_fn, panel)`：连续横截面因子评估（同时支持矩阵或向量化函数 `fn(panel)`，函数默认自动防未来校验；返回 `FactorRun` / `FactorResult`）；
  - `cqe.trigger.run(sig_or_fn, panel)`：离散事件触发评估（对称支持矩阵或向量化函数 `fn(panel)`，函数默认自动防未来校验；返回 `TriggerRun` / `TriggerResult`）；
  - `cqe.backtest.weights(weights_or_fn, panel)` / `cqe.backtest.strategy(on_bar, panel)`：双实现共享同一 Numba `execute_trade_jit` 撮合内核（权重路线对称支持矩阵或函数 `fn(panel)` 并默认执行防未来校验；双边等率手续费、滑点、非对称涨跌停掩码、量比上限、自然日 T+1 解冻），返回 `BacktestRun`（含 `.result`、惰性 `.metrics` 与 `.analyze(...)`）。
- **统一 3 段配置复用 (`EngineConfig` / `load_config` / `load_panel`)**：`DataConfig`（含可选 `BenchmarkConfig`）、`BacktestConfig`、`ReportConfig`（合并导出、主题与无风险利率）与顶层 `EngineConfig` 集中管理，零冗余表字典或隐式默认市场，支持 `Panel.tz` 时区透传、双边等率极简手续费与 JSON/YAML 加载。
- **三层输出与多受众报表**：所有运行句柄统一提供 `.to_markdown()`、`.to_json()`、`.to_html()`（单文件离线多 Tab 交互式 HTML + 纯内联 SVG + 月度收益热力图 + Light/Dark 双主题，零 CDN 依赖）与 `.export(...)` 一键归档（摘要三件套 + CSV/JSON/Parquet 明细）。

## 快速上手

### 场景 A：临时快测（单文件，零配置）

```python
import numpy as np
import cq.engine as cqe

panel = cqe.Panel.from_df(df)

def mom5(p: cqe.Panel) -> np.ndarray:
    out = np.full(p.shape, np.nan)
    if p.n_steps > 5:
        out[5:] = p.adj_close[5:] / p.adj_close[:-5] - 1.0
    return out

fac = cqe.factor.run(mom5, panel, horizons=(1, 5, 10))  # 传函数默认自动 check_lookahead=True
print(fac.to_markdown(title="5D Momentum"))

score = mom5(panel)
weights = cqe.backtest.top_k_weights(score, k=10, rebalance_every=5)
bt = cqe.backtest.weights(weights, panel, config=cqe.EngineConfig(backtest=cqe.BacktestConfig(initial_cash=1_000_000.0)))
print(bt.to_markdown(title="Momentum Top-10"))
```

### 场景 B：策略版本自包含（`research.yaml` + 代码 + `./report/`）

每个策略版本目录独立维护一份 3 段 `research.yaml`（`data` / `backtest` / `report`，`report.dir: ./report`），代码、配置与报告三者内聚，换源、改区间或调参数无需改策略逻辑：

```python
import cq.engine as cqe

STRATEGY_NAME = "v1_ma_top10"
cfg = cqe.load_config("research.yaml")

panel = cqe.load_panel(cfg, table="ashare.kline.1d", adj_factor="ashare.adj_factor")
can_buy, can_sell = cqe.infer_limit_masks(panel)
panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

bt = cqe.backtest.weights(weights, panel, config=cfg, name=STRATEGY_NAME)
bt.export(config=cfg)  # 自动按 cfg.report 计算指标并直接写入 ./report/
```

完整可复制的 `research.yaml` 模板与三种工作流 SOP 见 [`skills/cqengine/SKILL.md`](skills/cqengine/SKILL.md)。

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
