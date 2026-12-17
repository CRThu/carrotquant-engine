# 绩效分析、基准归因与双受众报表 (`metrics` / `report`)

`cq.engine` 将数值绩效计算（`cq.engine.metrics`）与报表渲染（`cq.engine.report`）解耦，同时服务两类受众：

- **AI Agent / 自动化研究闭环**：`analyze_backtest(res).to_dict()`（严格 JSON 安全）+ `backtest_to_markdown(res)` / `signal_to_markdown(sig_res)`（紧凑表格与诊断告警）；
- **人类复核**：`backtest_to_html(res, path=...)` 与 `signal_to_html(sig_res, path=...)`（单文件离线 HTML，内联 SVG 曲线图与月度收益色块热力图，零 CDN/JS 依赖）。

---

## 1. 绩效分析 `analyze_backtest`

```python
import cq.engine as cqe

metrics = cqe.analyze_backtest(
    res,
    benchmark=None,            # 默认透传 res.benchmark；也可外部覆盖 (T,) 基准价格序列
    risk_free_rate=0.0,        # 年化无风险利率
    freq=None,                 # 显式周期（默认继承 res.config['freq']，缺省 '1d'）
    annualization_factor=None, # 可选显式年化因子（传入时覆盖 freq 映射）
    tz=None,                   # 分年/分月归属与日期展示时区（默认继承 res.config['tz']，缺省 'UTC'）
)

data = metrics.to_dict()       # 严格 JSON 安全（NaN/Inf 转 None）
```

### 核心指标与边界保护

| 类别 | 指标 | 说明 |
| :--- | :--- | :--- |
| **收益与风险** | `total_return`, `annualized_return`, `annualized_volatility`, `sharpe_ratio`, `sortino_ratio`, `calmar_ratio` | 自动保护单 Bar、零波动、破产（`equity <= 0` 时 `annualized_return = -1.0`）等极端边界。 |
| **回撤元信息** | `max_drawdown`, `max_drawdown_start`, `max_drawdown_end`, `max_drawdown_recovery_steps`, `drawdown_series` | 精确记录最大回撤起止日期与修复所需步数（未修复时为 `None`）。 |
| **Numba FIFO 统计** | `n_closed_trades`, `win_rate`, `profit_factor`, `max_consecutive_losses`, `total_realized_pnl` | `O(M)` 单趟 FIFO 配对，精确按比例分摊开仓与平仓双边手续费。 |
| **基准归因** | `benchmark_metrics["benchmark_return"]`, `benchmark_metrics["benchmark_annualized_return"]`, `benchmark_metrics["excess_return"]`, `benchmark_metrics["excess_annualized_return"]`, `benchmark_metrics["alpha"]`, `benchmark_metrics["beta"]`, `benchmark_metrics["information_ratio"]`, `benchmark_metrics["excess_max_drawdown"]` | 嵌套在 `metrics.benchmark_metrics` 字典中（`metrics.to_dict()["benchmark"]`）；存在基准时自动计算，基准常数或缺失时安全退化。 |
| **分期与告警** | `yearly_returns`, `monthly_returns`, `warnings` | 自动检测无成交、样本过短、高换手、未修复回撤与破产风险。 |

---

## 2. 报表渲染 (`backtest_to_markdown` / `backtest_to_html` / `signal_to_markdown` / `signal_to_html`)

```python
import cq.engine as cqe

# 1. Agent 友好的 Markdown 报告（回测 & 信号）
md = cqe.backtest_to_markdown(res, metrics, title="Top-10 Momentum Strategy")
sig_md = cqe.signal_to_markdown(sig_res, title="Momentum Factor")
print(md)

# 2. 人类复核用的单文件离线 HTML（内联 SVG 净值/基准曲线、回撤面积图、月度热力图）
html = cqe.backtest_to_html(res, metrics, path="reports/momentum.html", title="Top-10 Momentum")

# 3. 信号分析离线 HTML（支持 continuous 连续因子与 discrete 离散触发双模式）
sig_html = cqe.signal_to_html(sig_res, path="reports/signal.html", title="Momentum Factor")
```
