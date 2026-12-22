# 双路线回测引擎与共享撮合内核 (`cqe.backtest`)

`cq.engine` 在 `cqe.backtest` 命名空间下提供两种并列的一等公民回测实现，底层共享同一套 Numba 单笔撮合内核 (`execute_trade_jit`)、同一套执行期权益估值口径与先卖后买规则，返回统一的 `BacktestRun` 句柄，确保两种实现在相同策略下结果 **100% 一致**：

- **实现 A（向量化目标权重）**：`cqe.backtest.weights(weights_or_fn, panel, config=...)`，支持直接传入目标权重矩阵或向量化函数 `fn(panel) -> weights`（函数默认启用 `check_lookahead=True`），适合横截面选股、多因子 Top-K 轮动、定期调仓组合（配套 `cqe.backtest.top_k_weights` 与 `cqe.backtest.signals_to_weights`）。
- **实现 B（事件循环策略）**：`cqe.backtest.strategy(on_bar, panel, config=...)`，通过 `BarContext`（与 `SignalContext` 共享 `cq.engine.context._BaseStepContext` 只读隔离基类）提供物理 `[:step+1]` 只读隔离，适合移动止损、持仓冷却期、分批加减仓、事件触发等路径依赖策略。

---

## 1. 共享撮合与会计契约

两条路线均遵循以下统一物理规则：

| 规则项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `matching_mode` | `"open"` | `"open"`：`t` 步信号/下单在 `t+1` 开盘按原始 `panel.open[t+1]` 成交（默认防未来）；`"close"`：当步按原始 `panel.close[t]` 成交。 |
| 成交价与估值价 | 原始价（含除权权益调整） | 资金交割、持仓成本与净值盯市统一使用原始价（`open`/`close`/`ffill_close`）；当 `Panel.has_adj=True` 时，开盘前自动按复权因子跃变调整持仓股数与均价（红利再投资 + 送转拆股等价扩股）并在 FIFO 配对时归一化；`adj_*` 仅用于计算信号与指标。 |
| 执行期权益估值 | 无未来回退 | `"open"` 模式下，持仓估值优先取 `open[t]`，缺失/停牌回退 `ffill_close[t-1]`（绝不偷看 `close[t]`）；`"close"` 模式优先取 `close[t]`，回退 `ffill_close[t]`；若历史收盘均缺失则回退至持仓成本 `avg_costs`，杜绝假净值暴跌。 |
| 执行顺序 | 先卖后买 | 同 Bar 内先执行所有卖出/减仓释放现金，再按 `sym_idx` 升序执行买入/加仓。 |
| 费率与滑点 | 万三 / 万二 | 双边等率 `commission_rate=0.0003`、`slippage=0.0002`（买加卖减）。极小额卖出若费用超过账户现金与卖出所得之和，实收费用封顶为 `cash + notional` 以保证现货现金非负。 |
| `enable_t1` / `tz` | `True` / `None` | 按 `tz` 时区自然日切换解冻 `available_positions[:] = positions[:]`（`tz=None` 时沿用 `Panel.tz`，缺失才 `"UTC"`）；日内分钟线当日买入严格受 T+1 限制，次日可卖。 |
| `freq` / `BacktestConfig` | `"1d"` | 全部回测参数统一收口于 `BacktestConfig` 单入口（支持 `from_dict`/`from_json`/`from_yaml`/`from_file`），通过显式 `freq` 指定数据周期（零步长猜测）。 |
| `can_buy` / `can_sell` | `Panel` 掩码 | 买入校验 `can_buy[t, i]`，卖出校验 `can_sell[t, i]`，支持一字涨跌停非对称成交限制。 |
| `max_volume_ratio` | `0.1` | 单 Bar 最大成交股数不超过 `volume[t, i] * max_volume_ratio`（`volume == 0` 时不可成交）；若 `Panel.volume` 为 `None` 或设为 `0` 则不限制。 |
| 单边换手率 `turnover` | `0.5 * 成交额 / 执行期权益` | 100% 全仓换股记为 `1.0`。 |

---

## 2. 实现 A：`cqe.backtest.weights`（向量化目标权重回测）

### 2.1 `NaN` vs `0.0` 语义契约与超仓保护

- `weights[t, i] == 0.0`：**主动清仓**至 0 股；
- `weights[t, i] == NaN`（或整行全 `NaN`）：**不调仓（Hold）**，维持当前持仓不变，天然支持周频/月频/事件触发调仓；
- `weights[t, i] > 0.0`：目标占执行期总权益的比例（现货多头，拒绝负权重与 `inf`）；
- `normalize=False`（默认）：若任意调仓行有限权重之和 `> 1.0 + 1e-6`，立即抛出 `ValueError`；显式传 `normalize=True` 时按比例缩放至 `1.0`。

### 2.2 常用工具函数与示例

```python
import cq.engine as cqe

# 1. 因子得分 -> 每 5 日调仓的 Top-10 等权目标权重（非调仓日自动填 NaN）
score = panel.adj_close / panel.adj_close[0]  # 示例得分（实盘请用无未来因子 + check_lookahead）
weights = cqe.backtest.top_k_weights(score, k=10, rebalance_every=5, ascending=False)

# 2. 离散/布尔信号 -> 等权目标权重（整行全 NaN 保持 Hold）
# weights = cqe.backtest.signals_to_weights(signals, max_positions=20)

# 3. 执行回测（缺省使用 EngineConfig() 默认值；传入 fn(panel) 时默认启用防未来校验），返回 BacktestRun 句柄
cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(initial_cash=1_000_000.0, matching_mode="open"))
bt = cqe.backtest.weights(weights, panel, config=cfg, normalize=False)
print(bt.result.total_return, bt.result.n_trades, bt.result.total_fees)
print(bt.result.trades.head())
print(bt.to_markdown(title="Top-10"))
bt.export("artifacts/bt", config=cqe.EngineConfig(report=cqe.ReportConfig(data_format="parquet")))
```

---

## 3. 实现 B：`cqe.backtest.strategy` 与 `BarContext`

### 3.1 `BarContext` 核心属性与方法

所有数组视图均为零拷贝只读（`writeable=False`）且截断至 `[:step+1]`（axis 0 为时间，axis 1 为标的，`[-1]` 取当前步，`[-20:]` 取最近 20 步）：

- **时间与标的**：`step`、`timestamp`、`dates`、 `symbols`、`n_symbols`、`symbol_idx(symbol)`
- **行情与掩码 `[:step+1]` 只读视图**：`open/high/low/close`、`adj_open/adj_high/adj_low/adj_close`、`volume`、`amount`、`can_buy`、`can_sell`
- **统一多维索引**：`ctx[col]` / `ctx[col, time]` / `ctx[col, time, symbol]`（覆盖内置列与 `extra`，如 `ctx["pe", -1]`、`ctx["close", -1, "sh.600000"]`、`ctx["adj_close", -20:, "sh.600000"]`）
- **平行容器（与 `Panel` 完全对称的只读代理）**：`ctx.matrix[name]`（`[:step+1]` 只读 `Matrix`）、`ctx.events[name]`（`[:step+1]` 截断只读 `EventTable`，支持 `.at(-1)` / `.at_symbol(-1, sym)` / `.df` / `.query()`）、`ctx.fields[name]`（只读 `FieldTable`）
- **账户只读状态**：`cash`、`portfolio_value`、`positions`、`available_positions`、`avg_costs`、`position(symbol)`、`available_position(symbol)`
- **自定义状态**：`state: dict`
- **下单方法**（`symbol` 支持代码 `str` 或索引 `int`）：
  - `buy(symbol, amount)` / `sell(symbol, amount)`：同 Bar 连续调用自动累加净股数差（抵消为 `0` 时自动撤销挂单）；若此前同标的已提交 `order_target_*`，后续 `buy`/`sell` 会将其覆盖；
  - `order_target_amount(symbol, target)`：目标股数（同 Bar 覆盖该标的既有挂单）；
  - `order_target_value(symbol, value)`：目标市值（同 Bar 覆盖）；
  - `order_target_percent(symbol, pct)`：目标总权益占比（`0 <= pct <= 1`，同 Bar 覆盖该标的既有挂单，同 Bar 所有目标权重之和不得超过 `1.0 + 1e-6`，与 `backtest_weights` 100% 一致）；
  - `order_target_weights(weights)`：面向宽标的池（如 `N=5000`）的向量化批量目标权重下单，接受长度 `N` 的 1D 实数数组（`NaN` Hold、`0.0` 清仓、正数目标权重，拒绝负值、`±inf` 及权重和 `> 1.0 + 1e-6`，零 Python 逐股循环）。

### 3.2 示例：带移动止损的策略回测

```python
import numpy as np
import cq.engine as cqe

def on_bar(ctx: cqe.BarContext) -> None:
    if ctx.step < 20:
        return
    ma5 = np.mean(ctx.adj_close[-5:], axis=0)
    ma20 = np.mean(ctx.adj_close[-20:], axis=0)
    close_now = ctx.close[-1]

    for i, sym in enumerate(ctx.symbols):
        pos = ctx.position(i)
        if pos == 0.0 and ma5[i] > ma20[i]:
            ctx.order_target_percent(i, 0.2)
            ctx.state[f"peak_{i}"] = float(close_now[i])
        elif pos > 0.0:
            peak = max(ctx.state.get(f"peak_{i}", float(close_now[i])), float(close_now[i]))
            ctx.state[f"peak_{i}"] = peak
            # 回撤超过 8% 或均线死叉止损清仓
            if close_now[i] < peak * 0.92 or ma5[i] < ma20[i]:
                ctx.order_target_percent(i, 0.0)

cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(initial_cash=1_000_000.0, matching_mode="open"))
bt = cqe.backtest.strategy(on_bar, panel, config=cfg)
print(bt.to_markdown(title="MA Trailing Stop"))
```

---

## 4. `BacktestRun` 与 `BacktestResult` 字段说明

`cqe.backtest.weights` / `cqe.backtest.strategy` 返回 `BacktestRun` 句柄：
- `bt.result`：底层 `BacktestResult`（下表字段）
- `bt.metrics`：按默认 `ReportConfig()` 计算并缓存的 `PerformanceMetrics`（或沿用此前传入的 `config.report` / 显式 `analyze()` 结果）
- `bt.analyze(config=..., benchmark=...)`：使用自定义 `EngineConfig` 或外部基准重算并缓存绩效（`risk_free_rate` 统一由 `config.report` 控制）
- `bt.to_markdown(...)` / `bt.to_json(...)` / `bt.to_html(...)` / `bt.export(...)`：统一只接收 `Optional[EngineConfig]`（未显式调用 `analyze()` 时自动按传入的 `config.report` 计算并缓存指标，显式 `analyze()` 后结果不被覆盖）

### `BacktestResult` 字段

| 属性 | 类型 | 说明 |
| :--- | :--- | :--- |
| `dates` | `np.ndarray[(T,), int64]` | UTC 0 毫秒时间戳 |
| `symbols` | `tuple[str, ...]` | 标的列表 |
| `equity_curve` | `np.ndarray[(T,), float64]` | 逐日收盘总权益 |
| `cash_curve` | `np.ndarray[(T,), float64]` | 逐日收盘可用现金 |
| `turnover` | `np.ndarray[(T,), float64]` | 逐日单边换手率 |
| `total_fees` | `float` | 累计手续费（佣金 + 印花税） |
| `initial_cash` | `float` | 初始资金 |
| `matching_mode` | `Literal["open", "close"]` | 本次回测使用的撮合时机 |
| `total_return` | `float` | 累计收益率 `equity_curve[-1] / initial_cash - 1` |
| `positions_history` | `Optional[np.ndarray[(T, N)]]` | 逐日持仓股数 |
| `benchmark` | `Optional[np.ndarray[(T,)]]` | 基准价格序列（透传自 `Panel.benchmark`） |
| `n_trades` | `int` | 成交笔数 |
| `trades` | `pl.DataFrame` | 懒构建成交明细表（`step, timestamp, datetime, symbol, side, shares, price, fee, value`） |
| `equity_frame` | `pl.DataFrame` | 懒构建逐 Bar 净值明细表（`step, timestamp, datetime, equity, cash, exposure, turnover, holding_count, top5_weight, benchmark`） |
| `positions` | `pl.DataFrame` | 懒构建逐 Bar 非零持仓明细表（`step, timestamp, datetime, symbol, shares, close, market_value, weight`） |
| `config` | `dict` | 本次回测完整参数快照（可直接经 `BacktestConfig.from_dict(res.config)` 复现） |
