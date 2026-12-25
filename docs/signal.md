# 信号生成、防未来自检与统计评估 (`signal.md`)

`cq.engine` 提供无资金约束的信号研究闭环，覆盖**向量化信号**与**循环状态机信号**双轨生成、**前缀截断防未来校验**以及**连续因子 / 离散触发**双模态评估。

---

## 1. 防未来函数截断自检 (`check_lookahead`)

适用于任意向量化信号函数或权重函数 `fn(panel) -> np.ndarray[(T, N)]`。

```python
import numpy as np
from cq.engine import check_lookahead, LookaheadBiasError

def momentum_20d(panel):
    close = panel.adj_close
    sig = np.full_like(close, np.nan)
    if panel.n_steps > 20:
        sig[20:] = close[20:] / close[:-20] - 1.0
    return sig

# 抽样截断校验并直接返回全量信号矩阵，避免重复计算
signal = check_lookahead(momentum_20d, panel, sample_steps=5)
```

### 参数说明
- `fn: Callable[[Panel], np.ndarray]`：接受只读 `Panel` 并返回 `(T, N)` 实数或布尔矩阵（严禁原地修改 `Panel` 内部数组）。
- `panel: Panel`：完整数据面板（要求 `panel.n_steps >= 2`）；全市场研发期可先传 `panel.slice(200)` 做快速自检。
- `sample_steps: int = 5`：在 `[min_step, T-1]` 内均布抽取的截断检查点数（即使 `sample_steps=1` 也强制必含 `T-1`，精准捕获 `shift(-1)` 类泄漏）。
- `min_step: int = 1`：最小截断长度。
- `atol: float = 1e-10`、`rtol: float = 1e-7`：浮点比对容限（`NaN` 位置要求严格一致）。

### 异常契约
一旦任一截断点 `panel.slice(cutoff)` 的输出与全量输出前缀 `full[:cutoff]` 存在数值或 `NaN` 位置偏差，立即抛出 `LookaheadBiasError`，其属性包含：
- `cutoff`：触发失败的截断长度
- `step` / `symbol`：首个泄漏的时间步索引与标的代码
- `full_value` / `truncated_value`：全量与截断输出值

---

## 2. 循环状态机信号生成 (`generate_signal` + `SignalContext`)

适用于带冷却期、跟踪止损、持仓状态依赖或需要读取 `EventTable`/`FieldTable` 的路径相关信号。`SignalContext` 对所有价格、量额、特征与事件均施加只读且严格截断至 `[:step+1]` 的物理隔离。

```python
import numpy as np
from cq.engine import generate_signal

def breakout_with_cooldown(ctx):
    cooldown = ctx.state.setdefault("cooldown", np.zeros(ctx.n_symbols, dtype=np.int64))
    out = np.zeros(ctx.n_symbols, dtype=np.float64)
    if ctx.step >= 5:
        prev_high = np.nanmax(ctx.adj_high[-6:-1], axis=0)
        trigger = (ctx.adj_close[-1] > prev_high) & (cooldown == 0)
        out[trigger] = 1.0
        cooldown = np.where(trigger, 3, np.maximum(cooldown - 1, 0))
        ctx.state["cooldown"] = cooldown
    return out

sig = generate_signal(breakout_with_cooldown, panel, default_value=0.0)
```

### `SignalContext` 常用接口
所有行情、复权、量额、掩码与扩展列统一暴露为截至当前步 `[:step+1]` 的零拷贝只读视图（axis 0 为时间，axis 1 为标的；`[-1]` 取当前步，`[-20:]` 取最近 20 步）：

| 属性 / 方法 | 返回值 | 说明 |
| :--- | :--- | :--- |
| `step` / `timestamp` / `dates` | `int` / `int` / `(t+1,)` | 当前时间步与截至当前步的时间戳（只读） |
| `symbols` / `n_symbols` / `symbol_idx(sym)` | `tuple[str, ...]` / `int` / `int` | 不可变标的元组、数量与 O(1) 索引解析 |
| `state` | `dict` | 跨 bar 持久化的用户自定义状态字典 |
| `open/high/low/close`、`adj_*` | `(t+1, N)` 只读 | 原始价 / 后复权价（`ctx.close[-1]` 取当步，`ctx.adj_close[-20:]` 取窗口） |
| `volume` / `amount` | `(t+1, N)` 只读或 `None` | 可选量额视图 |
| `can_buy` / `can_sell` | `(t+1, N)` bool 只读 | 非对称可交易掩码 |
| `ctx[col]` / `ctx[col, time]` / `ctx[col, time, sym]` | `ndarray` 只读或标量 | 统一索引内置列与 `extra`（如 `ctx["pe", -1]`、`ctx["adj_close", -20:, "sh.600000"]`） |
| `matrix` / `events` / `fields` | 只读 `Mapping` 代理 | 与 `Panel` 完全对称：`ctx.matrix["us"]["close", -1]`、`ctx.events["macro"].at(-1)`（自动 `[:step+1]` 截断只读，支持 `.df` / `.query()`）、`ctx.fields["ind"]` |
| `emit(symbol, value)` / `emit_all(vec)` | `None` | 原地写入当前 bar 信号（与直接 `return` 数组二选一，禁止同一步混用） |

---

## 3. 连续因子路线 (`cqe.factor.run` -> `FactorRun`)

适用于横截面连续打分矩阵或向量化函数 `fn(panel) -> (T, N)`（传入函数时默认执行 `check_lookahead` 防未来自检，亦可用 `check_lookahead=False` 跳过；`cqe.trigger.run` 对称支持相同契约；循环状态机回调请先经 `cqe.generate_signal(step_fn, panel)` 生成矩阵再传入）：

```python
import cq.engine as cqe

fac = cqe.factor.run(
    score,                       # np.ndarray 或向量化函数 fn(panel)
    panel,
    config=cqe.EngineConfig(backtest=cqe.BacktestConfig(freq="1d", matching_mode="open")),  # tz 为 None 时沿用 panel.tz
    horizons=(1, 5, 10, 20),     # 远期持有周期（自动去重升序，最小周期为主周期）
    quantiles=5,                 # 横截面分组数（>= 2）
    respect_tradable=True,       # 默认过滤入场日不可买标的
    check_lookahead=True,        # 仅传入函数时生效，默认自动执行截断校验
    sample_steps=5,              # 防未来抽样截断检查次数
)

print(fac.to_markdown(title="Momentum"))  # 可配置 Markdown 摘要
fac.to_html(path="report/factor.html")   # 交互式 HTML
fac.export("artifacts/factor", config=cqe.EngineConfig(report=cqe.ReportConfig(data_format="parquet")), raw_factor=score)

res = fac.result                          # 底层 FactorResult
summary = res.to_dict()                   # 严格 JSON 安全摘要字典
series_df = res.series_frame              # 惰性逐 Bar 评估时序表（覆盖率、IC/RankIC、多空与 Top 超额净值）
```

### `FactorResult` 指标清单
- `ic_summary[h]`：`n_obs`、`ic_mean`、`ic_std`、`icir`、`ic_win_rate`、`ic_t_stat` 及对应 `rank_ic_*`
- `ic_series[h]` / `rank_ic_series[h]`：`(T,)` 逐期 IC 序列
- `quantile_returns[h]`：`(Q,)` 各分组均值收益；`quantile_monotonicity[h]`：分组单调性（Spearman）
- `long_short_summary[h]`：Top - Bottom 多空收益均值、标准差、年化夏普与最大回撤（`max_drawdown`）
- `top_excess_summary[h]` / `top_excess_cum_returns`：Top 分组纯多头相对截面等权均值超额（`mean`、`std`、`sharpe`、`win_rate` 与累计超额净值）
- `quantile_cum_returns` / `long_short_cum_returns`：主周期（去重升序后的 `horizons[0]`）分组与多空累计净值曲线（含归零防翻转保护）
- `rank_autocorr` / `rank_autocorr_lags` (Lag 1/5/10) / `quantile_turnover` / `top_quantile_turnover` / `distribution` / `coverage`：信号多阶自相关、全分组日均换手率、因子值全样本分布摘要与覆盖率
- 自动诊断告警 (`warnings`)：低覆盖率（<10%）、截面样本不足（<20 期）、并列值过多导致空分组桶、Top 组高换手（>70%）。

---

## 4. 离散触发路线 (`cqe.trigger.run` -> `TriggerRun`)

适用于稀疏事件择时矩阵（有限值严格限定为 `-1` 做空、`0` 无触发、`+1` 做多或布尔值）：

```python
import cq.engine as cqe

trig = cqe.trigger.run(
    triggers,
    panel,
    config=cqe.EngineConfig(backtest=cqe.BacktestConfig(matching_mode="open")),  # tz 为 None 时沿用 panel.tz
    horizons=(1, 5, 10, 20),     # 远期持有周期（自动去重升序）
    respect_tradable=True,       # 默认过滤入场日不可买（做多）或不可卖（做空）标的
)

print(trig.to_markdown(title="Breakout"))  # 可配置 Markdown 摘要
trig.to_html(path="report/trigger.html")  # 交互式 HTML
trig.export("artifacts/trigger", config=cqe.EngineConfig(report=cqe.ReportConfig(data_format="parquet")))

res = trig.result                          # 底层 TriggerResult
summary = res.to_dict()                    # 严格 JSON 安全摘要字典
triggers_df = res.triggers                 # 惰性逐笔触发打点表（含 entry_price 与各期 ret/mae/mfe）
series_df = res.series_frame               # 惰性逐 Bar 覆盖率与触发计数表
```

### `TriggerResult` 指标清单
- `total_triggers` / `total_long` / `total_short` / `active_days` / `peak_horizon`（按月度时间等权收益自动选取的最优持有期）/ `trigger_counts_series` / `monthly_returns`（最优持有期月度均值收益表，供 HTML 月度热力图渲染）
- `horizon_stats[h]`：全样本口径（`n_triggers`、`n_long`、`n_short`、`mean_return`、`median_return`、`std_return`、`t_stat`、`win_rate`、`profit_factor`、`payoff_ratio`、`p10_return`、`p90_return`、`avg_mae`、`avg_mfe`、多空拆分 `long_*`/`short_*`）、按时间步（日）等权聚类口径（`n_active_days`、`daily_mean_return`、`daily_t_stat`；注：高频数据按 Bar 步聚类，且不消除 `h>1` 持有期重叠带来的时间序列自相关）与月度时间等权口径（`time_weighted_mean_return`、`time_weighted_win_rate`、`n_active_months`）
- `event_study` / `filter_stats` / `cluster_stats`：`T-pre..T+post` 事件研究平均累计收益/标准误/超额路径、涨跌停/停牌拦截统计与同标的连续触发聚簇间隔统计
- 自动诊断告警 (`warnings`)：零触发、总触发次数过少（<30 次）或不可交易拦截率过高（>10%）。

### 入场与远期收益口径（基于后复权价）
- **`matching_mode="open"`（默认，防未来；底层 `analyze_*` 参数名为 `entry`）**：`t` 步信号以 `adj_open[t+1]` 入场，`adj_open[t+1+h]` 离场；开启 `respect_tradable=True` 时，连续因子与离散做多要求 `can_buy[t+1] == True`，离散做空要求 `can_sell[t+1] == True`。
- **`matching_mode="close"`（显式可选）**：`t` 步信号以 `adj_close[t]` 入场，`adj_close[t+h]` 离场；可交易过滤对齐至 `t` 步。
