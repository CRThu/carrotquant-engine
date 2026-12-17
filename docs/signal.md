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
| `event(name, symbol=None)` / `event_history(name)` | `dict` 或 `list[dict]` / `EventTable` | 读取 `Panel.events`（`event_history` 同步截断 `.df`，严守防未来） |
| `field(name)` | `FieldTable` | 读取 `Panel.fields`（支持 `.df` 与 `.query(**conds)` 正/反查） |
| `emit(symbol, value)` / `emit_all(vec)` | `None` | 原地写入当前 bar 信号（与直接 `return` 数组二选一，禁止同一步混用） |

---

## 3. 统一信号评估 (`analyze_signal` -> `SignalResult`)

```python
from cq.engine import analyze_signal

res = analyze_signal(
    signal,
    panel,
    mode="auto",                 # "auto" | "continuous" | "discrete"
    horizons=(1, 5, 10, 20),     # 远期持有周期（自动去重升序，最小周期为主周期）
    quantiles=5,                 # 连续因子分组数
    entry="open",                # 默认 "open"（t 信号 t+1 开盘入场），可选 "close"
    respect_tradable=True,       # 默认过滤入场日不可买/不可卖标的
    freq="1d",                   # 显式周期标识（如 "1d"/"1w"/"1m"/"5m"，默认 "1d"）
    annualization_factor=None,   # 可选显式年化因子（传入时覆盖 freq 映射）
)

print(res.to_markdown())  # Agent / 终端紧凑摘要
summary = res.to_dict()   # JSON 可序列化字典
```

### 入场与远期收益口径（基于后复权价）
- **`entry="open"`（默认，防未来）**：`t` 步信号以 `adj_open[t+1]` 入场，`adj_open[t+1+h]` 离场；开启 `respect_tradable=True` 时，连续因子与离散做多要求 `can_buy[t+1] == True`，离散做空要求 `can_sell[t+1] == True`。
- **`entry="close"`（显式可选）**：`t` 步信号以 `adj_close[t]` 入场，`adj_close[t+h]` 离场；可交易过滤对齐至 `t` 步。

### 自动路由与指标清单
- **`mode="auto"`**：若所有有限值均属于 `{-1, 0, 1}`（含布尔矩阵），自动路由至 `discrete`，否则路由至 `continuous`。若全为 `NaN` 则显式抛 `ValueError`。
- **连续因子 (`continuous`)**：
  - `ic_summary[h]`：`n_obs`、`ic_mean`、`ic_std`、`icir`、`ic_win_rate`、`ic_t_stat` 及对应 `rank_ic_*`
  - `ic_series[h]` / `rank_ic_series[h]`：`(T,)` 逐期 IC 序列
  - `quantile_returns[h]`：`(Q,)` 各分组均值收益；`quantile_monotonicity[h]`：分组单调性（Spearman）
  - `long_short_summary[h]`：Top - Bottom 多空收益均值、标准差与年化夏普
  - `quantile_cum_returns` / `long_short_cum_returns`：主周期（去重升序后的 `horizons[0]`）分组与多空累计净值曲线（含归零防翻转保护）
  - `rank_autocorr` / `top_quantile_turnover` / `coverage`：信号自相关、Top 组日均换手率与覆盖率
- **离散触发 (`discrete`)**：
  - `total_triggers` / `total_long` / `total_short` / `active_days` / `trigger_counts_series`
  - `horizon_stats[h]`：`n_triggers`、`n_long`、`n_short`、`mean_return`、`median_return`、`std_return`、`win_rate`、`profit_factor`、`avg_mae`（平均最大不利偏移）、`avg_mfe`（平均最大有利偏移）
- **自动诊断告警 (`warnings`)**：自动标记低覆盖率（<10%）、截面样本不足（<20 期）、Top 组高换手（>70%）及离散触发过少（<30 次）等风险。
