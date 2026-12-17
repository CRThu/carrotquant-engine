# AGENTS.md - CarrotQuant Engine AI Agent 工程与架构指南

## 1. 项目定位与边界
- `CarrotQuant Engine` (`cq.engine`) 是面向 **AI Agent 信号发掘、轻量防未来策略回测与双受众报表生成** 的研究引擎。
- **系统边界**：
  - 数据存储、复权、Hive 分区扫描与 2D 矩阵对齐由 `carrotquant-data` (`cq.data`) 负责；`cq.engine` 通过鸭子类型零拷贝接入 `MatrixData`，保持对 `cq.data` 零硬依赖。
  - 实盘级限价单队列、精细撮合与融资融券计息由 `carrotquant.net` 负责；本引擎聚焦现货多头快速研究闭环。

## 2. 模块分层与单向依赖

```text
cq/engine/
├── time_utils.py        # UTC 0 毫秒时间戳解析、格式化、显式 freq 年化映射与 Polars Series 提取
├── tables.py            # EventTable (1:N 离散事件) 与 FieldTable (静态属性/分类)
├── panel.py             # Panel 统一数据面板 (raw/adj 双视图、adj_factors、can_buy/can_sell、ffill_close、infer_limit_masks)
├── context.py           # _BaseStepContext 共享 [:step+1] 只读隔离基类
├── guard.py             # LookaheadBiasError 与 check_lookahead 截断前缀防未来校验
├── signal.py            # SignalContext / generate_signal + analyze_signal / SignalResult (连续/离散双模态)
├── kernel.py            # BacktestConfig (SSOT) + 单一 Numba 撮合原语 (execute_trade_jit / apply_corporate_action_jit / execute_bar_orders_jit / run_weights_jit) + BacktestResult
├── weights.py           # 向量化目标权重回测 (backtest_weights / top_k_weights / signals_to_weights)
├── strategy.py          # 事件循环策略回测 (BarContext / backtest_strategy)
├── metrics.py           # PerformanceMetrics / analyze_backtest (Numba FIFO、基准归因、分年分月收益)
├── report.py            # 双受众报表 (backtest_to_markdown / backtest_to_html / signal_to_markdown / signal_to_html，纯内联 SVG)
└── __init__.py          # 顶层纯净导出，零业务逻辑
```

严格单向依赖：
`time_utils -> tables -> panel -> context -> signal / strategy`，`panel -> guard`，`panel -> kernel -> weights / strategy`，`kernel -> metrics -> report`，`signal -> report`。

## 3. 核心架构不变量
1. **防未来函数双轨护城河**：
   - 向量化函数用 `check_lookahead(fn, panel)` 抽样截断校验（传入 `panel.readonly_view()` 防原地篡改绕过）。
   - 循环回调通过 `_BaseStepContext` 提供物理 `[:step+1]` 只读视图；撮合默认 `matching_mode="open"`（`t` 步信号在 `t+1` 开盘成交，执行期估值回退 `ffill_close[t-1]` 绝不偷看 `close[t]`）。
2. **原始价交割 / 除权权益自动调整 / 后复权价算指标**：资金交割、持仓成本与净值盯市统一使用原始价（`open`/`close`/`ffill_close`），当 `Panel.has_adj=True` 时自动按复权因子跃变 `ratio = factor[t]/factor[t-1]` 在开盘前调整持仓股数与持仓均价（红利再投资 + 送转拆股等价扩股）并在 FIFO 配对时归一化，确保净值与已实现盈亏跨除权日连续；指标与信号计算使用 `adj_*`。
3. **单一撮合内核与配置 SSOT**：`BacktestConfig` 单点定义全部回测参数默认值与校验（含显式 `freq="1d"` 与时区 `tz="UTC"`，零时间戳步长猜测）；`backtest_weights` 与 `backtest_strategy` 共用 `execute_trade_jit`，严格遵守先卖后买、按 `sym_idx` 升序成交、时区自然日 T+1 解冻、零股全清、卖出费用不透支现金、非对称 `can_buy`/`can_sell`、`bar_volume <= 0` 截断与浮点现金保护。
4. **权重语义契约**：`0.0` 表示主动清仓，`NaN` 表示 Hold 不调仓；默认 `normalize=False` 超仓立即抛 `ValueError`，拒绝负权重与 `±inf`。
5. **所有 `@njit` 内核必须启用 `nogil=True, cache=True`**。

## 4. 开发与测试准则
- 依赖管理统一使用 `uv`，严禁 `pip install`；版本号由 `[tool.bumpversion]` 统一管理。
- 测试套件 100% 使用内存构造，不依赖外部磁盘 `data/` 路径。
- 运行测试与分支覆盖率：

```bash
uv run pytest
$env:NUMBA_DISABLE_JIT='1'; uv run pytest --cov=cq/engine --cov-branch --cov-report=term-missing
```
