# 数据面板与平行多数据源 (`cq.engine.panel`)

`Panel` 是 `cq.engine` 的唯一数据底座（SSOT），以主矩阵 `(T, N)` 为可交易标的池中心，统一持有四类平行数据并同步执行 `slice()` / `readonly_view()` 防未来隔离：

| 平行槽位 | 容器类型 | `Panel` 访问 | `Context` 访问（`[:step+1]` 只读） | 接入入口 | 职责边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **主矩阵** | `Panel` 主体数组 | `panel["close"]` / `panel["pe_ttm"]` | `ctx["close", -1]` / `ctx["pe_ttm", -1]` | `Panel.from_matrix` / `Panel.from_df` | 唯一可交易标的池 `(T, N)`、撮合、复权与交易掩码（`extra` 同源为同池扩展列） |
| **平行矩阵** | `Matrix` | `panel.matrix["us"]["close"]` | `ctx.matrix["us"]["close", -1]` | `panel.add_matrix(...)` | 独立标的池 `(T, M)` 的外部市场/宏观/异频二维矩阵 |
| **事件表** | `EventTable` | `panel.events["macro"].at(-1)` | `ctx.events["macro"].at(-1)` | `panel.add_event(...)` | 1:N 多行/含文本离散事件与跨市场状态变更（`ctx` 自动 `[:step+1]` 截断只读） |
| **属性表** | `FieldTable` | `panel.fields["industry"]` | `ctx.fields["industry"]` | `panel.add_field(...)` | 无时间轴静态属性与板块归属 |

---

## 1. 快速上手（对接 `cq.data`）

```python
import cq.data
import cq.engine as cqe

# 1. 读取原始价 + 日频复权因子（1d/5m/1m 全周期通吃，无需手动 factors.apply）
m_raw = cq.data.timeseries.matrix(
    ["open", "high", "low", "close", "volume"],
    market="ashare", domain="kline", freq="1d", source="baostock",
    start_date="2023-01-01", end_date="2024-12-31",
)
factors = cq.data.DataAdjuster.load_factors(
    dates=m_raw.dates, symbols=m_raw.symbols, factor_table_id="ashare.adj_factor.baostock",
)

# 2. 读取基准指数、离散事件与静态板块
m_bench = cq.data.timeseries.matrix(
    ["close"], market="aindex", domain="kline", freq="1d",
    symbols=["sh.000300"], start_date="2023-01-01", end_date="2024-12-31",
)
df_lhb = cq.data.events.read(market="ashare", domain="dragon_tiger", start_date="2023-01-01", end_date="2024-12-31")
df_concept = cq.data.fields.read(market="ashare", domain="concept", source="eastmoney")

# 3. 组装 Panel 并链式挂载平行数据源，再推导一字涨跌停掩码
panel = (
    cqe.Panel.from_matrix(
        raw=m_raw,
        adj_factors=factors,  # 支持 AdjustmentFactors / 稀疏事件表 DataFrame / (T, N) 矩阵
        benchmark=m_bench,
    )
    .add_matrix("us", m_us)                                       # usindex 已按美东 17:00 ET 入库，无需 offset
    .add_matrix("us_rate", fred_df)                             # usrate 为观测日 00:00 ET（非发布时间），按序列先手动滞后/偏移后再挂
    .add_event("lhb", df_lhb, align_by="day", tz="Asia/Shanghai", filter_symbols=True)
    .add_event("macro", macro_df, align_by="asof", offset="8h")  # 默认 filter_symbols=False 保留跨市场/全局事件
    .add_field("concept", df_concept)
)
can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=0.098)
panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)
```

---

## 2. `Panel` API 契约

### 构造方法与不可变增量挂载入口
- `Panel.from_matrix(raw, *, adj_factors=None, adj_factor_col="back_adj_factor", adj_from_pre_close=False, tz=None, benchmark=None, extra=None, can_buy=None, can_sell=None, is_tradable=None) -> Panel`
  - 仅负责构建主矩阵 `(T, N)`；平行数据源统一通过 `.add_matrix()` / `.add_event()` / `.add_field()` 链式挂载。
  - `raw`：遵循 `dates`/`symbols`/`arrays` 协议的 `cq.data.MatrixData`，必须含 `open`/`high`/`low`/`close`；其余字段自动透传至 `panel.extra`。
  - `adj_factors`：权威复权因子源，支持 `cq.data.AdjustmentFactors`（鸭子类型，`1d`/`5m`/`1m` 全周期通吃）、稀疏复权因子事件表（`pl.DataFrame`/`LazyFrame`，含 `symbol`、`timestamp`/`datetime` 与 `adj_factor_col`）或 `(T, N)` `np.ndarray`。
  - `adj_from_pre_close`：设为 `True` 时依据 `pre_close`/`preclose` 列正向累乘推导复权因子（仅日线及以上，与 `adj_factors` 互斥）。两者均省略时走快捷模式（如直接传后复权 `MatrixData`，`has_adj=False` 零拷贝共享）。
  - `benchmark`：可选 `(T,)` 1D 数组或单标的 `MatrixData`（含 `close`）。
  - `extra`：`dict[str, np.ndarray | MatrixData]`，严格只接受与主矩阵同池 `(T, N)` 或全局 `(T,)` 数组（若传 `MatrixData` 须为同标的池单字段；不再支持单标的 `M=1` 拍平，跨市场/异池/混频数据请使用 `panel.add_matrix(...)`）。
- `Panel.from_df(df, *, adj_factor_col=None, adj_factors=None, adj_from_pre_close=False, tz=None, extra_cols=None, benchmark=None, can_buy=None, can_sell=None, is_tradable=None) -> Panel`
  - 接受 Polars `DataFrame` / `LazyFrame`，仅构建主矩阵 `(T, N)`；要求包含 `symbol`、`open`/`high`/`low`/`close` 及 `timestamp` 或 `datetime`。
- `Panel(..., matrix=..., events=..., fields=...)`（直构仅接受已对齐的 `Matrix` / `EventTable` / `FieldTable` 实例；外部数据源归一化唯一入口为下方 `add_*` 方法）。
- **`add_*` 均为不可变浅克隆**（与 `with_tradable` 一致，共享底层 NumPy 数组，不修改原 `Panel`，必须接收返回值）：
- `panel.add_matrix(name, source, *, offset=0, fields=None, source_dates=None, symbols=None) -> Panel`：
  - `Matrix`：校验 `dates` 与主面板一致后直接挂载（可选 `fields` 筛选）；
  - `MatrixData`（鸭子类型）：按 `offset` 偏移 `source.dates` 后对各二维字段做防未来 `asof` 对齐（可选 `fields` 过滤）；
  - Polars `DataFrame` / `LazyFrame`：含 `symbol` 列按长表透视，无 `symbol` 列自动视作单标的 `M=1` 宽表，偏移后 `asof` 对齐；
  - `dict[str, np.ndarray]` 或单 `np.ndarray`：结合 `source_dates` 与可选 `symbols`（`M=1` 默认 `[name]`，`M>1` 须显式传入）统一转二维后 `asof` 对齐。
  - **跨市场/混频偏移约定**：仅在入库时间戳不等于真实可用时刻时传 `offset`（`usindex` 已统一为美东 `17:00 ET`、`dragon_tiger`/`inst_trade` 已统一为 `18:00 CST`，保持默认 `0` 即可；`usrate.1d.fred` 为观测归属日 `00:00 ET` 非发布时间，须按序列自行推断滞后）。若数据源确为美东 `00:00` 的 UTC 毫秒，可传 `offset="16h"`/`"17h"`；纯日期字符串 `"2024-03-08"` 按 UTC `00:00` 解析则 `+16h` 会早于美股收盘。此外，负 `offset` 在 `check_lookahead` 之前已固化入面板，前缀截断自检无法捕获由不当负偏移引入的未来泄漏（运行时会触发 `UserWarning` 提醒）。
- `panel.add_event(name, source, *, align_by="exact", offset=0, filter_symbols=False, tz="UTC") -> Panel`（不可变返回新 `Panel`）：
  - 支持已对齐 `EventTable` 或 Polars `DataFrame` / `LazyFrame`。`align_by="asof"` 将事件向后顺延至第一根满足 `bar_ts >= shift(event_ts, offset)` 的 Bar（原生支持 `1d`/`1m` 混频与盘后事件；注意早于 `dates[0]` 的全部历史事件都会累积挂到 `step=0`，聚合前建议按起止日预裁剪）。传负 `offset` 会触发 `UserWarning`（与 `add_matrix` 一致），且空表同样执行 `tz` 与 `offset` 参数校验。默认 `filter_symbols=False` 保留跨市场与全局事件；加载全市场个股事件到子标的池时建议显式传 `filter_symbols=True`。
- `panel.add_field(name, source) -> Panel`（不可变返回新 `Panel`）：
  - 支持已对齐 `FieldTable` 或 Polars `DataFrame` / `LazyFrame`。

### 核心属性与方法
| 属性 / 方法 | 类型 / 签名 | 说明 |
| :--- | :--- | :--- |
| `dates` | `np.ndarray[int64]` `(T,)` | 严格升序唯一 UTC 0 毫秒时间戳 |
| `symbols` | `Sequence[str]` `(N,)` | 唯一标的代码列表（`readonly_view()` 返回不可变 `tuple`） |
| `open/high/low/close` | `np.ndarray[float64]` `(T, N)` | 原始成交价（真实资金交割） |
| `adj_open/adj_high/adj_low/adj_close` | `np.ndarray[float64]` `(T, N)` | 后复权价（由 `raw * adj_factors` 正向生成；快捷模式未传因子时零拷贝共享原始价） |
| `adj_factors` | `Optional[np.ndarray]` `(T, N)` | 权威复权因子矩阵（供内核除权权益调整与 FIFO 归一化；快捷模式为 `None`） |
| `volume` / `amount` | `Optional[np.ndarray]` `(T, N)` | 成交量/成交额（未提供时为 `None`） |
| `can_buy` / `can_sell` / `is_tradable` | `np.ndarray[bool]` `(T, N)` | 非对称买卖可交易掩码；`is_tradable = can_buy & can_sell` |
| `ffill_close` | `np.ndarray[float64]` `(T, N)` | 预计算前向填充原始收盘价（停牌估值用） |
| `benchmark` | `Optional[np.ndarray]` `(T,)` | 基准收盘价序列 |
| `extra` / `matrix` / `events` / `fields` | `dict` / `MappingProxyType` | `extra` 为同池扩展列字典；`matrix` / `events` / `fields` 统一为只读 `MappingProxyType` |
| `panel[col]` / `panel[col, time]` / `panel[col, time, sym]` | `ndarray \| scalar` | 统一按列名索引内置矩阵与 `extra`（如 `panel["adj_close", -20:, "sh.600000"]`） |
| `get_symbol_idx(symbol)` | `str \| int -> int` | O(1) 获取标的列索引（注：`SignalContext`/`BarContext` 上对应方法名为 `symbol_idx`） |
| `slice(end, *, start=0)` | `-> Panel` | 截取 `[start:end]` 子面板（`start` 强制关键字），同步截断 `extra`、`matrix` 与 `events` 防未来泄漏 |
| `readonly_view()` | `-> Panel` | 零拷贝全只读视图（同步锁定 `extra`、`matrix`、`events`、`fields`） |
| `with_tradable(can_buy=None, can_sell=None)` | `-> Panel` | 共享价格内存，返回替换掩码后的新 `Panel` |

### `Matrix` API（平行二维对齐矩阵 `(T, M)`）
所有字段严格保持二维 `(T, M)`（单序列宏观/指数为 `(T, 1)`），不做 1D/2D 分叉：
```python
us = panel.matrix["us"]
us.symbols                             # List[str], 长度 M
us.fields                              # List[str], 可用字段列表
us["close"]                            # (T, M) ndarray
us["close", -1]                        # (M,) ndarray
us["close", -20:, "us.aapl"]           # (<=20,) ndarray
us["close", -1, "us.aapl"]             # float
us_sub = us.slice(end=100, start=0)    # 沿时间轴零拷贝切片（start 强制关键字）
us_ro = us.readonly_view()             # 零拷贝全只读视图
```

---

## 3. `EventTable` API（离散 1:N 事件）

```python
ev = panel.events["lhb"]

# 循环模式：按时间步查询（支持 -1 取最新步；同一天同股多条不覆盖）
step_dict = ev.at(step)                 # {symbol: [row_dict, ...]}
last_dict = ev.at(-1)                   # 当前/最新步事件（Context 中即 ctx.events["lhb"].at(-1)）
sym_rows  = ev.at_symbol(-1, "sh.600000")  # [row_dict, ...]

# 通用正/反查与 Polars 原生查询（slice() 同步截断 df，严守防未来）
sub_df = ev.query(symbol="sh.600000")   # 返回 pl.DataFrame，直接 ["col"] 取列
big_df = ev.df.filter(pl.col("net_amount") > 1e7)

# 向量化模式：一键转 (T, N) 掩码或聚合矩阵
hit_mask  = ev.to_mask()                                  # (T, N) bool
big_mask  = ev.to_mask(where=lambda r: r["net_amount"] > 1e7)
net_sum   = ev.to_matrix("net_amount", agg="sum")         # (T, N) float64
hit_count = ev.to_matrix(agg="count", fill_value=0.0)     # (T, N) float64
```

- `align_by="exact"`（默认）：精确毫秒时间戳对齐，零时区歧义（适合 `cq.data` 同市场日级表及分钟线）。
- `align_by="day"`：按 `tz`（IANA 时区，如 `"Asia/Shanghai"` / `"America/New_York"` / `"UTC"`）的本地自然日归并，仅适用于日线及以上频率（同日多 Bar 会显式抛 `ValueError`）。
- `align_by="asof"`：防未来顺延至第一根满足 `bar_ts >= shift(event_ts, offset)` 的 Bar（配合 `panel.add_event(..., align_by="asof", offset="8h")` 使用）。
- `EventTable.from_df(df, dates, symbols, *, align_by="exact", tz="UTC", offset=0, filter_symbols=False)`：参数名已统一为 `offset`。
- 同日同标的 1:N 多条记录自动按时间戳稳定排序，保证 `first`/`last` 聚合确定性。
- `agg` 支持：`"sum"`, `"mean"`, `"last"`, `"first"`, `"max"`, `"min"`, `"count"`（指定 `col` 时 `count` 仅计有限非空值）。

---

## 4. `FieldTable` API（静态属性 / 板块）

```python
concept = panel.fields["concept"]

# 通用正查 / 反查 / 多条件查（返回标准 pl.DataFrame，直接 ["列名"] 取列）
boards = concept.query(symbol="sh.600000")["board_name"]       # 正查：按标的查板块
ai_syms = concept.query(board_name="算力")["symbol"]            # 反查：按板块查标的
sub_df = concept.df.filter(pl.col("board_name").str.contains("AI"))  # 复杂查询直接用 Polars

# 热路径 O(1) 单股记录列表（无记录返回 []）
rows = concept.get("sh.600000")

# 向量化选股池过滤（对齐 Panel 标的顺序，支持单值或集合/列表）
ai_mask = concept.mask("board_name", "算力")               # (N,) bool
tech_mask = concept.mask("board_name", ["算力", "半导体"])  # (N,) bool

# 1:1 行业分组标签（长度 N 的 object 数组）
ind_labels = panel.fields["industry"].labels("industry_name", default="Unknown")
```

---

## 5. `infer_limit_masks`（一字涨跌停推导）

`Panel` 默认仅扣除停牌/无行情，**不假设涨跌停限制**；需要模拟 A 股一字涨跌停时，调用 `infer_limit_masks` 推导非对称掩码并通过 `with_tradable` 注入：

```python
# 1. 全市场统一幅度（默认 0.098）
can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=0.098)

# 2. 按标的代码回调区分板块（主板 10% / 双创 20% / 北交所 30%）
can_buy, can_sell = cqe.infer_limit_masks(
    panel,
    limit_pct=lambda s: 0.298 if s.startswith("bj.") else (
        0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098
    ),
)

# 3. 传 (N,) 或 (T, N) 幅度矩阵（支持历史日频 is_st 动态切换与新股前 5 日 np.inf 无限制）
limit_mat = np.full(panel.shape, 0.098)
# limit_mat[panel["is_st"] > 0] = 0.048
# limit_mat[:5, new_stock_idx] = np.inf
can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=limit_mat)
panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)
```

- 使用后复权收盘价计算相对前有效收盘价的涨跌幅（跨停牌日、除权除息日不误判）。
- 一字涨停（`high == low` 且 `ret >= +limit_pct`）：在既有掩码基础上将 `can_buy` 置为 `False`（不覆盖停牌）。
- 一字跌停（`high == low` 且 `ret <= -limit_pct`）：在既有掩码基础上将 `can_sell` 置为 `False`（不覆盖停牌）。
- 仅适用于日线及以上周期；`limit_pct` 填 `+np.inf` 表示当日该标的无涨跌停限制（自动放行）。
