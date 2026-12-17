# 数据面板与三模态对接 (`cq.engine.panel`)

`Panel` 是 `cq.engine` 的唯一数据底座（SSOT），原生对齐 `cq.data` 的三大数据模态：

| `cq.data` 模态 | 接入入口 | 内部类型 | 适用数据 |
| :--- | :--- | :--- | :--- |
| `timeseries` | `Panel.from_matrix(raw, adj_factors=..., extra=...)` | `np.ndarray` `(T, N)` / `(T,)` | K 线行情、复权因子（`AdjustmentFactors`/事件表/矩阵）、财务特征 |
| `events` | `events={"lhb": df}` | `EventTable` | 1:N 多行/含文本离散事件（龙虎榜明细、大宗交易、公告） |
| `fields` | `fields={"concept": df}` | `FieldTable` | 无时间轴静态属性与板块归属（申万行业、概念板块、基础信息） |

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

# 3. 组装 Panel 并推导一字涨跌停掩码
panel = cqe.Panel.from_matrix(
    raw=m_raw,
    adj_factors=factors,  # 支持 AdjustmentFactors / 稀疏事件表 DataFrame / (T, N) 矩阵
    benchmark=m_bench,
    events={"lhb": df_lhb},
    fields={"concept": df_concept},
)
can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=0.098)
panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)
```

---

## 2. `Panel` API 契约

### 构造方法
- `Panel.from_matrix(raw, *, adj_factors=None, adj_factor_col="back_adj_factor", adj_from_pre_close=False, adj_tz="UTC", benchmark=None, extra=None, events=None, fields=None, event_align_by="exact", event_tz="UTC", can_buy=None, can_sell=None, is_tradable=None) -> Panel`
  - `raw`：遵循 `dates`/`symbols`/`arrays` 协议的 `cq.data.MatrixData`，必须含 `open`/`high`/`low`/`close`；其余字段自动透传至 `panel.extra`。
  - `adj_factors`：权威复权因子源，支持 `cq.data.AdjustmentFactors`（鸭子类型，`1d`/`5m`/`1m` 全周期通吃）、稀疏复权因子事件表（`pl.DataFrame`/`LazyFrame`，含 `symbol`、`timestamp`/`datetime` 与 `adj_factor_col`）或 `(T, N)` `np.ndarray`。
  - `adj_from_pre_close`：设为 `True` 时依据 `pre_close`/`preclose` 列正向累乘推导复权因子（仅日线及以上，与 `adj_factors` 互斥）。两者均省略时走快捷模式（如直接传后复权 `MatrixData`，`has_adj=False` 零拷贝共享）。
  - `benchmark`：可选 `(T,)` 1D 数组或单标的 `MatrixData`（含 `close`）。
  - `extra`：`dict[str, np.ndarray | MatrixData]`，每个数组形状须为 `(T, N)` 或 `(T,)`；若传 `MatrixData` 则必须为单字段。
  - `events`：`dict[str, EventTable | pl.DataFrame | pl.LazyFrame]`。
  - `fields`：`dict[str, FieldTable | pl.DataFrame | pl.LazyFrame]`。
  - `event_align_by` / `event_tz`：默认 `"exact"`（精确毫秒匹配，与 `cq.data` 同市场日级事件零歧义）；若事件含盘中/盘后时间戳需按自然日归并，显式传 `event_align_by="day", event_tz="Asia/Shanghai"`（按目标市场 IANA 时区划日界，杜绝跨 UTC 零点错位）。
- `Panel.from_df(df, *, adj_factor_col=None, adj_factors=None, adj_from_pre_close=False, adj_tz="UTC", extra_cols=None, benchmark=None, events=None, fields=None, event_align_by="exact", event_tz="UTC", can_buy=None, can_sell=None, is_tradable=None) -> Panel`
  - 接受 Polars `DataFrame` / `LazyFrame`，要求包含 `symbol`、`open`/`high`/`low`/`close` 及 `timestamp` 或 `datetime`；其中 `adj_factor_col` 表示主 `df` 内部的因子列（与外部 `adj_factors` / `adj_from_pre_close=True` 互斥）。

### 核心属性与方法
| 属性 / 方法 | 类型 / 签名 | 说明 |
| :--- | :--- | :--- |
| `dates` | `np.ndarray[int64]` `(T,)` | 严格升序唯一 UTC 0 毫秒时间戳 |
| `symbols` | `list[str]` `(N,)` | 唯一标的代码列表 |
| `open/high/low/close` | `np.ndarray[float64]` `(T, N)` | 原始成交价（真实资金交割） |
| `adj_open/adj_high/adj_low/adj_close` | `np.ndarray[float64]` `(T, N)` | 后复权价（由 `raw * adj_factors` 正向生成；快捷模式未传因子时零拷贝共享原始价） |
| `adj_factors` | `Optional[np.ndarray]` `(T, N)` | 权威复权因子矩阵（供内核除权权益调整与 FIFO 归一化；快捷模式为 `None`） |
| `volume` / `amount` | `Optional[np.ndarray]` `(T, N)` | 成交量/成交额（未提供时为 `None`） |
| `can_buy` / `can_sell` / `is_tradable` | `np.ndarray[bool]` `(T, N)` | 非对称买卖可交易掩码；`is_tradable = can_buy & can_sell` |
| `ffill_close` | `np.ndarray[float64]` `(T, N)` | 预计算前向填充原始收盘价（停牌估值用） |
| `benchmark` | `Optional[np.ndarray]` `(T,)` | 基准收盘价序列 |
| `extra` / `events` / `fields` | `dict` | 三模态扩展数据字典 |
| `panel[col]` / `panel[col, time]` / `panel[col, time, sym]` | `ndarray \| scalar` | 统一按列名索引内置矩阵与 `extra`（如 `panel["adj_close", -20:, "sh.600000"]`） |
| `get_symbol_idx(symbol)` | `str \| int -> int` | O(1) 获取标的列索引 |
| `slice(end, start=0)` | `-> Panel` | 截取 `[start:end]` 子面板，同步截断 `extra` 与 `events` 防未来泄漏 |
| `with_tradable(can_buy=None, can_sell=None)` | `-> Panel` | 共享价格内存，返回替换掩码后的新 `Panel` |

---

## 3. `EventTable` API（离散 1:N 事件）

```python
ev = panel.events["lhb"]

# 循环模式：按时间步查询（同一天同股多条不覆盖）
step_dict = ev.at(step)                 # {symbol: [row_dict, ...]}
sym_rows  = ev.at_symbol(step, "sh.600000")  # [row_dict, ...]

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
