"""
辅助模态表容器：离散事件表与静态属性表 (cq.engine.tables)

原生对齐 cq.data 的 events 与 fields 模态：
- EventTable: 支持 1:N 多行/文本离散事件，支持精确毫秒与指定 IANA 时区自然日对齐，
              内置防未来切片 slice() 与向量化聚合 to_mask() / to_matrix()。
- FieldTable: 支持 1:1 与 1:N 静态属性/行业/概念板块映射，提供 get() / mask() / labels()。
"""

from datetime import timedelta
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union
import numpy as np
import polars as pl

from cq.engine.time_utils import (
    extract_timestamps_series,
    resolve_offset_ms,
    shift_timestamps_ms,
    timestamps_to_day_keys,
    validate_tz,
)

_VALID_EVENT_AGGS = ("sum", "mean", "last", "first", "max", "min", "count")


def _query_polars_df(df: pl.DataFrame, conds: Dict[str, Any], label: str) -> pl.DataFrame:
    """按列名等值或集合包含过滤 Polars DataFrame（通用正查/反查/多条件查）"""
    for col in conds:
        if col not in df.columns:
            raise KeyError(f"{label} 中不存在列 '{col}'。可用列: {df.columns}")
    if not conds or df.is_empty():
        return df
    exprs = []
    for col, val in conds.items():
        if val is None:
            exprs.append(pl.col(col).is_null())
        elif isinstance(val, (list, tuple, set, frozenset)):
            exprs.append(pl.col(col).is_in(list(val)))
        else:
            exprs.append(pl.col(col) == val)
    return df.filter(pl.all_horizontal(exprs))


def _collect_polars_df(data: Union[pl.DataFrame, pl.LazyFrame], label: str) -> pl.DataFrame:
    """统一解构 Polars DataFrame / LazyFrame"""
    if isinstance(data, pl.LazyFrame):
        return data.collect()
    if isinstance(data, pl.DataFrame):
        return data
    raise TypeError(f"{label} 必须为 Polars DataFrame 或 LazyFrame，实际为: {type(data)}")


class EventTable:
    """
    离散事件表容器（原生适配 cq.data.events.read()）

    支持 1:N 多行事件与文本字段（如龙虎榜明细、大宗交易、公告），同一 (step, symbol)
    保留全部记录列表而不互相覆盖；同时提供循环查询 at(step) 与向量化聚合 to_mask()/to_matrix()。
    """

    def __init__(
        self,
        dates: np.ndarray,
        symbols: Sequence[str],
        columns: Sequence[str],
        by_step: Dict[int, Dict[str, List[Dict[str, Any]]]],
        *,
        df: Optional[pl.DataFrame] = None,
        _row_steps: Optional[np.ndarray] = None,
    ):
        self.dates: np.ndarray = np.ascontiguousarray(np.asarray(dates), dtype=np.int64)
        self.n_steps: int = int(self.dates.size)
        self.symbols: Sequence[str] = [str(s) for s in symbols]
        self.n_symbols: int = len(self.symbols)
        self.symbol_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.symbols)}
        self.columns: Sequence[str] = list(columns)
        self._by_step: Dict[int, Dict[str, List[Dict[str, Any]]]] = by_step
        if df is not None and _row_steps is not None:
            self.df: pl.DataFrame = df
            self._row_steps: np.ndarray = np.ascontiguousarray(_row_steps, dtype=np.int64)
        else:
            all_rows: List[Dict[str, Any]] = []
            step_list: List[int] = []
            for step in sorted(by_step.keys()):
                for rows in by_step[step].values():
                    for r in rows:
                        all_rows.append(r)
                        step_list.append(step)
            self.df = (
                pl.DataFrame(all_rows)
                if all_rows
                else pl.DataFrame({c: [] for c in self.columns})
            )
            self._row_steps = np.asarray(step_list, dtype=np.int64)

    @classmethod
    def from_df(
        cls,
        df: Union[pl.DataFrame, pl.LazyFrame],
        dates: np.ndarray,
        symbols: Sequence[str],
        *,
        align_by: Literal["exact", "day", "asof"] = "exact",
        tz: str = "UTC",
        offset: Union[int, float, timedelta, str] = 0,
        filter_symbols: bool = False,
        _warn_negative: bool = True,
    ) -> "EventTable":
        """
        从 Polars DataFrame/LazyFrame 构建按 Panel 时间轴对齐的 EventTable。

        Args:
            align_by:
                - 'exact'（默认）：精确毫秒匹配。
                - 'day'：按 tz 时区自然日归并（仅限日线及以上）。
                - 'asof'：防未来顺延，事件向后挂到第一根满足 `bar_ts >= eff_event_ts` 的 Bar（原生支持 1d/1m 混频与盘后事件）。
            tz: `align_by='day'` 时的 IANA 时区名（如 'Asia/Shanghai'、'UTC'）。
            offset: 仅当事件入库时间不等于真实可用时刻时传入（默认 0，支持 `'+3h'` / `'-1h'` / `timedelta` / 毫秒）。
            filter_symbols: 是否过滤掉不在主标的池 `symbols` 中的事件；默认 False（保留跨市场/全局事件）。
        """
        if align_by not in ("exact", "day", "asof"):
            raise ValueError(f"align_by 仅支持 'exact'、'day' 或 'asof'，实际为: '{align_by}'")
        # 空表也必须完成 tz 与 offset 校验及负 offset 提醒，避免静默跳过参数错误
        validate_tz(tz)
        offset_ms = resolve_offset_ms(
            offset, warn_negative=_warn_negative, context="EventTable.from_df", stacklevel=3
        )

        df_in = _collect_polars_df(df, "events")
        dates_arr = np.ascontiguousarray(np.asarray(dates), dtype=np.int64)
        sym_list = [str(s) for s in symbols]

        if df_in.is_empty():
            return cls(
                dates=dates_arr,
                symbols=sym_list,
                columns=df_in.columns,
                by_step={},
                df=df_in,
                _row_steps=np.empty(0, dtype=np.int64),
            )

        if "symbol" not in df_in.columns:
            raise ValueError("EventTable 缺失必需列: 'symbol'")
        if df_in["symbol"].null_count() > 0:
            raise ValueError("EventTable 的 'symbol' 列包含 null 值。")

        ts_series = extract_timestamps_series(df_in)
        if ts_series.null_count() > 0:
            raise ValueError("EventTable 的时间列包含 null 值。")

        raw_ev_ts = ts_series.to_numpy().astype(np.int64)
        eff_ev_ts = shift_timestamps_ms(raw_ev_ts, offset_ms)

        df_std = df_in.with_columns(
            pl.col("symbol").cast(pl.String),
            pl.Series("_eff_ts", eff_ev_ts, dtype=pl.Int64),
        )
        if filter_symbols:
            df_std = df_std.filter(pl.col("symbol").is_in(sym_list))
        # 按偏移后真实可用时间戳稳定排序，确保 first/last 聚合遵循因果时序
        df_std = df_std.sort("_eff_ts", maintain_order=True)

        if df_std.is_empty():
            return cls(
                dates=dates_arr,
                symbols=sym_list,
                columns=df_in.columns,
                by_step={},
                df=df_std.drop("_eff_ts"),
                _row_steps=np.empty(0, dtype=np.int64),
            )

        eff_tgt_ts = dates_arr
        ev_eff_sorted = df_std["_eff_ts"].to_numpy().astype(np.int64)
        df_clean = df_std.drop("_eff_ts")
        rows = df_clean.to_dicts()

        by_step: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        matched_mask = np.zeros(len(rows), dtype=np.bool_)
        matched_steps: List[int] = []

        if align_by == "asof":
            if eff_tgt_ts.size > 1 and not np.all(eff_tgt_ts[1:] > eff_tgt_ts[:-1]):
                raise ValueError("Panel dates 必须严格升序。")
            pos = np.searchsorted(eff_tgt_ts, ev_eff_sorted, side="left")
            n_steps = eff_tgt_ts.size
            for idx_r, (row, step_raw) in enumerate(zip(rows, pos)):
                step = int(step_raw)
                if step >= n_steps:
                    continue
                matched_mask[idx_r] = True
                matched_steps.append(step)
                sym = row["symbol"]
                step_bucket = by_step.setdefault(step, {})
                step_bucket.setdefault(sym, []).append(row)
        else:
            if align_by == "day":
                panel_day_keys = timestamps_to_day_keys(eff_tgt_ts, tz)
                if len(np.unique(panel_day_keys)) != len(panel_day_keys):
                    raise ValueError(
                        "Panel 包含同日多根 Bar（分钟线/高频），不支持 align_by='day'，请使用 align_by='exact' 或 'asof'。"
                    )
                key_to_step = {int(k): i for i, k in enumerate(panel_day_keys)}
                ev_keys = timestamps_to_day_keys(ev_eff_sorted, tz)
            else:
                key_to_step = {int(ts): i for i, ts in enumerate(eff_tgt_ts)}
                ev_keys = ev_eff_sorted

            for idx_r, (row, lookup_key) in enumerate(zip(rows, ev_keys)):
                step = key_to_step.get(int(lookup_key))
                if step is None:
                    continue
                matched_mask[idx_r] = True
                matched_steps.append(step)
                sym = row["symbol"]
                step_bucket = by_step.setdefault(step, {})
                step_bucket.setdefault(sym, []).append(row)

        aligned_df = df_clean.filter(pl.Series(matched_mask))
        return cls(
            dates=dates_arr,
            symbols=sym_list,
            columns=list(df_in.columns),
            by_step=by_step,
            df=aligned_df,
            _row_steps=np.asarray(matched_steps, dtype=np.int64),
        )

    def _normalize_step(self, step: int) -> int:
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise TypeError(f"step 必须为整数，实际为: {type(step).__name__}")
        idx = int(step)
        if idx < 0:
            idx += self.n_steps
        if not (0 <= idx < self.n_steps):
            raise IndexError(f"step={step} 超出 EventTable 范围 [{-self.n_steps}, {self.n_steps - 1}]。")
        return idx

    def at(self, step: int) -> Dict[str, List[Dict[str, Any]]]:
        """获取第 step 步的全部事件字典副本（支持 -1 取最新步，防御调用方原地污染）"""
        idx = self._normalize_step(step)
        bucket = self._by_step.get(idx)
        if not bucket:
            return {}
        return {sym: [dict(r) for r in rows] for sym, rows in bucket.items()}

    def at_symbol(self, step: int, symbol: str) -> List[Dict[str, Any]]:
        """获取第 step 步指定标的的事件记录列表副本（支持 -1 取最新步，防御调用方原地污染）"""
        idx = self._normalize_step(step)
        bucket = self._by_step.get(idx)
        if not bucket:
            return []
        rows = bucket.get(symbol)
        return [dict(r) for r in rows] if rows else []

    def readonly_view(self) -> "EventTable":
        """返回只读视图 EventTable（dates 不可写、symbol_to_idx 不可变，at/at_symbol 返回副本）"""
        ro = object.__new__(EventTable)
        dates_v = self.dates.view()
        dates_v.flags.writeable = False
        ro.dates = dates_v
        ro.n_steps = self.n_steps
        ro.symbols = tuple(self.symbols)
        ro.n_symbols = self.n_symbols
        ro.symbol_to_idx = MappingProxyType(dict(self.symbol_to_idx))
        ro.columns = tuple(self.columns)
        ro._by_step = self._by_step
        ro.df = self.df
        row_steps_v = self._row_steps.view()
        row_steps_v.flags.writeable = False
        ro._row_steps = row_steps_v
        return ro

    def query(self, **conds: Any) -> pl.DataFrame:
        """
        通用正查/反查/多条件查询，返回标准 Polars DataFrame（可直接 `['col']` 取列）。
        支持标量相等、list/tuple/set 集合包含与 None 判空。
        """
        return _query_polars_df(self.df, conds, "EventTable")

    def slice(self, end: int, *, start: int = 0) -> "EventTable":
        """截取时间区间 [start:end] 并重排步索引（start 强制关键字防位置误传，同步截断 df 确保零未来泄漏）"""
        if not (0 <= start < end <= self.n_steps):
            raise ValueError(f"非法事件切片区间 [{start}:{end}]。")
        sliced: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
            step - start: bucket
            for step, bucket in self._by_step.items()
            if start <= step < end
        }
        if self._row_steps.size > 0:
            row_mask = (self._row_steps >= start) & (self._row_steps < end)
            sliced_df = self.df.filter(pl.Series(row_mask))
            sliced_steps = self._row_steps[row_mask] - start
        else:
            sliced_df = self.df
            sliced_steps = self._row_steps
        return EventTable(
            dates=self.dates[start:end],
            symbols=self.symbols,
            columns=self.columns,
            by_step=sliced,
            df=sliced_df,
            _row_steps=sliced_steps,
        )

    def to_mask(
        self,
        *,
        where: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> np.ndarray:
        """导出 (T, N) bool 事件触发掩码（可选 where(row) 谓词过滤记录）"""
        mask = np.zeros((self.n_steps, self.n_symbols), dtype=np.bool_)
        for step, bucket in self._by_step.items():
            for sym, rows in bucket.items():
                s_idx = self.symbol_to_idx.get(sym)
                if s_idx is None or not rows:
                    continue
                if where is None or any(bool(where(dict(r))) for r in rows):
                    mask[step, s_idx] = True
        return mask

    def to_matrix(
        self,
        col: Optional[str] = None,
        *,
        agg: Literal["sum", "mean", "last", "first", "max", "min", "count"] = "sum",
        fill_value: float = np.nan,
    ) -> np.ndarray:
        """
        将离散事件按 (step, symbol) 聚合为 (T, N) float64 矩阵，供向量化信号/回测使用。
        当 agg='count' 且 col=None 时直接统计事件条数；指定 col 时统计非空且有限值条数。
        """
        if agg not in _VALID_EVENT_AGGS:
            raise ValueError(f"不支持的聚合方式 '{agg}'，可选: {_VALID_EVENT_AGGS}")
        if agg != "count":
            if col is None:
                raise ValueError(f"agg='{agg}' 时必须指定数值列名 col。")
            if col not in self.columns:
                raise KeyError(f"EventTable 中不存在列 '{col}'。可用列: {self.columns}")
        elif col is not None and col not in self.columns:
            raise KeyError(f"EventTable 中不存在列 '{col}'。可用列: {self.columns}")

        mat = np.full((self.n_steps, self.n_symbols), fill_value, dtype=np.float64)
        for step, bucket in self._by_step.items():
            for sym, rows in bucket.items():
                s_idx = self.symbol_to_idx.get(sym)
                if s_idx is None:
                    continue
                if agg == "count" and col is None:
                    mat[step, s_idx] = float(len(rows))
                    continue

                vals: List[float] = []
                for r in rows:
                    v = r.get(col)
                    if v is not None:
                        fv = float(v)
                        if np.isfinite(fv):
                            vals.append(fv)

                if agg == "count":
                    mat[step, s_idx] = float(len(vals))
                    continue
                if not vals:
                    continue
                if agg == "sum":
                    mat[step, s_idx] = float(sum(vals))
                elif agg == "mean":
                    mat[step, s_idx] = float(sum(vals) / len(vals))
                elif agg == "first":
                    mat[step, s_idx] = vals[0]
                elif agg == "last":
                    mat[step, s_idx] = vals[-1]
                elif agg == "max":
                    mat[step, s_idx] = max(vals)
                elif agg == "min":
                    mat[step, s_idx] = min(vals)
        return mat

    @property
    def total_events(self) -> int:
        return sum(len(rows) for bucket in self._by_step.values() for rows in bucket.values())

    def __repr__(self) -> str:
        return (
            f"<EventTable: T={self.n_steps}, N={self.n_symbols}, "
            f"events={self.total_events}, active_steps={len(self._by_step)}>"
        )


class FieldTable:
    """
    静态属性/板块表容器（原生适配 cq.data.fields.read()）

    支持 1:1（申万行业/上市日期）与 1:N（概念板块）静态映射，
    提供单股查询 get()、向量化布尔掩码 mask() 与分组标签数组 labels()。
    """

    def __init__(
        self,
        symbols: Sequence[str],
        columns: Sequence[str],
        by_symbol: Dict[str, List[Dict[str, Any]]],
        *,
        df: Optional[pl.DataFrame] = None,
    ):
        self.symbols: Sequence[str] = [str(s) for s in symbols]
        self.n_symbols: int = len(self.symbols)
        self.columns: Sequence[str] = list(columns)
        self._by_symbol: Dict[str, List[Dict[str, Any]]] = by_symbol
        if df is not None:
            self.df: pl.DataFrame = df
        else:
            all_rows = [r for sym in self.symbols for r in by_symbol.get(sym, [])]
            self.df = (
                pl.DataFrame(all_rows)
                if all_rows
                else pl.DataFrame({c: [] for c in self.columns})
            )

    @classmethod
    def from_df(
        cls,
        df: Union[pl.DataFrame, pl.LazyFrame],
        symbols: Sequence[str],
    ) -> "FieldTable":
        """从 Polars DataFrame/LazyFrame 构建按 Panel 标的池对齐的 FieldTable"""
        df_in = _collect_polars_df(df, "fields")
        sym_list = [str(s) for s in symbols]

        if df_in.is_empty():
            return cls(symbols=sym_list, columns=df_in.columns, by_symbol={}, df=df_in)

        if "symbol" not in df_in.columns:
            raise ValueError("FieldTable 缺失必需列: 'symbol'")
        if df_in["symbol"].null_count() > 0:
            raise ValueError("FieldTable 的 'symbol' 列包含 null 值。")
        attr_cols = [c for c in df_in.columns if c != "symbol"]
        if not attr_cols:
            raise ValueError("FieldTable 除 'symbol' 外至少需要 1 个属性列。")

        df_filtered = df_in.with_columns(pl.col("symbol").cast(pl.String)).filter(
            pl.col("symbol").is_in(sym_list)
        )
        by_symbol: Dict[str, List[Dict[str, Any]]] = {}
        for row in df_filtered.to_dicts():
            sym = row["symbol"]
            by_symbol.setdefault(sym, []).append(row)

        return cls(
            symbols=sym_list,
            columns=list(df_in.columns),
            by_symbol=by_symbol,
            df=df_filtered,
        )

    def get(self, symbol: str) -> List[Dict[str, Any]]:
        """获取指定标的全部静态属性记录列表副本（防御调用方原地污染，无记录返回 []）"""
        rows = self._by_symbol.get(symbol)
        return [dict(r) for r in rows] if rows else []

    def readonly_view(self) -> "FieldTable":
        """返回只读视图 FieldTable"""
        ro = object.__new__(FieldTable)
        ro.symbols = tuple(self.symbols)
        ro.n_symbols = self.n_symbols
        ro.columns = tuple(self.columns)
        ro._by_symbol = self._by_symbol
        ro.df = self.df
        return ro

    def query(self, **conds: Any) -> pl.DataFrame:
        """
        通用正查/反查/多条件查询，返回标准 Polars DataFrame（可直接 `['col']` 取列）。
        示例：`ft.query(symbol='sh.600000')['industry']`、`ft.query(industry='银行')['symbol']`。
        """
        return _query_polars_df(self.df, conds, "FieldTable")

    def mask(self, col: str, value: Any) -> np.ndarray:
        """
        生成长度 (N,) 的布尔掩码，用于向量化选股池过滤。
        若 value 为 list/tuple/set，按集合包含匹配；否则按相等匹配。
        """
        if col not in self.columns:
            raise KeyError(f"FieldTable 中不存在列 '{col}'。可用列: {self.columns}")
        is_multi = isinstance(value, (list, tuple, set, frozenset))
        target_set = set(value) if is_multi else None

        out = np.zeros(self.n_symbols, dtype=np.bool_)
        for i, sym in enumerate(self.symbols):
            rows = self._by_symbol.get(sym)
            if not rows:
                continue
            if is_multi:
                if any(r.get(col) in target_set for r in rows):
                    out[i] = True
            else:
                if any(r.get(col) == value for r in rows):
                    out[i] = True
        return out

    def labels(self, col: str, *, default: Any = None) -> np.ndarray:
        """
        导出长度 (N,) 的分组标签数组（取每只标的的首条非空记录，适用于 1:1 行业分类等）。
        缺失或字段为 None 时填充 default。
        """
        if col not in self.columns:
            raise KeyError(f"FieldTable 中不存在列 '{col}'。可用列: {self.columns}")
        out = np.empty(self.n_symbols, dtype=object)
        for i, sym in enumerate(self.symbols):
            rows = self._by_symbol.get(sym)
            val = None
            if rows:
                for row in rows:
                    v = row.get(col)
                    if v is not None:
                        val = v
                        break
            out[i] = default if val is None else val
        return out

    def __repr__(self) -> str:
        return (
            f"<FieldTable: N={self.n_symbols}, mapped={len(self._by_symbol)}, "
            f"columns={self.columns}>"
        )
