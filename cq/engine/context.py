"""
共享只读步进上下文基类 (cq.engine.context)

作为 `SignalContext`（信号状态机）与 `BarContext`（策略事件循环）的单一事实来源（SSOT），
将所有行情、复权、量额、掩码、extra 与平行容器（matrix / events / fields）
统一暴露为截至当前步 `[:step+1]` 的零拷贝只读视图，
与 `Panel` 保持完全一致的字典下标与 `(time, symbol)` 维度心智（`[-1]` 取当步，`[-20:]` 取窗口）。
"""

from collections.abc import Iterator, Mapping
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar, Union
import numpy as np

from cq.engine.matrix import Matrix
from cq.engine.panel import Panel
from cq.engine.panel_ops import _dispatch_getitem, _readonly_array_view
from cq.engine.tables import EventTable, FieldTable

_T = TypeVar("_T")


class _StepContainerProxy(Mapping[str, _T]):
    """轻量只读字典代理：按当前步实时返回截断/只读平行容器视图，支持完整 Mapping 协议"""

    __slots__ = ("_source", "_transform", "_label", "_cache")

    def __init__(
        self,
        source: Mapping[str, Any],
        transform: Callable[[Any], _T],
        label: str,
        *,
        cache_per_step: bool = False,
    ) -> None:
        self._source = source
        self._transform = transform
        self._label = label
        self._cache: Optional[Dict[str, _T]] = {} if cache_per_step else None

    def _clear_cache(self) -> None:
        if self._cache is not None:
            self._cache.clear()

    def __getitem__(self, name: str) -> _T:
        if name not in self._source:
            raise KeyError(f"{self._label} 中不存在 '{name}'。")
        if self._cache is not None:
            cached = self._cache.get(name)
            if cached is not None:
                return cached
            val = self._transform(self._source[name])
            self._cache[name] = val
            return val
        return self._transform(self._source[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._source)

    def __len__(self) -> int:
        return len(self._source)

    def __contains__(self, name: object) -> bool:
        return name in self._source


class _BaseStepContext:
    """
    物理 `[:step+1]` 只读隔离步进上下文基类

    所有行情、量额、掩码、extra 与平行容器（matrix / events / fields）均以只读隔离视图暴露，
    严禁用户回调原地篡改底层 Panel 缓冲或窥探未来时间步。
    """

    def __init__(self, panel: Panel) -> None:
        self._panel = panel
        self._symbols: Tuple[str, ...] = tuple(panel.symbols)
        self._step: int = 0
        self.state: Dict[str, Any] = {}
        self._matrix_proxy: _StepContainerProxy[Matrix] = _StepContainerProxy(
            panel.matrix,
            lambda m: m._prefix_readonly_view(self._step + 1),
            "Panel.matrix",
        )
        self._events_proxy: _StepContainerProxy[EventTable] = _StepContainerProxy(
            panel.events,
            lambda ev: ev.slice(self._step + 1).readonly_view(),
            "Panel.events",
            cache_per_step=True,
        )
        self._fields_proxy: _StepContainerProxy[FieldTable] = _StepContainerProxy(
            panel.fields,
            lambda fd: fd.readonly_view(),
            "Panel.fields",
        )

    def _set_step(self, step: int) -> None:
        """推进时间步并清空单步 EventTable 切片缓存，避免同 Bar 重复 filter"""
        self._step = step
        self._events_proxy._clear_cache()

    # ---- 时间与标的基础属性 ----

    @property
    def step(self) -> int:
        return self._step

    @property
    def timestamp(self) -> int:
        return int(self._panel.dates[self._step])

    @property
    def dates(self) -> np.ndarray:
        """截至当前步的时间戳只读视图 (step+1,)"""
        return _readonly_array_view(self._panel.dates[: self._step + 1])

    @property
    def symbols(self) -> Tuple[str, ...]:
        """不可变标的代码元组（零每步拷贝开销）"""
        return self._symbols

    @property
    def n_symbols(self) -> int:
        return self._panel.n_symbols

    def symbol_idx(self, symbol: Union[str, int, np.integer]) -> int:
        """O(1) 解析标的代码或整数索引"""
        return self._panel.get_symbol_idx(symbol)

    # ---- 行情、复权、量额与掩码 `[:step+1]` 只读视图 ----

    @property
    def open(self) -> np.ndarray:
        return _readonly_array_view(self._panel.open[: self._step + 1])

    @property
    def high(self) -> np.ndarray:
        return _readonly_array_view(self._panel.high[: self._step + 1])

    @property
    def low(self) -> np.ndarray:
        return _readonly_array_view(self._panel.low[: self._step + 1])

    @property
    def close(self) -> np.ndarray:
        return _readonly_array_view(self._panel.close[: self._step + 1])

    @property
    def adj_open(self) -> np.ndarray:
        return _readonly_array_view(self._panel.adj_open[: self._step + 1])

    @property
    def adj_high(self) -> np.ndarray:
        return _readonly_array_view(self._panel.adj_high[: self._step + 1])

    @property
    def adj_low(self) -> np.ndarray:
        return _readonly_array_view(self._panel.adj_low[: self._step + 1])

    @property
    def adj_close(self) -> np.ndarray:
        return _readonly_array_view(self._panel.adj_close[: self._step + 1])

    @property
    def volume(self) -> Optional[np.ndarray]:
        if self._panel.volume is None:
            return None
        return _readonly_array_view(self._panel.volume[: self._step + 1])

    @property
    def amount(self) -> Optional[np.ndarray]:
        if self._panel.amount is None:
            return None
        return _readonly_array_view(self._panel.amount[: self._step + 1])

    @property
    def can_buy(self) -> np.ndarray:
        return _readonly_array_view(self._panel.can_buy[: self._step + 1])

    @property
    def can_sell(self) -> np.ndarray:
        return _readonly_array_view(self._panel.can_sell[: self._step + 1])

    # ---- 统一防未来多维索引（覆盖内置行情/掩码列 + extra）----

    def __getitem__(self, key: Any) -> Any:
        """
        统一 `[:step+1]` 只读多维索引（内置列 + extra）：
        - `ctx['adj_close']` -> (step+1, N) 只读视图
        - `ctx['pe', -1]` -> (N,) 扩展列当前步只读视图
        - `ctx['close', -1, 'sh.600000']` -> float 单股当前收盘价
        - `ctx['adj_close', -20:, 'sh.600000']` -> (<=20,) 单股近 20 根只读视图
        """
        return _dispatch_getitem(
            key,
            self._panel._get_array,
            self._panel.symbol_to_idx,
            self._panel.n_symbols,
            "Panel",
            time_end=self._step + 1,
            readonly=True,
            error_msg="Context 下标格式必须为 ctx[col]、ctx[col, time] 或 ctx[col, time, symbol]。",
        )

    # ---- matrix / events / fields 平行容器只读代理（与 Panel 完全对称）----

    @property
    def matrix(self) -> Mapping[str, Matrix]:
        """平行二维矩阵只读映射：ctx.matrix['us'] 返回 [:step+1] 只读 Matrix 前缀视图"""
        return self._matrix_proxy

    @property
    def events(self) -> Mapping[str, EventTable]:
        """离散事件表只读映射：ctx.events['ev'] 返回 [:step+1] 截断只读 EventTable（支持 .at(-1)）"""
        return self._events_proxy

    @property
    def fields(self) -> Mapping[str, FieldTable]:
        """静态属性表只读映射：ctx.fields['ind'] 返回只读 FieldTable"""
        return self._fields_proxy
