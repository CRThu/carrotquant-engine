"""
共享只读步进上下文基类 (cq.engine.context)

作为 `SignalContext`（信号状态机）与 `BarContext`（策略事件循环）的单一事实来源（SSOT），
将所有行情、复权、量额、掩码与 extra 统一暴露为截至当前步 `[:step+1]` 的零拷贝只读视图，
与 `Panel` 保持完全一致的 `(time, symbol)` 维度心智（`[-1]` 取当步，`[-20:]` 取窗口）。
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from cq.engine.panel import Panel, _readonly_array_view
from cq.engine.tables import EventTable, FieldTable


class _BaseStepContext:
    """
    物理 `[:step+1]` 只读隔离步进上下文基类

    所有行情、量额、掩码与 extra 视图均以零拷贝只读视图（writeable=False）暴露，
    严禁用户回调原地篡改底层 Panel 缓冲或窥探未来时间步。
    """

    def __init__(self, panel: Panel) -> None:
        self._panel = panel
        self._symbols: Tuple[str, ...] = tuple(panel.symbols)
        self._step: int = 0
        self.state: Dict[str, Any] = {}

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
        end = self._step + 1
        if isinstance(key, str):
            arr = self._panel._get_array(key)[:end]
            return _readonly_array_view(arr)
        if isinstance(key, tuple) and 1 <= len(key) <= 3:
            arr = self._panel._get_array(key[0])[:end]
            if len(key) == 1:
                return _readonly_array_view(arr)
            if len(key) == 2:
                return self._panel._index_array(
                    arr, time_key=key[1], has_time=True, readonly=True
                )
            return self._panel._index_array(
                arr,
                time_key=key[1],
                sym_key=key[2],
                has_time=True,
                has_sym=True,
                readonly=True,
            )
        raise KeyError(
            "Context 下标格式必须为 ctx[col]、ctx[col, time] 或 ctx[col, time, symbol]。"
        )

    # ---- events / fields 辅助模态防未来访问 ----

    def event(
        self,
        name: str,
        symbol: Optional[str] = None,
    ) -> Union[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
        """查询事件表 name 在当前步的事件记录（不传 symbol 返回 {sym: rows}，传则返回 list[dict]）"""
        if name not in self._panel.events:
            raise KeyError(f"Panel.events 中不存在事件表 '{name}'。")
        et = self._panel.events[name]
        if symbol is None:
            return et.at(self._step)
        return et.at_symbol(self._step, symbol)

    def event_history(self, name: str) -> EventTable:
        """获取截至当前步（含）的事件表只读前缀切片（含截断后的 .df），杜绝未来事件泄漏"""
        if name not in self._panel.events:
            raise KeyError(f"Panel.events 中不存在事件表 '{name}'。")
        return self._panel.events[name].slice(self._step + 1)

    def field(self, name: str) -> FieldTable:
        """获取静态属性表 FieldTable（支持 .df 与 .query(**conds) 正/反查）"""
        if name not in self._panel.fields:
            raise KeyError(f"Panel.fields 中不存在静态表 '{name}'。")
        return self._panel.fields[name]
