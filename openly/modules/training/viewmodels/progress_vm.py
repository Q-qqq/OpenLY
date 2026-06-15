"""进度条 ViewModel —— 训练/验证/预测进度显示。

从 ``APP.Make.progressbarM.UI_ProgressBar`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable


class ProgressViewModel(Observable):
    """进度条的 ViewModel —— 管理进度状态和消息输出。"""

    progress_started = Signal(str, str, list)  # title, head_text, [min, max]
    progress_updated = Signal(int, str)  # value, message
    progress_reset = Signal()
    progress_closed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._title: str = ""
        self._head_text: str = ""
        self._min_val: int = 0
        self._max_val: int = 0
        self._current: int = 0
        self._messages: list[str] = []
        self._show_dialog: bool = False  # 是否需要弹窗显示

    @property
    def is_large_range(self) -> bool:
        """范围超过100或为零范围时，需要弹窗显示进度条。"""
        return (self._max_val - self._min_val > 100) or (self._min_val == self._max_val)

    def start(self, title: str, head_text: str, range_vals: list[int]) -> None:
        """开始进度条。

        Args:
            title: 标题。
            head_text: 头部文本。
            range_vals: ``[min, max]`` 范围。
        """
        self._title = title
        self._head_text = head_text
        self._min_val = range_vals[0]
        self._max_val = range_vals[1]
        self._current = self._min_val
        self._messages = [head_text]
        self._show_dialog = self.is_large_range
        self.set_prop("show_dialog", self._show_dialog)
        self.progress_started.emit(title, head_text, range_vals)

    def set_value(self, value: int, text: str = "") -> None:
        """更新进度值。

        Args:
            value: 当前值。
            text: 可选的状态消息。
        """
        self.set_prop("current", value)
        if text:
            self._messages.append(text)
            if len(self._messages) > 1000:
                self._messages = self._messages[-500:]
        self.progress_updated.emit(value, text)

    def reset(self) -> None:
        """重置进度条。"""
        self.set_prop("current", self._min_val)
        self._messages.clear()
        self.progress_reset.emit()

    @property
    def is_complete(self) -> bool:
        return self._current >= self._max_val

    @property
    def messages(self) -> list[str]:
        return list(self._messages)
