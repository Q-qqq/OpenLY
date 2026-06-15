"""运行 ViewModel —— 训练运行消息输出和进度管理。

从 ``APP.Ops.run.RunMes(QObject)`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable


class RunViewModel(Observable):
    """训练运行管理的 ViewModel —— 输出消息和进度跟踪。"""

    message_appended = Signal(str)  # 日志消息
    progress_updated = Signal(int, int)  # (current, total)
    run_started = Signal()
    run_finished = Signal()
    run_interrupted = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._messages: list[str] = []
        self._current: int = 0
        self._total: int = 0
        self._is_running: bool = False

    @property
    def messages(self) -> list[str]:
        return list(self._messages)

    @property
    def is_running(self) -> bool:
        return self._is_running

    def start(self, total: int = 0) -> None:
        """开始新的运行。"""
        self._messages.clear()
        self._current = 0
        self._total = total
        self.set_prop("is_running", True)
        self.run_started.emit()

    def log(self, message: str) -> None:
        """追加日志消息。"""
        self._messages.append(message)
        self.message_appended.emit(message)

    def update_progress(self, current: int, message: str = "") -> None:
        """更新进度。

        Args:
            current: 当前进度值。
            message: 可选的进度描述消息。
        """
        self._current = current
        self.progress_updated.emit(current, self._total)
        if message:
            self.log(message)

    def finish(self) -> None:
        """完成运行。"""
        self._current = self._total
        self.set_prop("is_running", False)
        self.run_finished.emit()

    def interrupt(self) -> None:
        """中断运行。"""
        self.set_prop("is_running", False)
        self.run_interrupted.emit()

    def clear(self) -> None:
        """清除消息。"""
        self._messages.clear()
