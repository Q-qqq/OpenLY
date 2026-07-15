"""进度条对话框 —— 通用进度显示窗口。

通过 ``ProgressBarDialog.start()`` 创建并显示，返回实例用于后续控制。
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

from openly.ui import progressbarQT_ui
from openly.ui.framework.base_dialog import FramelessDialog


class ProgressBarDialog(FramelessDialog):
    """通用进度条对话框。

    用法::

        dialog = ProgressBarDialog.start("训练", "加载模型...", [0, 100])
        dialog.set_value(50, "Epoch 50/100")
        dialog.reset()

    关闭行为：点击关闭按钮时发射 ``close_requested`` 信号，
    外部调用 ``accept_close()`` 确认关闭；否则忽略关闭事件。
    """

    close_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.ui = progressbarQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        self._min_val: int = 0
        self._max_val: int = 0
        self._close_allowed: bool = False

    # ═══════════════════════════════════════════════════════
    # 静态工厂
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def start(
        title: str, head_text: str, range_vals: list, parent=None
    ) -> ProgressBarDialog:
        """创建进度条对话框，初始化并显示。

        Args:
            title: 对话框标题。
            head_text: 头部提示文本。
            range_vals: ``[min, max]`` 进度范围。
            parent: 可选的父窗口。

        Returns:
            已初始化的 ``ProgressBarDialog`` 实例。
        """
        dialog = ProgressBarDialog(parent)
        dialog._min_val = range_vals[0]
        dialog._max_val = range_vals[1]

        dialog.ui.Dialog_title_l.setText(title)
        dialog.ui.Show_mes_te.setPlainText(head_text)
        dialog.ui.ProgressBar.setRange(dialog._min_val, dialog._max_val)
        dialog.ui.ProgressBar.setValue(dialog._min_val)
        dialog.ui.ProgressBar.setFormat(f"%v/{dialog._max_val}")

        # 范围超过100或为零范围时，弹窗显示进度条
        if (dialog._max_val - dialog._min_val > 100) or (dialog._min_val == dialog._max_val):
            dialog.setWindowFlags(dialog.windowFlags())
            dialog.setModal(True)
            dialog.show()

        return dialog

    # ═══════════════════════════════════════════════════════
    # 实例方法
    # ═══════════════════════════════════════════════════════

    def set_value(self, value: int, text: str = "") -> None:
        """更新进度值和消息。

        Args:
            value: 当前进度值。
            text: 可选的状态消息，追加到消息区域。
        """
        self.ui.ProgressBar.setValue(value)
        if text:
            if self.ui.Show_mes_te.document().lineCount() > 1000:
                self.ui.Show_mes_te.setPlainText("")
            self.ui.Show_mes_te.append(text)
        QApplication.processEvents()

    def reset(self) -> None:
        """重置进度条。"""
        self.ui.ProgressBar.reset()

    def accept_close(self) -> None:
        """允许关闭窗口。连接 ``close_requested`` 信号后调用以确认关闭。"""
        self._close_allowed = True
        self.close()

    # ═══════════════════════════════════════════════════════
    # 内部
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event: QCloseEvent) -> None:
        """拦截关闭事件。

        进度已完成或外部已调用 ``accept_close()`` 时直接关闭；
        否则发射 ``close_requested`` 信号等待确认。
        """
        if self._close_allowed or self._is_complete():
            super().closeEvent(event)
            return
        self.close_requested.emit()
        if self._close_allowed:
            super().closeEvent(event)
        else:
            event.ignore()

    def _is_complete(self) -> bool:
        """进度条是否已走完。"""
        return self.ui.ProgressBar.value() >= self.ui.ProgressBar.maximum()
