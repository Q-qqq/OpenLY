"""进度条对话框 —— 通用进度显示窗口。

通过 ``ProgressBarDialog.start()`` 创建并显示，返回实例用于后续控制。
适配 qasync：``set_value_async()`` 提供 async 版本，用 ``await asyncio.sleep(0)``
替代 ``QApplication.processEvents()``。
"""

from __future__ import annotations

import asyncio

from PySide6.QtCore import Signal
from PySide6.QtGui import QCloseEvent

from openly.ui import progressbarQT_ui
from openly.ui.framework.base_dialog import FramelessDialog


class ProgressBarDialog(FramelessDialog):
    """通用进度条对话框。

    用法::

        dialog = ProgressBarDialog.start("训练", "加载模型...", [0, 100])
        dialog.set_value(50, "Epoch 50/100")

        # 或在 async 上下文中：
        await dialog.set_value_async(50, "Epoch 50/100")

    取消机制：用户点击关闭按钮 → ``stop_requested`` 信号发射 →
    外部检测 ``dialog.is_stop_requested`` → 中断训练 → 调用 ``accept_close()``。
    """

    close_requested = Signal()
    stop_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.ui = progressbarQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        self._min_val: int = 0
        self._max_val: int = 0
        self._close_allowed: bool = False
        self._stop_requested: bool = False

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
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def is_stop_requested(self) -> bool:
        """是否已请求停止（用户点击了关闭）。"""
        return self._stop_requested

    # ═══════════════════════════════════════════════════════
    # 实例方法
    # ═══════════════════════════════════════════════════════

    def set_value(self, value: int, text: str = "") -> None:
        """设置进度值和消息（同步版本）。

        适用于后台线程通过 Signal 调用的场景。
        qasync 接管事件循环后无需 ``processEvents()``，
        主线程在两次 slot 调用之间自动处理绘制事件。

        Args:
            value: 当前进度值。
            text: 可选的状态消息，追加到消息区域。
        """
        self._update_ui(value, text)

    async def set_value_async(self, value: int, text: str = "") -> None:
        """设置进度值和消息（异步版本）。

        用 ``await asyncio.sleep(0)`` 让出控制权给事件循环，
        确保 UI 即时刷新。适用于协程中的直接调用。

        Args:
            value: 当前进度值。
            text: 可选的状态消息，追加到消息区域。
        """
        self._update_ui(value, text)
        await asyncio.sleep(0)

    def reset(self) -> None:
        """重置进度条。"""
        self.ui.ProgressBar.reset()

    def accept_close(self) -> None:
        """允许关闭窗口。

        清理 stop 状态后关闭。外部在检测到 ``is_stop_requested``
        并中断操作后调用此方法以确认关闭。
        """
        self._stop_requested = False
        self._close_allowed = True
        self.close()

    # ═══════════════════════════════════════════════════════
    # 内部
    # ═══════════════════════════════════════════════════════

    def _update_ui(self, value: int, text: str) -> None:
        """更新进度条和消息区域。

        Args:
            value: 当前进度值。
            text: 追加的消息文本。
        """
        self.ui.ProgressBar.setValue(value)
        if text:
            if self.ui.Show_mes_te.document().lineCount() > 1000:
                self.ui.Show_mes_te.setPlainText("")
            self.ui.Show_mes_te.append(text)

    def closeEvent(self, event: QCloseEvent) -> None:
        """拦截关闭事件。

        进度已完成或外部已调用 ``accept_close()`` 时直接关闭；
        否则发射 ``stop_requested`` 信号并忽略关闭事件，
        等待外部中断操作后调用 ``accept_close()``。
        """
        if self._close_allowed or self._is_complete():
            super().closeEvent(event)
            return

        # 用户请求中断 → 通知外部
        self._stop_requested = True
        self.stop_requested.emit()
        self.close_requested.emit()

        if self._close_allowed:
            super().closeEvent(event)
        else:
            event.ignore()

    def _is_complete(self) -> bool:
        """进度条是否已走完。"""
        return self.ui.ProgressBar.value() >= self.ui.ProgressBar.maximum()
