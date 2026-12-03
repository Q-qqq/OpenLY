"""无边框对话框模块。

提供 ``FramelessDialog`` —— 自定义标题栏的无边框 ``QDialog``。
"""

from __future__ import annotations

import asyncio
import asyncio.tasks as tasks_mod
from pathlib import Path

from PySide6.QtCore import Property, Qt, QSize
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import QDialog

from openly.ui.framework.cursor import CursorDirection
from openly.ui.framework.logo import LOGO_PATH, LOGO_SIDE_DIALOG, apply_logo
from openly.ui.framework.resize_mixin import ResizableWindowMixin
from openly.ui.framework.retranslate_mixin import RetranslateMixin
from openly.ui.framework.window_border import WindowBorder


class FramelessDialog(RetranslateMixin, QDialog, ResizableWindowMixin):
    """无边框对话框，带自定义标题栏和边缘调整大小功能。

    子类应设置 ``self.ui`` 为 Qt Designer UI 对象，
    并调用 ``self.init_ui(logo_path=...)``。
    """

    def __init__(
        self, parent=None, logo_path: str | Path | None = None
    ) -> None:
        # 主题可能在 QDialog 构造期间写入 qproperty，先备好字段
        self._frame_color = QColor("#2a3a5f")
        self._border: WindowBorder | None = None
        super().__init__(parent)
        self._init_resize_mixin()
        self.ui = None
        self._logo_path = Path(logo_path) if logo_path else LOGO_PATH
        # 样式表 border 在无边框窗口上不可见，改由叠层绘制
        self._border = WindowBorder(self)
        self._border.set_color(self._frame_color)

    @staticmethod
    def _qcolor(value: str | QColor) -> QColor:
        """将字符串转为 QColor，已为 QColor 时原样返回。"""
        return QColor(value) if isinstance(value, str) else QColor(value)

    @Property(QColor)
    def frameColor(self) -> QColor:
        """外边框颜色，由主题 QSS 的 ``qproperty-frameColor`` 设置。"""
        return self._frame_color

    @frameColor.setter
    def frameColor(self, value: QColor | str) -> None:
        self._frame_color = self._qcolor(value)
        if self._border is not None:
            self._border.set_color(self._frame_color)

    def init_ui(self) -> None:
        """初始化窗口样式和标题栏。子类应在 setupUi 后调用。"""
        self._init_window()
        self._init_menu()

    def _init_window(self) -> None:
        if self.ui is None:
            return
        apply_logo(self.ui.Dialog_logo_l, LOGO_SIDE_DIALOG, self._logo_path)

        self.ui.Dialog_title_l.setMaximumHeight(32)
        self.ui.Close_pb.setMinimumSize(QSize(32, 32))
        self.ui.Close_pb.setMaximumSize(QSize(32, 32))
        self.ui.Dialog_head_f.setMinimumHeight(35)
        self.ui.Dialog_head_f.setMaximumHeight(35)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)

    def _init_menu(self) -> None:
        if self.ui is None:
            return
        self.ui.Close_pb.setText("X")
        self.ui.Close_pb.setFlat(True)
        self.ui.Close_pb.setAutoDefault(False)  # 禁止回车键触发
        self.ui.Close_pb.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 禁止获取焦点
        self.ui.Close_pb.clicked.connect(self.on_exit)

    def on_exit(self) -> None:
        self.close()

    def exec(self) -> int:
        """模态执行，期间临时释放 asyncio 的 current-task 占用。

        ``QDialog.exec()`` 会开一个嵌套的 Qt 事件循环，但 asyncio 并不知道；
        它仍把调用方 Task 记为 ``_current_tasks[loop]``。此时任何协程被驱动
        （例如 ``QTimer.singleShot(0, ...)`` 里 ``create_task`` 的任务、
        或 ``asyncio.to_thread`` 完成后唤醒的任务）都会撞上
        ``_enter_task`` 的守卫，抛出::

            RuntimeError: Cannot enter into task <B> while another task <A>
            is being executed.

        典型触发链：asyncSlot 里 ``_apply_filters()`` 用 QTimer 推迟了筛选刷新，
        紧接着弹出「转换完成」模态框；筛选协程在线程池返回时被唤醒，
        于是报错、任务被丢弃。

        这里在进入嵌套循环前把 current-task 记录摘下，退出时还原，
        使嵌套循环期间被驱动的协程能正常运行。

        Returns:
            ``QDialog.exec()`` 的返回值。
        """
        loop = self._running_loop()
        if loop is None:
            return super().exec()

        # 仅 Python 3.12+ 有此内部表；缺失时直接走原生实现
        current_tasks = getattr(tasks_mod, "_current_tasks", None)
        if current_tasks is None:
            return super().exec()

        saved = current_tasks.pop(loop, None)
        try:
            return super().exec()
        finally:
            if saved is not None:
                current_tasks[loop] = saved

    @staticmethod
    def _running_loop() -> asyncio.AbstractEventLoop | None:
        """返回正在运行的 asyncio 事件循环；无循环时返回 None。"""
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            return None

    def set_title(self, title: str) -> None:
        """设置标题栏文本。"""
        if self.ui:
            self.ui.Dialog_title_l.setText(title)

    # ── 鼠标事件（委托给混入） ──

    def nativeEvent(self, eventType: object, message: int) -> object:
        """边缘位置同步临时拖拉光标，不改窗口默认光标。"""
        handled = self._native_resize_event(eventType, message)
        if handled is not None:
            return handled
        return super().nativeEvent(eventType, message)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_press(event, "Dialog_head_f")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_move(event, "Dialog_head_f")

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_release(event)
