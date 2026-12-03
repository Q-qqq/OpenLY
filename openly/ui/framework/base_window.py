"""无边框主窗口模块。

提供 ``MainWindow`` —— 自定义标题栏的无边框 ``QMainWindow``。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Property, Qt
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import QApplication, QMainWindow

from openly.ui.framework.cursor import CursorDirection
from openly.ui.framework.logo import LOGO_PATH, LOGO_SIDE_WINDOW, apply_logo
from openly.ui.framework.resize_mixin import ResizableWindowMixin
from openly.ui.framework.retranslate_mixin import RetranslateMixin
from openly.ui.framework.window_border import WindowBorder


class MainWindow(RetranslateMixin, QMainWindow, ResizableWindowMixin):
    """无边框主窗口，带自定义标题栏和边缘调整大小功能。

    子类应设置 ``self.ui`` 为 Qt Designer UI 对象，
    并调用 ``self.init(logo_path=...)``。
    """

    def __init__(self, logo_path: str | Path | None = None) -> None:
        # 主题可能在构造期间写入 qproperty，先备好字段
        self._frame_color = QColor("#1f2d4e")
        self._caption_title = ""
        self._border: WindowBorder | None = None
        super().__init__()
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

    def init(self) -> None:
        """初始化窗口样式和标题栏。子类应在 setupUi 后调用。"""
        self._init_window()
        self._init_app_bar()

    def _init_window(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint,
        )
        self.setMouseTracking(True)

    def _init_app_bar(self) -> None:
        """初始化标题栏（Logo、标题、最小化/最大化/关闭按钮）。"""
        if self.ui is None:
            return

        apply_logo(self.ui.Logo_l, LOGO_SIDE_WINDOW, self._logo_path)

        # 按钮可见性
        self.ui.Max_pb.setVisible(True)
        self.ui.Restore_pb.setVisible(False)

        # 按钮样式
        for btn in (
            self.ui.More_pb,
            self.ui.Min_pb,
            self.ui.Close_pb,
            self.ui.Max_pb,
            self.ui.Restore_pb,
        ):
            btn.setFlat(True)
            btn.setAutoDefault(False)  # 禁止回车键触发
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 禁止获取焦点

        self._apply_caption_buttons()

        # 信号连接
        self.ui.Min_pb.clicked.connect(self.on_min)
        self.ui.Close_pb.clicked.connect(self.on_exit)
        self.ui.Max_pb.clicked.connect(self.on_max)
        self.ui.Restore_pb.clicked.connect(self.on_restore)

    def _apply_caption_buttons(self) -> None:
        """写回标题栏文字图标。``retranslateUi`` 会把它们清成空字符串。"""
        if self.ui is None:
            return
        self.ui.More_pb.setText("☰")
        self.ui.Min_pb.setText("_")
        self.ui.Close_pb.setText("X")
        self.ui.Max_pb.setText("口")
        self.ui.Restore_pb.setText("⛶")

    def retranslate(self) -> None:
        """语言切换后恢复标题栏文字图标和当前标题。"""
        self._apply_caption_buttons()
        if self._caption_title and self.ui is not None:
            self.ui.Title_l.setText(self._caption_title)

    def set_title(self, title: str) -> None:
        """设置标题栏文本。"""
        self._caption_title = title
        if self.ui:
            self.ui.Title_l.setText(title)

    # ── 窗口操作 ──

    def on_min(self) -> None:
        self.showMinimized()

    def on_max(self) -> None:
        self.ui.Max_pb.setVisible(False)
        self.ui.Restore_pb.setVisible(True)
        self.showMaximized()

    def on_restore(self) -> None:
        self.ui.Max_pb.setVisible(True)
        self.ui.Restore_pb.setVisible(False)
        self.showNormal()

    def on_exit(self) -> None:
        QApplication.instance().quit()

    # ── 鼠标事件（委托给混入） ──

    def nativeEvent(self, eventType: object, message: int) -> object:
        """边缘位置同步临时拖拉光标，不改窗口默认光标。"""
        handled = self._native_resize_event(eventType, message)
        if handled is not None:
            return handled
        return super().nativeEvent(eventType, message)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_press(event, "Head_f")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        restore_cb = None
        if self.ui and self.ui.Restore_pb.isVisible():
            restore_cb = self.on_restore
        self._handle_mouse_move(event, "Head_f", on_restore_callback=restore_cb)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_release(event)
