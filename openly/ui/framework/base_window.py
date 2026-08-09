"""无边框主窗口模块。

提供 ``MainWindow`` —— 自定义标题栏的无边框 ``QMainWindow``。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPixmap, QMouseEvent
from PySide6.QtWidgets import QApplication, QMainWindow

from openly.share import ROOT
from openly.ui.framework.cursor import CursorDirection
from openly.ui.framework.resize_mixin import ResizableWindowMixin


# 默认 Logo 路径
_DEFAULT_LOGO = ROOT / "APP" / "resources" / "images" / "logo.png"


class MainWindow(QMainWindow, ResizableWindowMixin):
    """无边框主窗口，带自定义标题栏和边缘调整大小功能。

    子类应设置 ``self.ui`` 为 Qt Designer UI 对象，
    并调用 ``self.init(logo_path=...)``。
    """

    def __init__(self, logo_path: str | Path | None = None) -> None:
        super().__init__()
        self._init_resize_mixin()
        self.ui = None
        self._logo_path = Path(logo_path) if logo_path else _DEFAULT_LOGO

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

        # Logo
        self.ui.Logo_l.setMinimumSize(QSize(24, 24))
        self.ui.Logo_l.setMaximumSize(QSize(24, 24))
        logo = QPixmap(str(self._logo_path))
        if not logo.isNull():
            self.ui.Logo_l.setPixmap(logo.scaled(QSize(24, 24)))
        self.ui.Logo_l.setScaledContents(True)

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

        self.ui.More_pb.setText("☰")  # ☰
        self.ui.Min_pb.setText("_")
        self.ui.Close_pb.setText("X")
        self.ui.Max_pb.setText("口")  # 口
        self.ui.Restore_pb.setText("⛶")  # ⛶

        # 信号连接
        self.ui.Min_pb.clicked.connect(self.on_min)
        self.ui.Close_pb.clicked.connect(self.on_exit)
        self.ui.Max_pb.clicked.connect(self.on_max)
        self.ui.Restore_pb.clicked.connect(self.on_restore)

    def set_title(self, title: str) -> None:
        """设置标题栏文本。"""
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

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_press(event, "Head_f")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        restore_cb = None
        if self.ui and self.ui.Restore_pb.isVisible():
            restore_cb = self.on_restore
        self._handle_mouse_move(event, "Head_f", on_restore_callback=restore_cb)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_release(event)
