"""无边框对话框模块。

提供 ``FramelessDialog`` —— 自定义标题栏的无边框 ``QDialog``。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Property, Qt, QSize
from PySide6.QtGui import QColor, QPixmap, QMouseEvent
from PySide6.QtWidgets import QDialog

from openly.share import ROOT
from openly.ui.framework.cursor import CursorDirection
from openly.ui.framework.resize_mixin import ResizableWindowMixin
from openly.ui.framework.window_border import WindowBorder

_DEFAULT_LOGO = ROOT / "APP" / "resources" / "images" / "logo.png"


class FramelessDialog(QDialog, ResizableWindowMixin):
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
        self._logo_path = Path(logo_path) if logo_path else _DEFAULT_LOGO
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
        # Logo
        self.ui.Dialog_logo_l.setMinimumSize(QSize(24, 24))
        self.ui.Dialog_logo_l.setMaximumSize(QSize(24, 24))
        logo = QPixmap(str(self._logo_path))
        if not logo.isNull():
            self.ui.Dialog_logo_l.setPixmap(logo.scaled(QSize(24, 24)))
        self.ui.Dialog_logo_l.setScaledContents(True)
        self.ui.Dialog_logo_l.setText("")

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

    def set_title(self, title: str) -> None:
        """设置标题栏文本。"""
        if self.ui:
            self.ui.Dialog_title_l.setText(title)

    # ── 鼠标事件（委托给混入） ──

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_press(event, "Dialog_head_f")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_move(event, "Dialog_head_f")

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._handle_mouse_release(event)
