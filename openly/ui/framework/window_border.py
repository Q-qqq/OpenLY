"""无边框窗口的外边框叠层。

样式表 ``border`` 画在客户区最外一圈，会被铺满的子控件盖住，
在 Windows 无边框窗口上最外一像素还会被系统裁掉。
本控件盖在所有子控件之上，只画边框，鼠标事件穿透。
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QTimer, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from openly.share import LOGGER

_BORDER_WIDTH = 2


class WindowBorder(QWidget):
    """盖在无边框窗口最上层的一圈实色边框。"""

    def __init__(self, parent: QWidget) -> None:
        """创建边框叠层并跟着父窗口改变大小。

        Args:
            parent: 要加边框的无边框窗口。
        """
        super().__init__(parent)
        self._color = QColor("#2a3a5f")
        self.setObjectName("WindowBorder")
        # 应用级 QSS 会给 QWidget 填不透明背景；用对象名压过它，中间保持透明
        self.setStyleSheet(
            "QWidget#WindowBorder { background: transparent; border: none; }"
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        parent.installEventFilter(self)
        self._sync()

    def set_color(self, color: QColor) -> None:
        """更新边框颜色。

        Args:
            color: 边框颜色。
        """
        self._color = QColor(color)
        self.update()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """父窗口缩放、显示或新增子控件时，把边框保持在最上层。"""
        if watched is self.parentWidget():
            event_type = event.type()
            if event_type in (QEvent.Type.Resize, QEvent.Type.Show):
                self._sync()
                if event_type == QEvent.Type.Show:
                    # setupUi 可能在 Show 之后才把子控件抬到最前，下一拍再压回去
                    QTimer.singleShot(0, self._sync)
            elif event_type == QEvent.Type.ChildAdded and event.child() is not self:
                self.raise_()
        return False

    def paintEvent(self, event: QPaintEvent) -> None:
        """画上下左右四条边，中间不填色。"""
        try:
            painter = QPainter(self)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._color)
            width = self.width()
            height = self.height()
            thickness = _BORDER_WIDTH
            painter.drawRect(0, 0, width, thickness)
            painter.drawRect(0, height - thickness, width, thickness)
            painter.drawRect(0, 0, thickness, height)
            painter.drawRect(width - thickness, 0, thickness, height)
        except Exception:
            LOGGER.exception("绘制窗口外边框失败")

    def _sync(self) -> None:
        """铺满父窗口并抬到所有子控件之上。"""
        parent = self.parentWidget()
        if parent is None:
            return
        self.setGeometry(parent.rect())
        self.raise_()
