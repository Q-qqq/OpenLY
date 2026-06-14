"""平滑滚动列表视图模块。

提供 ``SmoothListView`` —— 带水平平滑滚动动画的自定义 ``QListView``。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QEvent, QTimer
from PySide6.QtWidgets import QListView, QScrollBar
from PySide6.QtGui import QWheelEvent


class SmoothListView(QListView):
    """自定义 QListView，支持水平平滑滚动动画。

    默认水平布局，左到右流动，禁用垂直滚动。
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)

        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)

        # 水平滚动动画
        self.horizontal_animation = QPropertyAnimation()
        self.horizontal_animation.setTargetObject(self.horizontalScrollBar())
        self.horizontal_animation.setPropertyName(b"value")
        self.horizontal_animation.setEasingCurve(QEasingCurve.OutCubic)
        self.horizontal_animation.setDuration(200)

        self.horizontal_step = 20
        self.viewport().installEventFilter(self)

    def setSmoothScrollStep(self, horizontal_step: int | None = None) -> None:
        """设置平滑滚动步长。

        Args:
            horizontal_step: 水平滚动步长（像素）。
        """
        if horizontal_step is not None:
            self.horizontal_step = horizontal_step

    def wheelEvent(self, event: QWheelEvent) -> None:
        """处理滚轮事件，转换为平滑的水平滚动。"""
        if self.horizontal_animation.state() == QPropertyAnimation.Running:
            self.horizontal_animation.stop()

        h_scrollbar = self.horizontalScrollBar()
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()

        if not pixel_delta.isNull():
            scroll_amount = pixel_delta.x() or pixel_delta.y()
        else:
            scroll_amount = angle_delta.x() or angle_delta.y()

        if scroll_amount != 0:
            current_value = h_scrollbar.value()
            target_value = current_value - scroll_amount * self.horizontal_step / 120
            target_value = max(
                h_scrollbar.minimum(), min(target_value, h_scrollbar.maximum())
            )
            self.horizontal_animation.setStartValue(current_value)
            self.horizontal_animation.setEndValue(int(target_value))
            self.horizontal_animation.start()

        event.accept()

    def scrollToSmooth(self, index, hint=QListView.ScrollHint.EnsureVisible) -> None:
        """平滑滚动到指定索引。

        Args:
            index: 模型索引。
            hint: 滚动提示。
        """
        self.scrollTo(index, hint)
        rect = self.visualRect(index)
        content_x = rect.x()

        if self.horizontal_animation.state() == QPropertyAnimation.Running:
            self.horizontal_animation.stop()

        current_value = self.horizontalScrollBar().value()
        target_value = content_x

        self.horizontal_animation.setStartValue(current_value)
        self.horizontal_animation.setEndValue(target_value)
        self.horizontal_animation.start()

    def keyPressEvent(self, event) -> None:
        """将上下箭头映射为左右箭头，保持水平导航。"""
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            if key == Qt.Key.Key_Up:
                mapped_key = Qt.Key.Key_Left
            else:
                mapped_key = Qt.Key.Key_Right
            event = type(event)(
                event.type(), mapped_key, event.modifiers()
            )
        super().keyPressEvent(event)
