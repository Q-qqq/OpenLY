"""可调整大小窗口混入模块。

从 ``MainWindow`` 和 ``FramelessDialog`` 中提取共享的边缘调整大小逻辑（约70行重复代码）。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QEvent, QObject, QRect, QPoint
from PySide6.QtGui import QCursor, QMouseEvent
from PySide6.QtWidgets import QWidget

from openly.ui.framework.cursor import CursorDirection


class ResizableWindowMixin:
    """为无边框窗口添加边缘拖动调整大小功能的混入类。

    要求宿主类是 ``QWidget`` 的子类，并具有 ``self.ui`` 属性。

    使用方式::

        class MyWindow(QMainWindow, ResizableWindowMixin):
            def __init__(self):
                super().__init__()
                self._init_resize_mixin()
    """

    # ── 由混入管理的属性 ──

    cursor_direction: CursorDirection
    left_btn_pressed: bool
    drag_point: QPoint

    def _init_resize_mixin(self) -> None:
        """初始化混入属性。在宿主 ``__init__`` 中调用。"""
        self.cursor_direction = CursorDirection.Default
        self.left_btn_pressed = False
        self.drag_point = QPoint(0, 0)
        # 安装事件过滤器，监控子控件添加和鼠标进入事件
        # 解决鼠标从窗口边缘移入子控件时光标无法恢复为 ArrowCursor 的问题
        self_widget: QWidget = self  # type: ignore[assignment]
        self_widget.installEventFilter(self)

    # ── 事件过滤器（光标恢复） ──

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """事件过滤器：监控子控件添加和鼠标进入，确保边缘光标正确恢复。

        当鼠标从窗口边缘（parent 区域）移入子控件时，父窗口的
        ``mouseMoveEvent`` 不再触发，导致 ``get_cursor_direction()``
        无法被调用以恢复默认光标。通过监听子控件的 ``Enter`` 事件来补偿。

        Args:
            watched: 被监控的 QObject。
            event: 被拦截的事件。

        Returns:
            ``False``，不消费事件，正常传递。
        """
        if watched is self:
            # 子控件添加时，递归安装事件过滤器
            if event.type() == QEvent.ChildAdded:
                child = event.child()
                if isinstance(child, QWidget):
                    child.installEventFilter(self)
            return False

        # 子控件鼠标进入 → 恢复默认光标
        # self.setCursor() 只影响父窗口，不会覆盖子控件自己的 cursor；
        # 只有没设置自己 cursor 的子控件会继承父窗口的 resize 光标，需要在此恢复。
        if event.type() == QEvent.Enter and not self.left_btn_pressed:
            if self.cursor_direction != CursorDirection.Default:
                self.cursor_direction = CursorDirection.Default
                self.setCursor(QCursor(Qt.ArrowCursor))  # type: ignore[attr-defined]
        return False

    # ── 光标方向检测 ──

    def get_cursor_direction(self, global_point: QPoint) -> None:
        """根据全局鼠标位置确定光标方向和形状。

        检测鼠标是否在窗口边缘（3px 内），并设置相应的调整大小光标。

        Args:
            global_point: 鼠标的全局坐标。
        """
        padding = 3

        rect: QRect = self.rect()  # type: ignore[attr-defined]
        top_left = self.mapToGlobal(rect.topLeft())  # type: ignore[attr-defined]
        bottom_right = self.mapToGlobal(rect.bottomRight())  # type: ignore[attr-defined]

        x = global_point.x()
        y = global_point.y()

        if top_left.x() + padding >= x >= top_left.x() and top_left.y() + padding >= y >= top_left.y():
            self.cursor_direction = CursorDirection.LeftTop
            self.setCursor(QCursor(Qt.SizeFDiagCursor))  # type: ignore[attr-defined]
        elif bottom_right.x() - padding <= x <= bottom_right.x() and bottom_right.y() - padding <= y <= bottom_right.y():
            self.cursor_direction = CursorDirection.RightBottom
            self.setCursor(QCursor(Qt.SizeFDiagCursor))  # type: ignore[attr-defined]
        elif top_left.x() + padding >= x >= top_left.x() and bottom_right.y() - padding <= y <= bottom_right.y():
            self.cursor_direction = CursorDirection.LeftBottom
            self.setCursor(QCursor(Qt.SizeBDiagCursor))  # type: ignore[attr-defined]
        elif bottom_right.x() >= x >= bottom_right.x() - padding and top_left.y() <= y <= top_left.y() + padding:
            self.cursor_direction = CursorDirection.RightTop
            self.setCursor(QCursor(Qt.SizeBDiagCursor))  # type: ignore[attr-defined]
        elif top_left.x() + padding >= x >= top_left.x():
            self.cursor_direction = CursorDirection.Left
            self.setCursor(QCursor(Qt.SizeHorCursor))  # type: ignore[attr-defined]
        elif bottom_right.x() >= x >= bottom_right.x() - padding:
            self.cursor_direction = CursorDirection.Right
            self.setCursor(QCursor(Qt.SizeHorCursor))  # type: ignore[attr-defined]
        elif top_left.y() <= y <= top_left.y() + padding:
            self.cursor_direction = CursorDirection.Up
            self.setCursor(QCursor(Qt.SizeVerCursor))  # type: ignore[attr-defined]
        elif bottom_right.y() >= y >= bottom_right.y() - padding:
            self.cursor_direction = CursorDirection.Down
            self.setCursor(QCursor(Qt.SizeVerCursor))  # type: ignore[attr-defined]
        else:
            self.cursor_direction = CursorDirection.Default
            self.setCursor(QCursor(Qt.ArrowCursor))  # type: ignore[attr-defined]

    # ── 调整大小几何计算 ──

    def _apply_resize_geometry(
        self, global_point: QPoint, top_left: QPoint, bottom_right: QPoint
    ) -> None:
        """根据当前光标方向计算并应用新的窗口几何。

        Args:
            global_point: 鼠标的全局坐标。
            top_left: 窗口左上角的全局坐标。
            bottom_right: 窗口右下角的全局坐标。
        """
        move_rect = QRect(top_left, bottom_right)
        self_widget: QWidget = self  # type: ignore[assignment]
        min_w = self_widget.minimumWidth()
        min_h = self_widget.minimumHeight()

        if self.cursor_direction == CursorDirection.Left:
            if bottom_right.x() - global_point.x() <= min_w:
                move_rect.setX(top_left.x())
            else:
                move_rect.setX(global_point.x())
        elif self.cursor_direction == CursorDirection.Right:
            move_rect.setWidth(global_point.x() - top_left.x())
        elif self.cursor_direction == CursorDirection.Up:
            if bottom_right.y() - global_point.y() <= min_h:
                move_rect.setY(top_left.y())
            else:
                move_rect.setY(global_point.y())
        elif self.cursor_direction == CursorDirection.Down:
            move_rect.setHeight(global_point.y() - top_left.y())
        elif self.cursor_direction == CursorDirection.LeftTop:
            if bottom_right.x() - global_point.x() <= min_w:
                move_rect.setX(top_left.x())
            else:
                move_rect.setX(global_point.x())
            if bottom_right.y() - global_point.y() <= min_h:
                move_rect.setY(top_left.y())
            else:
                move_rect.setY(global_point.y())
        elif self.cursor_direction == CursorDirection.RightTop:
            move_rect.setWidth(global_point.x() - top_left.x())
            move_rect.setY(global_point.y())
        elif self.cursor_direction == CursorDirection.LeftBottom:
            move_rect.setX(global_point.x())
            move_rect.setHeight(global_point.y() - top_left.y())
        elif self.cursor_direction == CursorDirection.RightBottom:
            move_rect.setWidth(global_point.x() - top_left.x())
            move_rect.setHeight(global_point.y() - top_left.y())

        self_widget.setGeometry(move_rect)

    # ── 鼠标事件处理 ──

    def _handle_mouse_press(self, event: QMouseEvent, header_widget_name: str) -> None:
        """处理鼠标按下事件。

        Args:
            event: 鼠标事件。
            header_widget_name: 可拖动标题栏控件的 objectName。
        """
        if event.button() == Qt.LeftButton:
            if self.cursor_direction != CursorDirection.Default:
                self.left_btn_pressed = True
                self.mouseGrabber()  # type: ignore[attr-defined]
            else:
                header = getattr(self.ui, header_widget_name, None)
                if header is not None and header.geometry().contains(event.pos()):
                    self.left_btn_pressed = True
                    self.drag_point = event.globalPos() - self.frameGeometry().topLeft()  # type: ignore[attr-defined]

    def _handle_mouse_move(
        self,
        event: QMouseEvent,
        header_widget_name: str,
        on_restore_callback: callable | None = None,
    ) -> None:
        """处理鼠标移动事件。

        Args:
            event: 鼠标事件。
            header_widget_name: 可拖动标题栏控件的 objectName。
            on_restore_callback: 从最大化恢复时调用的回调（仅 MainWindow 需要）。
        """
        global_point = event.globalPos()
        rect: QRect = self.rect()  # type: ignore[attr-defined]
        top_left = self.mapToGlobal(rect.topLeft())  # type: ignore[attr-defined]
        bottom_right = self.mapToGlobal(rect.bottomRight())  # type: ignore[attr-defined]

        if not self.left_btn_pressed:
            self.get_cursor_direction(global_point)
        else:
            if self.cursor_direction != CursorDirection.Default:
                self._apply_resize_geometry(global_point, top_left, bottom_right)
            else:
                if on_restore_callback is not None:
                    on_restore_callback()
                self_widget: QWidget = self  # type: ignore[assignment]
                self_widget.move(event.globalPos() - self.drag_point)
                event.accept()

    def _handle_mouse_release(self, event: QMouseEvent) -> None:
        """处理鼠标释放事件。

        Args:
            event: 鼠标事件。
        """
        if event.button() == Qt.LeftButton:
            self.left_btn_pressed = False
            if self.cursor_direction != CursorDirection.Default:
                self.releaseMouse()  # type: ignore[attr-defined]
                self.setCursor(QCursor(Qt.ArrowCursor))  # type: ignore[attr-defined]
