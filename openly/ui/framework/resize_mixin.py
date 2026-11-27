"""可调整大小窗口混入模块。

从 ``MainWindow`` 和 ``FramelessDialog`` 中提取共享的边缘调整大小逻辑（约70行重复代码）。
边缘拖拉光标用应用级临时覆盖，不修改窗口自己的默认光标。
"""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt, QEvent, QObject, QRect, QPoint
from PySide6.QtGui import QCursor, QMouseEvent
from PySide6.QtWidgets import QApplication, QWidget

from openly.ui.framework.cursor import CursorDirection

# 边缘命中宽度，与原先鼠标检测一致
_EDGE_PADDING = 3
# Windows 上每次移动都会先发 WM_NCHITTEST，用来在子控件上同步光标
_USE_NATIVE_EDGE = sys.platform == "win32"
_WM_NCHITTEST = 0x0084
_native_edge_logged = False
# 当前盖上临时光标的窗口。覆盖光标是应用级的，同一时刻只能有一个
_edge_override_owner: ResizableWindowMixin | None = None

# 非 Windows 与 Windows 共用：临时覆盖光标，离开边缘后 restore，不改窗口默认形状
_QT_CURSOR = {
    CursorDirection.LeftTop: Qt.CursorShape.SizeFDiagCursor,
    CursorDirection.RightBottom: Qt.CursorShape.SizeFDiagCursor,
    CursorDirection.LeftBottom: Qt.CursorShape.SizeBDiagCursor,
    CursorDirection.RightTop: Qt.CursorShape.SizeBDiagCursor,
    CursorDirection.Left: Qt.CursorShape.SizeHorCursor,
    CursorDirection.Right: Qt.CursorShape.SizeHorCursor,
    CursorDirection.Up: Qt.CursorShape.SizeVerCursor,
    CursorDirection.Down: Qt.CursorShape.SizeVerCursor,
}


def _is_windows_msg(eventType: object) -> bool:
    """判断原生事件是不是 Windows 窗口消息。"""
    if eventType == b"windows_generic_MSG" or eventType == "windows_generic_MSG":
        return True
    try:
        return bytes(eventType) == b"windows_generic_MSG"  # type: ignore[arg-type]
    except TypeError:
        return False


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
    moving_window: bool
    drag_point: QPoint

    def _init_resize_mixin(self) -> None:
        """初始化混入属性。在宿主 ``__init__`` 中调用。"""
        self.cursor_direction = CursorDirection.Default
        self.left_btn_pressed = False
        # 按住标题栏拖动窗口；与边缘缩放分开，避免拖到边界后改成调整尺寸
        self.moving_window = False
        self.drag_point = QPoint(0, 0)
        # 子控件 Enter / 窗口 Leave 时同步临时光标，快速划出边缘也能卸掉
        self_widget: QWidget = self  # type: ignore[assignment]
        self_widget.installEventFilter(self)
        self_widget.destroyed.connect(self._clear_edge_override)

    # ── 事件过滤器（光标恢复） ──

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """事件过滤器：离开边缘时卸掉临时拖拉光标。

        临时光标走 ``QApplication.setOverrideCursor()``，不修改窗口自己的 cursor。
        鼠标从边缘进入子控件时，父窗口不再收到 ``mouseMoveEvent``，靠 ``Enter`` 按实时坐标再判断一次。

        Args:
            watched: 被监控的 QObject。
            event: 被拦截的事件。

        Returns:
            ``False``，不消费事件，正常传递。
        """
        if watched is self:
            # 子控件添加时，递归安装事件过滤器
            if event.type() == QEvent.Type.ChildAdded:
                child = event.child()
                if isinstance(child, QWidget):
                    child.installEventFilter(self)
            elif event.type() == QEvent.Type.Leave and not self.left_btn_pressed:
                # 快速划出窗口时不会再有内侧的 mouseMove，在 Leave 上卸掉临时光标
                self.cursor_direction = CursorDirection.Default
                self._clear_edge_override()
            return False

        # 进入子控件后父窗口不再收到 mouseMove，按实时坐标决定是否还停在边缘上。
        # 按住拖动时不在这里改成调整尺寸光标。
        if (
            event.type() == QEvent.Type.Enter
            and not self.left_btn_pressed
            and not self._is_plain_drag()
        ):
            self.get_cursor_direction(QCursor.pos())
        return False

    def _is_plain_drag(self) -> bool:
        """左键按住拖动、且不是从边缘开始的缩放。

        拖动窗口或界面内容时，指针碰到窗口边界也不应改成调整尺寸的光标。

        Returns:
            正在普通拖动时为 ``True``。
        """
        if self.left_btn_pressed and self.cursor_direction != CursorDirection.Default:
            return False
        if self.moving_window or self.left_btn_pressed:
            return True
        return bool(QApplication.mouseButtons() & Qt.LeftButton)

    # ── 光标方向检测 ──

    def _hit_test(self, global_point: QPoint) -> CursorDirection:
        """判断全局坐标落在窗口哪一条边上。

        Args:
            global_point: 鼠标的全局坐标。

        Returns:
            边缘方向；不在边缘上时为 ``Default``。
        """
        padding = _EDGE_PADDING

        rect: QRect = self.rect()  # type: ignore[attr-defined]
        top_left = self.mapToGlobal(rect.topLeft())  # type: ignore[attr-defined]
        bottom_right = self.mapToGlobal(rect.bottomRight())  # type: ignore[attr-defined]

        x = global_point.x()
        y = global_point.y()

        if top_left.x() + padding >= x >= top_left.x() and top_left.y() + padding >= y >= top_left.y():
            return CursorDirection.LeftTop
        if bottom_right.x() - padding <= x <= bottom_right.x() and bottom_right.y() - padding <= y <= bottom_right.y():
            return CursorDirection.RightBottom
        if top_left.x() + padding >= x >= top_left.x() and bottom_right.y() - padding <= y <= bottom_right.y():
            return CursorDirection.LeftBottom
        if bottom_right.x() >= x >= bottom_right.x() - padding and top_left.y() <= y <= top_left.y() + padding:
            return CursorDirection.RightTop
        if top_left.x() + padding >= x >= top_left.x():
            return CursorDirection.Left
        if bottom_right.x() >= x >= bottom_right.x() - padding:
            return CursorDirection.Right
        if top_left.y() <= y <= top_left.y() + padding:
            return CursorDirection.Up
        if bottom_right.y() >= y >= bottom_right.y() - padding:
            return CursorDirection.Down
        return CursorDirection.Default

    def _show_edge_override(self, direction: CursorDirection) -> None:
        """盖上临时拖拉光标，不修改窗口自己的 cursor。"""
        global _edge_override_owner
        shape = _QT_CURSOR[direction]
        cursor = QCursor(shape)
        if _edge_override_owner is self:
            current = QApplication.overrideCursor()
            if current is None:
                QApplication.setOverrideCursor(cursor)
                return
            if current.shape() == shape:
                return
            QApplication.changeOverrideCursor(cursor)
            return
        if _edge_override_owner is not None:
            QApplication.restoreOverrideCursor()
            _edge_override_owner = None
        QApplication.setOverrideCursor(cursor)
        _edge_override_owner = self

    def _clear_edge_override(self, *_args: object) -> None:
        """卸掉本窗口盖上的临时光标，回到控件原来的形状。"""
        global _edge_override_owner
        if _edge_override_owner is not self:
            return
        QApplication.restoreOverrideCursor()
        _edge_override_owner = None

    def _apply_edge_cursor(self, direction: CursorDirection) -> None:
        """按方向显示或卸掉临时拖拉光标。"""
        if direction == CursorDirection.Default:
            self._clear_edge_override()
            return
        self._show_edge_override(direction)

    def _native_resize_event(self, eventType: object, message: int) -> tuple[bool, int] | None:
        """Windows：在 ``WM_NCHITTEST`` 里按实时坐标同步临时光标。

        不返回命中码。返回 ``HTLEFT`` 等会把边缘变成非客户区，Qt 随后仍用窗口
        自己的箭头光标盖回去，边缘上看不到拖拉形状。这里只更新覆盖光标，
        客户区保持不变，缩放仍走原来的鼠标事件。

        Args:
            eventType: 原生事件类型。
            message: ``MSG`` 指针。

        Returns:
            始终为 ``None``，不拦截命中测试。
        """
        if not _USE_NATIVE_EDGE or not _is_windows_msg(eventType):
            return None
        try:
            from ctypes import wintypes

            msg = wintypes.MSG.from_address(int(message))
            if msg.message != _WM_NCHITTEST:
                return None
            # 按住拖动窗口或内容时，碰到边界不切换成调整尺寸光标
            if self._is_plain_drag():
                return None
            # 正在拖边缘时鼠标会离开那几像素，保持按下时的拖拉形状
            if self.left_btn_pressed and self.cursor_direction != CursorDirection.Default:
                self._show_edge_override(self.cursor_direction)
                return None
            direction = self._hit_test(QCursor.pos())
            self.cursor_direction = direction
            self._apply_edge_cursor(direction)
            return None
        except Exception:
            global _native_edge_logged
            if not _native_edge_logged:
                _native_edge_logged = True
                from openly.share import LOGGER

                LOGGER.exception("处理窗口边缘命中测试失败")
            return None

    def get_cursor_direction(self, global_point: QPoint) -> None:
        """根据全局鼠标位置确定光标方向，并在非 Windows 上盖上临时拖拉光标。

        Args:
            global_point: 鼠标的全局坐标。
        """
        self.cursor_direction = self._hit_test(global_point)
        self._apply_edge_cursor(self.cursor_direction)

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
                self.moving_window = False
                self.mouseGrabber()  # type: ignore[attr-defined]
            else:
                header = getattr(self.ui, header_widget_name, None)
                if header is not None and header.geometry().contains(event.pos()):
                    self.left_btn_pressed = True
                    self.moving_window = True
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

        # 拖动窗口时即使指针落到边缘，也继续移动，不改成缩放
        if self.moving_window:
            if on_restore_callback is not None:
                on_restore_callback()
            self_widget: QWidget = self  # type: ignore[assignment]
            self_widget.move(event.globalPos() - self.drag_point)
            event.accept()
            return

        if not self.left_btn_pressed:
            # 按住拖动内容时不根据边缘改光标；松开后再按实时坐标同步
            if not self._is_plain_drag():
                self.get_cursor_direction(QCursor.pos())
            return

        if self.cursor_direction == CursorDirection.Default:
            return

        rect: QRect = self.rect()  # type: ignore[attr-defined]
        top_left = self.mapToGlobal(rect.topLeft())  # type: ignore[attr-defined]
        bottom_right = self.mapToGlobal(rect.bottomRight())  # type: ignore[attr-defined]
        self._apply_resize_geometry(global_point, top_left, bottom_right)

    def _handle_mouse_release(self, event: QMouseEvent) -> None:
        """处理鼠标释放事件。

        Args:
            event: 鼠标事件。
        """
        if event.button() == Qt.LeftButton:
            resizing = (
                self.left_btn_pressed
                and not self.moving_window
                and self.cursor_direction != CursorDirection.Default
            )
            self.left_btn_pressed = False
            self.moving_window = False
            if resizing:
                self.releaseMouse()  # type: ignore[attr-defined]
            # 仍停在边缘上就继续显示拖拉光标，否则卸掉临时光标
            self.get_cursor_direction(QCursor.pos())
