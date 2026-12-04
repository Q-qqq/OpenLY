"""应用级像素滚动。

在 ``QApplication`` 上装一次即可：列表、文本框、滚动区域的滚轮按像素缓动，
不再按整项跳动。触控板沿用系统给出的像素位移。

某一轴滚不动时（例如单行缩略图没有纵向滚动），滚轮改走另一轴。
``QGraphicsView``（曲线图的缩放）不接管。控件设置 ``smooth_scroll`` 为 False
可退出；``smooth_scroll_step`` 为正整数时，作为滚轮一格（角度 120）的像素数。
"""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPropertyAnimation, QTimer
from shiboken6 import isValid
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QGraphicsView,
    QScrollBar,
    QWidget,
)

# 滚轮一格（angleDelta 为 120）默认滚动的像素。实验列表一项约 40 像素。
PIXELS_PER_NOTCH = 40
_ANIM_MS = 180


class SmoothScroll(QObject):
    """把滚动区域的滚轮转成按像素的缓动。"""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._anims: dict[int, QPropertyAnimation] = {}
        self._pending: set[int] = set()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """列表显示时改为按像素滚动；滚轮则缓动滚动条。"""
        if event.type() == QEvent.Type.Show:
            area = _area_of(watched)
            # 只有条目视图默认按整项滚动；滚动区域本身已经是像素
            if isinstance(area, QAbstractItemView) and _enabled(area):
                self._schedule_pixel_mode(area)
            return False
        if event.type() != QEvent.Type.Wheel or not isinstance(event, QWheelEvent):
            return False
        area = _area_of(watched)
        if area is None or not _enabled(area):
            return False
        _ensure_pixel_mode(area)
        delta, vertical = _wheel_delta(event, _step(area))
        if delta == 0:
            return False
        bar = _bar_for(area, vertical)
        if bar is None:
            return False
        self._scroll(bar, delta, pixel=not event.pixelDelta().isNull())
        return True

    def _scroll(self, bar: QScrollBar, delta: float, *, pixel: bool) -> None:
        """触控板直接跟随像素；鼠标滚轮缓动一格。"""
        anim = self._anim(bar)
        running = anim.state() == QPropertyAnimation.State.Running
        if pixel:
            if running:
                anim.stop()
            bar.setValue(_clamp(bar, bar.value() - delta))
            return
        current = int(anim.endValue()) if running else bar.value()
        if running:
            anim.stop()
        anim.setStartValue(bar.value())
        anim.setEndValue(_clamp(bar, current - delta))
        anim.start()

    def _schedule_pixel_mode(self, area: QAbstractScrollArea) -> None:
        """等这次显示事件结束再改滚动模式。"""
        pixel = QAbstractItemView.ScrollMode.ScrollPerPixel
        if (
            isinstance(area, QAbstractItemView)
            and area.verticalScrollMode() == pixel
            and area.horizontalScrollMode() == pixel
        ):
            return
        key = id(area)
        if key in self._pending:
            return
        self._pending.add(key)
        QTimer.singleShot(0, lambda a=area, k=key: self._apply_pixel_mode(a, k))

    def _apply_pixel_mode(self, area: QAbstractScrollArea, key: int) -> None:
        self._pending.discard(key)
        if isValid(area) and _enabled(area):
            _ensure_pixel_mode(area)

    def _anim(self, bar: QScrollBar) -> QPropertyAnimation:
        """每个滚动条一条动画，随滚动条一起销毁。"""
        key = id(bar)
        anim = self._anims.get(key)
        if anim is not None:
            return anim
        anim = QPropertyAnimation(bar, b"value", bar)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setDuration(_ANIM_MS)
        self._anims[key] = anim
        bar.destroyed.connect(lambda _obj=None, k=key: self._anims.pop(k, None))
        return anim


def install_smooth_scroll(app: QApplication) -> SmoothScroll:
    """在应用上安装一次。重复调用返回已安装的过滤器。"""
    existing = getattr(app, "_smooth_scroll", None)
    if isinstance(existing, SmoothScroll):
        return existing
    filt = SmoothScroll(app)
    app.installEventFilter(filt)
    app._smooth_scroll = filt  # noqa: SLF001  持有引用，避免过滤器被回收
    return filt


def _area_of(watched: QObject) -> QAbstractScrollArea | None:
    """滚轮落在滚动区域、它的视口或滚动条上时，返回该区域。"""
    if isinstance(watched, QAbstractScrollArea):
        return watched
    if not isinstance(watched, QWidget):
        return None
    parent = watched.parentWidget()
    if not isinstance(parent, QAbstractScrollArea):
        return None
    if parent.viewport() is watched or isinstance(watched, QScrollBar):
        return parent
    return None


def _enabled(area: QAbstractScrollArea) -> bool:
    """曲线图自己用滚轮缩放；控件也可显式关掉。"""
    if isinstance(area, QGraphicsView):
        return False
    return area.property("smooth_scroll") is not False


def _ensure_pixel_mode(area: QAbstractScrollArea) -> None:
    """条目视图默认按整项滚动，拖动滚动条也会一跳一跳。"""
    if not isinstance(area, QAbstractItemView):
        return
    pixel = QAbstractItemView.ScrollMode.ScrollPerPixel
    if area.verticalScrollMode() != pixel:
        area.setVerticalScrollMode(pixel)
    if area.horizontalScrollMode() != pixel:
        area.setHorizontalScrollMode(pixel)


def _step(area: QAbstractScrollArea) -> int:
    """一格滚轮的像素数。未设置时用默认值。"""
    value = area.property("smooth_scroll_step")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return PIXELS_PER_NOTCH
    if value <= 0:
        return PIXELS_PER_NOTCH
    return int(value)


def _wheel_delta(event: QWheelEvent, step: int) -> tuple[float, bool]:
    """返回 (滚动像素, 是否纵向)。正值表示滚向起点。"""
    pixel = event.pixelDelta()
    if not pixel.isNull():
        if abs(pixel.y()) >= abs(pixel.x()):
            return float(pixel.y()), True
        return float(pixel.x()), False
    angle = event.angleDelta()
    if abs(angle.y()) >= abs(angle.x()):
        return angle.y() / 120 * step, True
    return angle.x() / 120 * step, False


def _bar_for(area: QAbstractScrollArea, vertical: bool) -> QScrollBar | None:
    """优先滚轮方向；该方向没有可滚动范围时改走另一轴。"""
    primary = area.verticalScrollBar() if vertical else area.horizontalScrollBar()
    secondary = area.horizontalScrollBar() if vertical else area.verticalScrollBar()
    if _can_scroll(primary):
        return primary
    if _can_scroll(secondary):
        return secondary
    return None


def _can_scroll(bar: QScrollBar | None) -> bool:
    return bar is not None and bar.maximum() > bar.minimum()


def _clamp(bar: QScrollBar, value: float) -> int:
    return int(max(bar.minimum(), min(bar.maximum(), value)))
