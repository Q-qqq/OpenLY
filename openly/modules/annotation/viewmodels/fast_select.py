"""FastSelectMixin —— 快速选区（阈值/泛洪填充）能力 Mixin。

可混入 SegmentTool，提供基于阈值的快速区域选择。
完成选区后发射 Create_Select_Signal，计算结果存入 FastSelectSegment。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent, QPainter, QPen

from openly.modules.annotation.contracts.AnnotationInstances import AnnotationInstances
from openly.modules.annotation.contracts.LYSegment import Segment
from openly.ui.widgets.canvas.transform import CoordinateTransform


class FastSelectMixin:
    """快速选区 Mixin —— 阈值/泛洪填充选区。

    使用方式::

        class SegmentTool(FastSelectMixin, AnnotationTool):
            ...

    完成选区后发射 Create_Select_Signal，
    FastSelectDialog 计算结果写入 FastSelectSegment。
    """

    Create_Select_Signal = Signal()

    def __init__(self):
        self._fast_active: bool = False
        self.fast_rect: list | None = None
        self.fast_segment = None
        self.FastSelectSegment: Segment = Segment()
        self.fast_method: str = "threshold"
        self.fast_seed_searching: bool = False
        self.seed: list | None = None
        self.on_fast_select_commit: callable | None = None

    @property
    def fast_create(self) -> bool:
        return self._fast_active or self.fast_seed_searching

    def init_fast_select(self) -> None:
        self._fast_active = False
        self.fast_rect = None
        self.fast_segment = None
        self.FastSelectSegment = Segment()
        self.fast_seed_searching = False
        self.seed = None

    # ── 绘制叠加层 ────────────────────────────────────────────

    def draw_fast_overlay(
        self, painter: QPainter, instances: AnnotationInstances,
        transform: CoordinateTransform, colors: list,
    ) -> None:
        if self._fast_active and self.fast_rect:
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
            x1, y1, x2, y2 = self.fast_rect
            painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        if self.fast_seed_searching:
            painter.setPen(QPen(Qt.GlobalColor.green, 8, Qt.PenStyle.SolidLine))
            painter.drawPoint(getattr(self, '_last_mouse_pos', (0, 0)))

    # ── 事件处理钩子 ──────────────────────────────────────────

    def fast_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.fast_create:
            return False
        if self._fast_active and not self.fast_seed_searching:
            self._fast_start = (event.x(), event.y())
            return True
        return True

    def fast_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.fast_create:
            return False
        self._last_mouse_pos = (event.x(), event.y())
        if (self._fast_active and not self.fast_seed_searching
                and event.buttons() == Qt.MouseButton.LeftButton):
            start = getattr(self, "_fast_start", (event.x(), event.y()))
            px1, py1 = transform.point_screen2pix(start[0], start[1])
            px2, py2 = transform.point_screen2pix(event.x(), event.y())
            self.fast_rect = [px1, py1, px2, py2]
            return True
        return True

    def fast_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.fast_create:
            return False
        if event.button() == Qt.MouseButton.LeftButton:
            px, py = transform.point_screen2pix(event.x(), event.y())
            self.seed = [px, py]
            self.Create_Select_Signal.emit()
        return True
