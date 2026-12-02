"""PencilPlugin —— 铅笔笔刷插件（纯逻辑）。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QBrush, QMouseEvent, QPainter, QPen, QColor, QPolygonF

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.modules.annotation.services.pencil_service import PencilService
from openly.modules.annotation.tools.plugins.base import AnnotationPlugin

if TYPE_CHECKING:
    from openly.modules.annotation.tools.annotation_tool import AnnotationTool


class PencilPlugin(AnnotationPlugin):
    """铅笔/钢笔模式 —— 掩膜绘制与多边形互转。"""

    plugin_id: str = "pencil"

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化铅笔插件。"""
        super().__init__(tool, parent)

        self.use_pencil: bool = False
        self.use_pen: bool = True
        self.pencil_mode: str = "add"
        self.mask: np.ndarray | None = None
        self._mask_bgra: np.ndarray | None = None
        self.mask_image = None
        self.line_sp: np.ndarray | None = None
        self.line_ep: np.ndarray | None = None
        self.line_width: int = 5
        self._last_pencil_pos: tuple[float, float] | None = None
        self._active_cls: int = 0
        self._brush_mode: str = "add"
        self._brush_size: int = 30
        self._brush_shape: str = "circle"

        self.on_mask_init: Callable | None = None
        self.on_mask_sync: Callable | None = None

    @property
    def is_active(self) -> bool:
        """铅笔模式下消费鼠标事件并绘制掩膜叠加层。"""
        return self.use_pencil

    @property
    def brush_mode(self) -> str:
        """笔刷模式：``add`` 或 ``sub``。"""
        return self._brush_mode

    @property
    def brush_size(self) -> int:
        """笔刷线宽（像素）。"""
        return self._brush_size

    @property
    def brush_shape(self) -> str:
        """笔刷形状：``circle`` / ``square`` / ``triangle``。"""
        return self._brush_shape

    def set_brush_mode(self, mode: str) -> None:
        """设置笔刷模式。"""
        self._brush_mode = mode
        self.pencil_mode = "erase" if mode == "sub" else mode

    def set_brush_size(self, size: int) -> None:
        """设置笔刷线宽。"""
        self._brush_size = size
        self.line_width = size
        self.refresh_requested.emit()

    def set_brush_shape(self, shape: str) -> None:
        """设置笔刷形状。

        Args:
            shape: ``circle`` / ``square`` / ``triangle``。
        """
        if shape not in PencilService.BRUSH_SHAPES:
            LOGGER.warning(f"未知笔刷形状 shape={shape}")
            return
        if shape == self._brush_shape:
            return
        self._brush_shape = shape
        self.refresh_requested.emit()

    def open_pencil(self, mode: str = "add") -> None:
        """进入铅笔模式。"""
        self.set_brush_mode(mode if mode != "erase" else "sub")
        self.use_pen = False
        self.use_pencil = True
        self._init_mask_from_instances()

    def open_pen(self) -> None:
        """回到钢笔模式，掩膜写回多边形。"""
        self._sync_mask_to_instances()
        self.use_pen = True
        self.use_pencil = False
        self.mask = None
        self._mask_bgra = None
        self.mask_image = None
        self._last_pencil_pos = None

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances | None,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制掩膜与笔刷光标。"""
        if not self.use_pencil:
            return
        if (
            self.mask_image is not None
            and not self.mask_image.isNull()
            and transform.viewport
        ):
            painter.drawImage(transform.viewport, self.mask_image)
        if self._last_pencil_pos is not None:
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.SolidLine))
            cls = self._active_cls
            color = QColor(
                colors[cls][0] if cls < len(colors) else 255,
                colors[cls][1] if cls < len(colors) else 255,
                colors[cls][2] if cls < len(colors) else 0,
            )
            color.setAlpha(100)
            painter.setBrush(QBrush(color, Qt.BrushStyle.SolidPattern))
            scale = (
                transform.viewport.width() / transform.pix_width
                if transform.pix_width > 0
                else 1
            )
            # 外接边长对应笔刷线宽，中心对齐鼠标
            extent = self.line_width * scale
            x, y = self._last_pencil_pos
            self._draw_brush_cursor(painter, x, y, extent)

    def on_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.use_pencil:
            return False
        if event.button() == Qt.MouseButton.LeftButton:
            pos = (event.x(), event.y())
            self._last_pencil_pos = pos
            if self._tool is not None:
                self._active_cls = self._tool.cls
            px, py = transform.point_screen2pix(pos[0], pos[1])
            pt = np.array([px, py], dtype=np.float32)
            self.line_sp = pt
            self.line_ep = pt
            colors = self._tool.colors if self._tool else []
            self.pencil_paint(pos, transform, self._tool.cls if self._tool else 0, colors)
            return True
        return False

    def on_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.use_pencil:
            return False
        pos = (event.x(), event.y())
        self._last_pencil_pos = pos
        if event.buttons() == Qt.MouseButton.LeftButton:
            colors = self._tool.colors if self._tool else []
            self.pencil_paint(pos, transform, self._active_cls, colors)
            return True
        return True

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.use_pencil:
            return False
        self.line_sp = None
        self._sync_mask_to_instances()
        return True

    def _init_mask_from_instances(self) -> None:
        if self.on_mask_init is None:
            return
        result = self.on_mask_init()
        if result is None:
            return
        instances, colors, img_shape = result
        self.mask = PencilService.polygons_to_mask(instances, colors, img_shape)
        self._mask_bgra = PencilService.mask_to_bgra(self.mask)
        self.mask_image = PencilService.bgra_qimage(self._mask_bgra)

    def _sync_mask_to_instances(self) -> None:
        if self.mask is None or self.on_mask_sync is None:
            return
        colors = self._tool.colors if self._tool else []
        cls_list, seg_list = PencilService.mask_to_polygons(self.mask, colors)
        self.on_mask_sync(seg_list, cls_list)

    def pencil_paint(
        self,
        pos: tuple[float, float],
        transform: CoordinateTransform,
        cls: int,
        colors: list,
    ) -> None:
        """在掩膜上绘制一段笔触。"""
        if self.mask is None:
            return
        px, py = transform.point_screen2pix(pos[0], pos[1])
        self.line_ep = np.array([px, py], dtype=np.float32)
        if self.line_sp is None:
            self.line_sp = self.line_ep.copy()
        mode = "add" if self.pencil_mode == "add" else "erase"
        PencilService.paint_line(
            self.mask,
            self.line_sp,
            self.line_ep,
            cls,
            colors,
            mode,
            self.line_width,
            self._brush_shape,
            self._mask_bgra,
        )
        self.line_sp = self.line_ep.copy()

    def _draw_brush_cursor(
        self, painter: QPainter, x: float, y: float, extent: float,
    ) -> None:
        """按当前形状画笔刷光标，``extent`` 为屏幕上的外接边长。"""
        if self._brush_shape == "circle":
            painter.drawEllipse(QPointF(x, y), extent / 2, extent / 2)
            return
        pts = PencilService.brush_polygon(x, y, extent, self._brush_shape)
        painter.drawPolygon(QPolygonF([QPointF(float(p[0]), float(p[1])) for p in pts]))
