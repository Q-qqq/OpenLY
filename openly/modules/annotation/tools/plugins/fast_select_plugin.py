"""FastSelectPlugin —— 快速选区插件（纯逻辑）。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QBrush, QColor, QMouseEvent, QPainter, QPen, QPolygonF

from openly.modules.annotation.services.fast_select_service import (
    FastSelectService,
    clip,
)
from openly.modules.annotation.tools.plugins.base import AnnotationPlugin
from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYSegment import Segments
from openly.share.ops.threading import threaded
from openly.ui.commons.debounce_qt import debounce
from openly.ui.widgets.canvas.transform import CoordinateTransform

if TYPE_CHECKING:
    from openly.modules.annotation.tools.annotation_tool import AnnotationTool


class FastSelectPlugin(AnnotationPlugin):
    """快速选区 —— 矩形选区、阈值/漫水分割，UI 由 ``FastSelectDialog`` 承载。"""

    plugin_id: str = "fast_select"

    select_created = Signal()
    commit_requested = Signal(Segments)
    action_buttons_requested = Signal(bool)
    seed_button_text_changed = Signal(str)
    color_pick_text_changed = Signal(str)
    hsv_params_changed = Signal()
    auto_threshold_ui_changed = Signal(bool)
    sam_status_changed = Signal(str)
    user_warning = Signal(dict)

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化快速选区插件。"""
        super().__init__(tool, parent)

        self.fast_rect: list | None = None
        self.FastSelectSegments: Segments = Segments()
        self.fast_seed_searching: bool = False
        self.seed: list | None = None
        self._fast_start: tuple[float, float] = (0, 0)
        self._method: str = "threshold"
        self._compute_seq: int = 0
        self._sam_missing_warned: bool = False
        self._sam_points: list[list[float]] = []
        self._sam_labels: list[int] = []
        self._sam_dragging: bool = False
        self._sam_rect_backup: list | None = None

        self._h_lo: int = 0
        self._h_up: int = 179
        self._s_lo: int = 0
        self._s_up: int = 255
        self._v_lo: int = 0
        self._v_up: int = 255
        self._auto_threshold: bool = False
        self._auto_invert: bool = False
        self._max_segments: int = 1
        self._color_picking: bool = False
        self._rgb_lo: int = 0
        self._rgb_up: int = 0
        self._r_lo: int = 0
        self._r_up: int = 0
        self._g_lo: int = 0
        self._g_up: int = 0
        self._b_lo: int = 0
        self._b_up: int = 0
        self._dilate_px: int = 0

        self.select_created.connect(self._on_select_created)

    # ── HSV / 参数属性（Dialog 通过 setattr 写入）──

    @property
    def h_lo(self) -> int:
        return self._h_lo

    @h_lo.setter
    def h_lo(self, value: int) -> None:
        self._h_lo = value

    @property
    def h_up(self) -> int:
        return self._h_up

    @h_up.setter
    def h_up(self, value: int) -> None:
        self._h_up = value

    @property
    def s_lo(self) -> int:
        return self._s_lo

    @s_lo.setter
    def s_lo(self, value: int) -> None:
        self._s_lo = value

    @property
    def s_up(self) -> int:
        return self._s_up

    @s_up.setter
    def s_up(self, value: int) -> None:
        self._s_up = value

    @property
    def v_lo(self) -> int:
        return self._v_lo

    @v_lo.setter
    def v_lo(self, value: int) -> None:
        self._v_lo = value

    @property
    def v_up(self) -> int:
        return self._v_up

    @v_up.setter
    def v_up(self, value: int) -> None:
        self._v_up = value

    @property
    def auto_threshold(self) -> bool:
        return self._auto_threshold

    @auto_threshold.setter
    def auto_threshold(self, value: bool) -> None:
        self._auto_threshold = value
        self.auto_threshold_ui_changed.emit(value)

    @property
    def auto_invert(self) -> bool:
        return self._auto_invert

    @auto_invert.setter
    def auto_invert(self, value: bool) -> None:
        self._auto_invert = value

    @property
    def max_segments(self) -> int:
        return self._max_segments

    @max_segments.setter
    def max_segments(self, value: int) -> None:
        self._max_segments = value

    @property
    def dilate_px(self) -> int:
        return self._dilate_px

    @dilate_px.setter
    def dilate_px(self, value: int) -> None:
        self._dilate_px = value

    def on_init(self) -> None:
        """重置选区状态。"""
        self.fast_rect = None
        self.FastSelectSegments = Segments()
        self.fast_seed_searching = False
        self.seed = None
        self._clear_sam_points()

    def activate(self) -> None:
        """对话框打开 —— 进入选区模式。"""
        super().activate()

    def deactivate(self, reset_preview: bool = False) -> None:
        """对话框关闭。"""
        self.fast_seed_searching = False
        self._color_picking = False
        self.seed_button_text_changed.emit("选取种子点")
        self.color_pick_text_changed.emit("吸取颜色")
        if reset_preview:
            self.fast_rect = None
            self.FastSelectSegments = Segments()
            self._clear_sam_points()
            self.action_buttons_requested.emit(False)
            self.refresh_requested.emit()
        super().deactivate(reset_preview=reset_preview)

    def set_method(self, method: str) -> None:
        """切换阈值 / 漫水填充 / SAM 预标注。"""
        self._method = method
        self.seed = None
        self.fast_seed_searching = False
        self._clear_sam_points()
        self.seed_button_text_changed.emit("选取种子点")
        self.recompute()

    def toggle_seed_search(self) -> None:
        """切换种子点选取模式。"""
        if self.fast_seed_searching:
            self.fast_seed_searching = False
            self.seed_button_text_changed.emit("选取种子点")
        else:
            self.fast_seed_searching = True
            self.seed_button_text_changed.emit("确定种子")

    def toggle_color_picking(self) -> None:
        """切换吸色模式。"""
        if self._color_picking:
            self._color_picking = False
            self.color_pick_text_changed.emit("吸取颜色")
        else:
            self._color_picking = True
            self.color_pick_text_changed.emit("点击图像取色")

    def get_floodfill_channel_diff(self, ch: str) -> tuple[int, int]:
        """读取漫水填充某通道的 lo/up 差值。"""
        mapping = {
            "RGB": ("_rgb_lo", "_rgb_up"),
            "R": ("_r_lo", "_r_up"),
            "G": ("_g_lo", "_g_up"),
            "B": ("_b_lo", "_b_up"),
        }
        if ch not in mapping:
            return 0, 0
        lo_attr, up_attr = mapping[ch]
        return getattr(self, lo_attr), getattr(self, up_attr)

    def set_floodfill_channel_diff(self, ch: str, lo: int, up: int) -> None:
        """写入漫水填充通道差值并重算。"""
        mapping = {
            "RGB": ("_rgb_lo", "_rgb_up"),
            "R": ("_r_lo", "_r_up"),
            "G": ("_g_lo", "_g_up"),
            "B": ("_b_lo", "_b_up"),
        }
        if ch in mapping:
            lo_attr, up_attr = mapping[ch]
            setattr(self, lo_attr, lo)
            setattr(self, up_attr, up)
            if ch == "RGB":
                self._r_lo = self._g_lo = self._b_lo = lo
                self._r_up = self._g_up = self._b_up = up
        self.recompute()

    def recompute(self) -> None:
        """按当前矩形与参数重算分割预览。"""
        if self._method == "sam":
            if not self.fast_rect and not self._sam_points:
                return
        elif not self.fast_rect:
            return
        self._schedule_compute()

    def clear_sam_prompts(self) -> None:
        """清除 SAM 框和点提示。"""
        self.fast_rect = None
        self._sam_dragging = False
        self._clear_sam_points()
        self.FastSelectSegments = Segments()
        self.action_buttons_requested.emit(False)
        self.sam_status_changed.emit("等待框选或点选")
        self.refresh_requested.emit()

    def _clear_sam_points(self) -> None:
        self._sam_points = []
        self._sam_labels = []

    def commit(self) -> None:
        """提交当前预览为多边形。"""
        self.action_buttons_requested.emit(False)
        self.fast_rect = None
        self.fast_seed_searching = False
        self._clear_sam_points()
        self.seed_button_text_changed.emit("选取种子点")
        self.commit_requested.emit(self.FastSelectSegments)
        self.FastSelectSegments = Segments()
        self.refresh_requested.emit()

    def cancel(self) -> None:
        """取消当前选区。"""
        self.action_buttons_requested.emit(False)
        self.fast_rect = None
        self.fast_seed_searching = False
        self._clear_sam_points()
        self.seed_button_text_changed.emit("选取种子点")
        self.FastSelectSegments = Segments()
        self.refresh_requested.emit()

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances | None,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制选区矩形与分割预览。"""
        if self.fast_rect:
            x1, y1, x2, y2 = self.fast_rect
            sx1, sy1 = transform.point_pix2screen(x1, y1)
            sx2, sy2 = transform.point_pix2screen(x2, y2)
            fill_color = QColor(255, 255, 255, 80)
            painter.save()
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(fill_color))
            painter.drawRect(QRectF(sx1, sy1, sx2 - sx1, sy2 - sy1))
            painter.restore()
        if self.fast_seed_searching and self._tool is not None:
            painter.setPen(QPen(Qt.GlobalColor.green, 8, Qt.PenStyle.SolidLine))
            pos = getattr(self._tool, "_last_mouse_pos", (0, 0))
            painter.drawPoint(QPointF(pos[0], pos[1]))

        for pt, label in zip(self._sam_points, self._sam_labels):
            sx, sy = transform.point_pix2screen(pt[0], pt[1])
            color = QColor(0, 200, 0) if label else QColor(220, 40, 40)
            painter.save()
            painter.setPen(QPen(color, 2))
            painter.setBrush(QBrush(color))
            painter.drawEllipse(QPointF(sx, sy), 4, 4)
            painter.restore()

        orange_fill = QColor(255, 165, 0, 100)
        orange_pen = QPen(QColor(255, 140, 0), 2, Qt.PenStyle.SolidLine)
        for seg in self.FastSelectSegments.segments:
            if seg.points is not None and len(seg.points) > 2:
                pts = [transform.point_pix2screen(p[0], p[1]) for p in seg.points]
                qpoly = QPolygonF([QPointF(x, y) for x, y in pts])
                painter.save()
                painter.setPen(orange_pen)
                painter.setBrush(QBrush(orange_fill))
                painter.drawPolygon(qpoly)
                painter.restore()

    def on_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.is_active:
            return False
        if self._method == "sam" and event.button() == Qt.MouseButton.RightButton:
            if self._tool is not None:
                self._tool._suppress_context_menu = True
            return True
        if not self.fast_seed_searching and not self._color_picking:
            self._fast_start = (event.x(), event.y())
            if self._method == "sam" and event.button() == Qt.MouseButton.LeftButton:
                self._sam_dragging = False
                self._sam_rect_backup = None if self.fast_rect is None else list(self.fast_rect)
            return True
        return True

    def on_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.is_active:
            return False
        if (
            not self.fast_seed_searching
            and not self._color_picking
            and event.buttons() == Qt.MouseButton.LeftButton
        ):
            dx = event.x() - self._fast_start[0]
            dy = event.y() - self._fast_start[1]
            if self._method == "sam" and dx * dx + dy * dy < 25:
                return True
            self._sam_dragging = True
            px1, py1 = transform.point_screen2pix(
                self._fast_start[0], self._fast_start[1],
            )
            px2, py2 = transform.point_screen2pix(event.x(), event.y())
            self.fast_rect = [
                min(px1, px2), min(py1, py2),
                max(px1, px2), max(py1, py2),
            ]
            return True
        return True

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        if not self.is_active:
            return False
        if self._method == "sam":
            if event.button() == Qt.MouseButton.RightButton:
                self._add_sam_point(event, transform, 0)
                return True
            if event.button() == Qt.MouseButton.LeftButton and not self._color_picking:
                if self._sam_dragging:
                    self.select_created.emit()
                    self.action_buttons_requested.emit(True)
                else:
                    self.fast_rect = self._sam_rect_backup
                    self._add_sam_point(event, transform, 1)
                self._sam_dragging = False
                return True
        if event.button() == Qt.MouseButton.LeftButton:
            if self._color_picking:
                self._sample_color(event, transform)
                return True
            if self.fast_seed_searching:
                px, py = transform.point_screen2pix(event.x(), event.y())
                self.seed = [px, py]
                self.fast_seed_searching = False
                self.seed_button_text_changed.emit("选取种子点")
            self.select_created.emit()
            self.action_buttons_requested.emit(True)
        return True

    def _add_sam_point(
        self, event: QMouseEvent, transform: CoordinateTransform, label: int,
    ) -> None:
        """追加一个 SAM 点提示并重算。label 1 为正点，0 为负点。"""
        px, py = transform.point_screen2pix(event.x(), event.y())
        self._sam_points.append([px, py])
        self._sam_labels.append(label)
        pos = sum(1 for v in self._sam_labels if v)
        neg = len(self._sam_labels) - pos
        self.sam_status_changed.emit(f"正点 {pos}，负点 {neg}")
        self.action_buttons_requested.emit(True)
        self.refresh_requested.emit()
        self.select_created.emit()

    def _sample_color(self, event: QMouseEvent, transform: CoordinateTransform) -> None:
        img = self.img
        if img is None:
            self._color_picking = False
            self.color_pick_text_changed.emit("吸取颜色")
            return

        px, py = transform.point_screen2pix(event.x(), event.y())
        h_img, w_img = img.shape[:2]
        px_i = int(clip(px, 0, w_img - 1))
        py_i = int(clip(py, 0, h_img - 1))

        if img.ndim == 3:
            pixel_bgr = img[py_i, px_i].reshape(1, 1, 3)
            hsv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV)[0, 0]
            h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        else:
            h, s, v = 0, 0, int(img[py_i, px_i])

        self._h_lo = max(0, h - 10)
        self._h_up = min(179, h + 10)
        self._s_lo = max(0, s - 40)
        self._s_up = min(255, s + 40)
        self._v_lo = max(0, v - 40)
        self._v_up = min(255, v + 40)

        self._color_picking = False
        self.color_pick_text_changed.emit("吸取颜色")
        self.hsv_params_changed.emit()
        self.recompute()

    def _on_select_created(self) -> None:
        self._schedule_compute()

    def _schedule_compute(self) -> None:
        """在界面线程递增序号，丢弃过期的后台结果。"""
        self._compute_seq += 1
        self._run_compute(self._compute_seq)

    def _algorithm_params(self) -> dict[str, Any]:
        return {
            "h_lo": self._h_lo,
            "h_up": self._h_up,
            "s_lo": self._s_lo,
            "s_up": self._s_up,
            "v_lo": self._v_lo,
            "v_up": self._v_up,
            "auto_threshold": self._auto_threshold,
            "auto_invert": self._auto_invert,
            "dilate_px": self._dilate_px,
            "max_segments": self._max_segments,
            "rgb_lo": self._rgb_lo,
            "rgb_up": self._rgb_up,
            "r_lo": self._r_lo,
            "r_up": self._r_up,
            "g_lo": self._g_lo,
            "g_up": self._g_up,
            "b_lo": self._b_lo,
            "b_up": self._b_up,
            "sam_points": [list(p) for p in self._sam_points],
            "sam_labels": list(self._sam_labels),
        }

    @debounce(10)
    @threaded
    def _run_compute(self, seq: int) -> None:
        """后台计算分割结果。"""
        tool = self._tool
        if self._method == "sam":
            if not self._sam_weights_ready():
                return
            self.sam_status_changed.emit("正在用 SAM 生成轮廓…")
        try:
            segs = FastSelectService.compute_segments(
                self._method,
                self.fast_rect,
                tool.img if tool else None,
                tool.levels_img if tool else None,
                self.seed,
                self._algorithm_params(),
            )
        except Exception:
            LOGGER.exception(
                f"快速选区计算失败 method={self._method} "
                f"rect={self.fast_rect is not None}"
            )
            if self._method == "sam" and seq == self._compute_seq:
                self.sam_status_changed.emit("SAM 预标注失败")
                self.user_warning.emit({
                    "title": "SAM 预标注失败",
                    "message": "模型推理失败，请查看日志",
                })
            return
        if seq != self._compute_seq:
            return
        self.FastSelectSegments = segs
        if self._method == "sam":
            count = len(segs.segments)
            self.sam_status_changed.emit(
                f"已生成轮廓 count={count}" if count else "未得到有效轮廓",
            )
        self.refresh_requested.emit()

    def _sam_weights_ready(self) -> bool:
        """权重缺失时警告一次，避免每次重算都弹窗。"""
        from openly.modules.annotation.services.sam_prelabel_service import (
            SamPrelabelService,
        )

        if SamPrelabelService.WEIGHTS.is_file():
            self._sam_missing_warned = False
            return True
        msg = f"找不到 SAM 权重 path={SamPrelabelService.WEIGHTS}"
        LOGGER.warning(msg)
        self.sam_status_changed.emit("找不到 SAM 权重")
        if not self._sam_missing_warned:
            self._sam_missing_warned = True
            self.user_warning.emit({"title": "SAM 预标注失败", "message": msg})
        return False
