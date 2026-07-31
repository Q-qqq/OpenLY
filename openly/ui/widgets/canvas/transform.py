"""CoordinateTransform —— pix ↔ screen 坐标双向映射。

坐标系说明
----------
pix（图像像素坐标系）
    原点 (0,0) 在图像左上角，x 向右，y 向下。
    范围: x ∈ [0, pix_width], y ∈ [0, pix_height]。
    标注数据（boxes/segments/keypoints/obbs）存储在此坐标系。

screen（屏幕显示坐标系）
    原点 (0,0) 在控件左上角，x 向右，y 向下。
    范围: x ∈ [0, widget_width], y ∈ [0, widget_height]。
    鼠标事件、QPainter 绘制使用此坐标系。

viewport
    图像在控件上的显示区域——一个 QRect，受缩放/平移影响每帧更新。
    例如 1920×1080 图像缩小至 960×540 居中显示:
        viewport = QRect(x=20, y=130, w=960, h=540)
    放大后 viewport 会超出控件:
        viewport = QRect(x=-460, y=-140, w=1920, h=1080)

变换公式
--------
point_pix2screen:  screen = pix * (viewport / pix_size) + viewport.offset
point_screen2pix:  pix   = (screen - viewport.offset) * (pix_size / viewport)

instance_xxx 同理，先 denormalize 再 scale + add_padding。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from PySide6.QtCore import QRect

from openly.share.datamodel.AnnotationInstances import AnnotationInstances


@dataclass
class CoordinateTransform:
    """pix ↔ screen 坐标映射器。

    Attributes:
        pix_width:   图像原始宽度（像素）。
        pix_height:  图像原始高度（像素）。
        viewport:  图像在控件上的显示区域（屏幕坐标），
                     受缩放/平移影响，左上角可能为负，宽高可能超出控件。
    """

    pix_width: float = 0.0
    pix_height: float = 0.0
    viewport: QRect = field(default_factory=QRect)

    # ── 属性 ──────────────────────────────────────────────────

    @property
    def scale(self) -> float:
        """缩放比例（screen 像素 / 图像像素），取宽高中较大值。"""
        if self.pix_width <= 0:
            return 1.0
        return max(self.viewport.width() / self.pix_width,
                   self.viewport.height() / self.pix_height)

    # ── 点 ──────────────────────────────────────────────────

    def point_pix2screen(self, x: float, y: float) -> tuple[float, float]:
        """pix 点 → screen 点。

        Args:
            x: 图像像素 x（0 到 pix_width）。
            y: 图像像素 y（0 到 pix_height）。

        Returns:
            (screen_x, screen_y) —— 控件上的坐标，可能超出控件。
        """
        sx = x * (self.viewport.width() / self.pix_width) + self.viewport.x()
        sy = y * (self.viewport.height() / self.pix_height) + self.viewport.y()
        return (sx, sy)

    def point_screen2pix(self, x: float, y: float) -> tuple[float, float]:
        """screen 点 → pix 点，自动限制在图像边界内。

        Args:
            x: 控件 x（鼠标事件位置）。
            y: 控件 y。

        Returns:
            (pix_x, pix_y) —— 图像上的像素坐标，范围 [0, pix_width] × [0, pix_height]。
        """
        px = (x - self.viewport.x()) * (self.pix_width / self.viewport.width())
        py = (y - self.viewport.y()) * (self.pix_height / self.viewport.height())
        if self.pix_width > 0:
            px = max(0.0, min(px, self.pix_width - 1))
        if self.pix_height > 0:
            py = max(0.0, min(py, self.pix_height - 1))
        return (px, py)

    # ── 实例 ────────────────────────────────────────────────

    def instance_pix2screen(self, inst: AnnotationInstances) -> AnnotationInstances:
        """pix 坐标实例 → screen 坐标实例（用于 QPainter 绘制）。

        对实例内所有坐标做 scale + translate，返回新实例不修改原对象。

        Args:
            inst: pix 坐标下的 AnnotationInstances。

        Returns:
            screen 坐标下的新 AnnotationInstances。
        """
        inst = copy.deepcopy(inst)
        inst.transform_coords(
            self.viewport.width(), self.viewport.height(),
            self.viewport.x(), self.viewport.y(),
            self.pix_width, self.pix_height,
        )
        return inst

    def instance_screen2pix(self, inst: AnnotationInstances) -> AnnotationInstances:
        """screen 坐标实例 → pix 坐标实例（用于写回数据）。

        对实例内所有坐标做 translate + scale，返回新实例不修改原对象。

        Args:
            inst: screen 坐标下的 AnnotationInstances。

        Returns:
            pix 坐标下的新 AnnotationInstances。
        """
        inst = copy.deepcopy(inst)
        if inst.normalized:
            inst.denormalize(self.pix_width, self.pix_height)
        inst.add_padding(-self.viewport.x(), -self.viewport.y())
        inst.scale(
            self.pix_width / self.viewport.width(),
            self.pix_height / self.viewport.height(),
        )
        return inst

    def update(self, pix_width: float, pix_height: float, viewport: QRect) -> None:
        """由 canvas.paintEvent 调用，每帧更新映射参数。

        Args:
            pix_width:  当前图像宽度。
            pix_height: 当前图像高度。
            viewport: 当前图像显示区域（屏幕坐标）。
        """
        self.pix_width = pix_width
        self.pix_height = pix_height
        self.viewport = viewport
