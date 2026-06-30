"""LevelsMixin —— 色阶增强能力 Mixin。

为 Tool 添加色阶调整图像的持有和绘制能力。
draw_levels() 由 AnnotationTool.draw() 内部调用，绘制在标注叠加层之前。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QPainter

from openly.ui.widgets.canvas.transform import CoordinateTransform


class LevelsMixin:
    """色阶增强 Mixin —— 持有色阶图像并负责绘制。

    混入 AnnotationTool 后，Tool.draw() 自动调用 draw_levels()
    在标注叠加之前绘制色阶图像。

    使用方式::

        class AnnotationTool(LevelsMixin, BaseTool, QObject):
            ...

        # AnnotationTool.draw() 中自动调用:
        self.draw_levels(painter, transform)
    """

    def __init__(self):
        self.levels_img: np.ndarray | None = None

    def init_levels(self) -> None:
        """清空色阶图像。"""
        self.levels_img = None

    def draw_levels(
        self, painter: QPainter, transform: CoordinateTransform,
    ) -> None:
        """在 painter 上绘制色阶图像。

        若 levels_img 有效，则覆盖原始图像绘制色阶版本。
        由 AnnotationTool.draw() 调用。

        Args:
            painter: QPainter。
            transform: 坐标映射器（含 viewport）。
        """
        if self.levels_img is None:
            return
        from openly.ui.widgets.geometry import cvImg2Qpix

        viewport = transform.viewport
        if viewport:
            painter.drawPixmap(viewport, cvImg2Qpix(self.levels_img))
