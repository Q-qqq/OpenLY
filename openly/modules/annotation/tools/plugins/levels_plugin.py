"""LevelsPlugin —— 色阶增强插件（纯逻辑）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QPainter

from openly.modules.annotation.services.levels_service import LevelsService
from openly.modules.annotation.tools.plugins.base import AnnotationPlugin
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.canvas.transform import CoordinateTransform

if TYPE_CHECKING:
    from openly.modules.annotation.tools.annotation_tool import AnnotationTool


class LevelsPlugin(AnnotationPlugin):
    """色阶增强插件 —— 参数管理与预览渲染，UI 由 ``LevelsDialog`` 承载。"""

    plugin_id: str = "levels"
    image_reloaded = Signal()

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化色阶插件。

        Args:
            tool: 宿主 Tool。
            parent: Qt 父对象。
        """
        super().__init__(tool, parent)

        self._levels_img: np.ndarray | None = None
        self._levels_pix = None
        self._hidden: bool = False
        self._dialog_open: bool = False
        self._render_pending: bool = False

        self._channel: str = "RGB"
        self._rgb_levels = [0, 1.0, 255, 0, 255]
        self._r_levels = [0, 1.0, 255, 0, 255]
        self._g_levels = [0, 1.0, 255, 0, 255]
        self._b_levels = [0, 1.0, 255, 0, 255]

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._on_render_tick)

    @property
    def is_active(self) -> bool:
        """色阶插件不消费画布事件。"""
        return False

    @property
    def channel(self) -> str:
        """当前编辑的色阶通道。"""
        return self._channel

    @channel.setter
    def channel(self, value: str) -> None:
        self._channel = value

    @property
    def levels_img(self) -> np.ndarray | None:
        """色阶结果图；为 None 时画布显示原图。"""
        return self._levels_img

    @levels_img.setter
    def levels_img(self, value: np.ndarray | None) -> None:
        self._levels_img = value
        self._levels_pix = None if value is None else LevelsService.to_pixmap(value)

    def activate(self) -> None:
        """色阶对话框打开。"""
        self._dialog_open = True

    def deactivate(self, reset_preview: bool = False) -> None:
        """色阶对话框关闭。"""
        self._dialog_open = False

    def on_init(self) -> None:
        """Tool 初始化后清空预览。"""
        self._render_timer.stop()
        self._render_pending = False
        self.levels_img = None

    def on_load_image(self) -> None:
        """换图后重算预览并通知对话框刷新直方图。"""
        self._render_timer.stop()
        self._render_pending = False
        self.image_reloaded.emit()
        self._render_levels()

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道色阶参数。"""
        ch = channel or self.channel
        mapping = {
            "RGB": "_rgb_levels",
            "R": "_r_levels",
            "G": "_g_levels",
            "B": "_b_levels",
        }
        attr = mapping.get(ch, "_rgb_levels")
        return getattr(self, attr, [0, 1.0, 255, 0, 255])

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """写入指定通道色阶参数。"""
        ch = channel or self.channel
        mapping = {
            "RGB": "_rgb_levels",
            "R": "_r_levels",
            "G": "_g_levels",
            "B": "_b_levels",
        }
        attr = mapping.get(ch, "_rgb_levels")
        setattr(self, attr, list(levels))

    def reset_levels(self) -> None:
        """重置全部通道为默认值。"""
        default = [0, 1.0, 255, 0, 255]
        self._rgb_levels = list(default)
        self._r_levels = list(default)
        self._g_levels = list(default)
        self._b_levels = list(default)

    def set_hidden(self, hidden: bool) -> None:
        """设置是否隐藏色阶效果（画布显示原图）。"""
        self._hidden = hidden
        self._render_timer.stop()
        self._render_pending = False
        if hidden:
            self.levels_img = None
            self.refresh_requested.emit()
            return
        self._render_levels()

    def schedule_render(self) -> None:
        """拖动滑块时合并刷新预览（约 60fps）。"""
        if self._render_timer.isActive():
            self._render_pending = True
            return
        self._render_levels()
        self._render_timer.start(16)

    def render_now(self) -> None:
        """立即按当前参数渲染一帧。"""
        self._render_timer.stop()
        self._render_pending = False
        self._render_levels()

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances | None,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """在标注之下绘制色阶图像。"""
        if self._hidden or self._levels_pix is None:
            return
        viewport = transform.viewport
        if viewport:
            painter.drawPixmap(viewport, self._levels_pix)

    def _on_render_tick(self) -> None:
        if not self._render_pending:
            return
        self._render_pending = False
        self._render_levels()
        self._render_timer.start(16)

    def _render_levels(self) -> None:
        if self._hidden or self._tool is None or self._tool.img is None:
            if self._levels_img is not None:
                self.levels_img = None
                self.refresh_requested.emit()
            return

        result = LevelsService.compose(
            self._tool.img,
            self.get_levels("RGB"),
            self.get_levels("R"),
            self.get_levels("G"),
            self.get_levels("B"),
        )
        if result is None and self._levels_img is None:
            return
        self.levels_img = result
        self.refresh_requested.emit()
