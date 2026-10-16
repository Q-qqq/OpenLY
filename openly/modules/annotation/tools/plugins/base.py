"""AnnotationPlugin —— 标注工具插件基类（纯逻辑 QObject）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPainter

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.canvas.transform import CoordinateTransform

if TYPE_CHECKING:
    from openly.modules.annotation.tools.annotation_tool import AnnotationTool


class AnnotationPlugin(QObject):
    """标注工具插件基类 —— 仅持有状态与业务逻辑，UI 在 ``views/dialogs/``。

    属性:
        plugin_id: 唯一标识符（如 ``"levels"`` / ``"fast_select"`` / ``"pencil"``）。
        tool: 宿主 Tool 引用，在 ``set_tool()`` 中设置。
    """

    plugin_id: str = ""
    refresh_requested = Signal()

    def __init__(self, tool: AnnotationTool | None = None, parent: QObject | None = None) -> None:
        """初始化插件。

        Args:
            tool: 宿主 Tool 实例。
            parent: Qt 父对象（通常为 Tool）。
        """
        super().__init__(parent)
        self._tool: AnnotationTool | None = None
        self._active: bool = False
        if tool is not None:
            self.set_tool(tool)

    def set_tool(self, tool: AnnotationTool) -> None:
        """绑定宿主 Tool。

        Args:
            tool: 宿主 Tool 实例。
        """
        self._tool = tool

    @property
    def tool(self) -> AnnotationTool | None:
        """宿主 Tool 引用。"""
        return self._tool

    @property
    def img(self) -> np.ndarray | None:
        """当前图像（委托 tool.img）。"""
        return self._tool.img if self._tool is not None else None

    @property
    def cls(self) -> int:
        """当前类别 ID（委托 tool.cls）。"""
        return self._tool.cls if self._tool is not None else 0

    @property
    def colors(self) -> list:
        """当前颜色表（委托 tool.colors）。"""
        return self._tool.colors if self._tool is not None else []

    @property
    def mode(self):
        """当前标注模式（委托 tool.mode）。"""
        return self._tool.mode if self._tool is not None else None

    @property
    def is_active(self) -> bool:
        """是否处于激活模式（影响事件消费与叠加层绘制）。"""
        return self._active

    def activate(self) -> None:
        """进入激活状态（通常由 Dialog showEvent 调用）。"""
        self._active = True

    def deactivate(self, reset_preview: bool = False) -> None:
        """退出激活状态。

        Args:
            reset_preview: 是否清除预览数据。
        """
        self._active = False

    def on_init(self) -> None:
        """Tool 初始化完成后调用。"""
        pass

    def on_load_image(self) -> None:
        """Tool 加载新图像后调用。"""
        pass

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances | None,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制插件叠加层（由 Tool.draw 调用）。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（可为 None）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
        """
        pass

    def on_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标按下。返回 True 表示事件已消费。"""
        return False

    def on_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标移动。返回 True 表示事件已消费。"""
        return False

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标释放。返回 True 表示事件已消费。"""
        return False

    def on_key_press(self, event: QKeyEvent, transform: CoordinateTransform) -> bool:
        """键盘按下。返回 True 表示事件已消费。"""
        return False
