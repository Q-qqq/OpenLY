"""AnnotationPlugin —— 标注工具插件基类。

每个插件继承 ``FramelessDialog``，在单一类中捆绑：
- Mixin 层：状态属性 + draw_overlay + 鼠标/键盘事件钩子
- ViewModel 层：参数管理 + 业务计算逻辑
- Dialog 层：UI 控件（通过 Designer .ui 文件加载）

Plugin 实例在 Tool 初始化时创建（隐藏），Panel 通过 ``plugin.show()`` 显示弹窗。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent, QPainter, QKeyEvent

from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.share.datamodel.AnnotationInstances import AnnotationInstances

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool


class AnnotationPlugin(FramelessDialog):
    """标注工具插件基类 —— 自身即是弹窗，捆绑 mixin + VM + Dialog。

    属性:
        plugin_id: 唯一标识符（如 ``"levels"`` / ``"fast_select"`` / ``"pencil"``）。
        tool: 宿主 Tool 引用，在 ``set_tool()`` 中设置。
    """

    plugin_id: str = ""

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化插件。

        Args:
            tool: 宿主 Tool 实例。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._tool: AnnotationTool | None = None
        if tool is not None:
            self.set_tool(tool)

    # ═══════════════════════════════════════════════════════
    # UI 初始化
    # ═══════════════════════════════════════════════════════

    def init_ui(self) -> None:
        """初始化窗口样式和标题栏，并设置置顶标志。"""
        super().init_ui()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)

    # ═══════════════════════════════════════════════════════
    # Tool 绑定
    # ═══════════════════════════════════════════════════════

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

    # ── 便捷属性（委托给 tool） ──

    @property
    def img(self) -> np.ndarray | None:
        """当前图像（委托给 tool.img）。"""
        return self._tool.img if self._tool is not None else None

    @property
    def cls(self) -> int:
        """当前类别 ID（委托给 tool.cls）。"""
        return self._tool.cls if self._tool is not None else 0

    @property
    def colors(self) -> list:
        """当前颜色表（委托给 tool.colors）。"""
        return self._tool.colors if self._tool is not None else []

    @property
    def mode(self):
        """当前标注模式（委托给 tool.mode）。"""
        return self._tool.mode if self._tool is not None else None

    # ═══════════════════════════════════════════════════════
    # 生命周期钩子（由 Tool 在对应时机调用）
    # ═══════════════════════════════════════════════════════

    def on_init(self) -> None:
        """Tool 初始化完成后调用。"""
        pass

    def on_load_image(self) -> None:
        """Tool 加载新图像后调用。"""
        pass

    # ═══════════════════════════════════════════════════════
    # 绘制管线钩子
    # ═══════════════════════════════════════════════════════

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制插件的叠加层（由 Tool.draw 调用）。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（已转换到屏幕坐标）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
        """
        pass

    @property
    def is_active(self) -> bool:
        """当前是否处于激活模式（影响事件消费和叠加层绘制）。"""
        return False

    # ═══════════════════════════════════════════════════════
    # 事件钩子（由 Tool 在事件处理中按优先级调用）
    # ═══════════════════════════════════════════════════════

    def on_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标按下事件。返回 True 表示事件已消费。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费，Tool 不再处理；False 表示未消费。
        """
        return False

    def on_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标移动事件。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费。
        """
        return False

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标释放事件。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费。
        """
        return False

    def on_key_press(self, event: QKeyEvent, transform: CoordinateTransform) -> bool:
        """键盘按下事件。

        Args:
            event: 键盘事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费。
        """
        return False
