"""BaseTool —— 标注工具的抽象基类。

纯接口定义，不继承 QObject，不含信号/Instances/State。
具体实现见 AnnotationTool（annotation_tool.py）。
"""

from __future__ import annotations

"""BaseTool —— 标注工具的抽象基类。

纯接口定义，不继承 QObject，不含信号/Instances/State。
具体实现见 AnnotationTool（annotation_tool.py）。
"""

from abc import abstractmethod

from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPainter, QAction
from PySide6.QtWidgets import QMenu

from openly.ui.widgets.canvas.transform import CoordinateTransform


class BaseTool:
    """标注工具抽象基类。

    只定义接口契约，不做 QObject、不持数据。
    AnnotationTool 在此基础上增加 QObject + Signal + Instances + State。
    """

    task: str = ""

    # ── 抽象方法 ────────────────────────────────────────────

    @abstractmethod
    def draw(
        self,
        painter: QPainter,
        transform: CoordinateTransform,
        pix_w: int,
        pix_h: int,
        show_true: bool = True,
        show_pred: bool = False,
        bounding_rect: bool = False,
        show_cls: bool = True,
    ) -> None:
        """绘制标注（通用管线）。"""
        ...

    @abstractmethod
    def find_hit(
        self, mouse_pos: tuple[float, float], transform: CoordinateTransform,
    ) -> Qt.CursorShape:
        """遍历 instances 做命中检测，返回光标形状。"""
        ...

    # ── 事件（抽象） ─────────────────────────────────────────

    @abstractmethod
    def on_key_press(
        self, event: QKeyEvent, transform: CoordinateTransform,
    ) -> bool:
        ...

    @abstractmethod
    def on_mouse_press(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        ...

    @abstractmethod
    def on_mouse_move(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        ...

    @abstractmethod
    def on_mouse_release(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        ...

    @abstractmethod
    def build_context_menu(self) -> QMenu | None:
        ...

    @abstractmethod
    def handle_context_action(self, action: QAction) -> bool:
        ...

    @abstractmethod
    def on_init(self) -> None:
        ...

    @abstractmethod
    def on_load_image(self, img=None) -> None:
        ...

    @abstractmethod
    def cancel(self) -> None:
        ...

    @abstractmethod
    def clear(self) -> None:
        ...

    # ── 右键菜单开关 ──────────────────────────────────────────

    def is_context_menu_enabled(self) -> bool:
        """是否允许显示右键菜单。子类可覆写以在特定状态下禁用。"""
        return True
