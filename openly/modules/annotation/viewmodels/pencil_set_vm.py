"""铅笔设置 ViewModel —— 管理铅笔模式和笔触大小参数。

从 ``PencilSetDialog`` 提取，遵循 MVVM 原则：
VM 持有数据和 Mixin 引用，View 仅负责 UI 控件读写。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openly.core.observable import Observable

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.pencil import PencilMixin


class PencilSetViewModel(Observable):
    """铅笔设置 ViewModel —— 管理铅笔模式和笔触大小。

    属性通过 ``set_prop`` 管理，变更时自动发射 ``property_changed`` 信号。
    """

    def __init__(self, parent=None) -> None:
        """初始化铅笔设置 ViewModel。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._mixin_tool: PencilMixin | None = None

    # ═══════════════════════════════════════════════════════
    # Mixin 引用管理
    # ═══════════════════════════════════════════════════════

    def set_mixin(self, mixin: PencilMixin) -> None:
        """注入 ``PencilMixin`` 实例，用于读写铅笔模式。

        通常传入持有 PencilMixin 的 Tool（如 ``SegmentTool``）。

        Args:
            mixin: 实现了 PencilMixin 的对象实例。
        """
        self._mixin_tool = mixin

    @property
    def mixin_tool(self) -> PencilMixin | None:
        """当前绑定的 PencilMixin 实例。"""
        return self._mixin_tool

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def mode(self) -> str:
        """当前铅笔模式（"add" | "sub"）。"""
        return getattr(self, "_mode", "add")

    def set_mode(self, value: str) -> None:
        """设置铅笔模式并同步到 mixin_tool。

        Args:
            value: 铅笔模式（"add" 或 "sub"/"erase"）。
        """
        self.set_prop("mode", value)
        if self._mixin_tool is not None:
            self._mixin_tool.pencil_mode = value

    @property
    def size(self) -> int:
        """当前笔触大小。"""
        return getattr(self, "_size", 30)

    def set_size(self, value: int) -> None:
        """设置笔触大小。

        Args:
            value: 笔触大小（像素）。
        """
        self.set_prop("size", value)

    # ═══════════════════════════════════════════════════════
    # 工具方法
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def get_max_pencil_size(img: np.ndarray | None = None) -> int:
        """获取基于图像尺寸的最大笔触大小。

        Args:
            img: 图像数组。为 None 时返回默认值 255。

        Returns:
            max(height, width) 或 255。
        """
        if img is not None:
            h, w = img.shape[:2]
            return max(h, w)
        return 255
