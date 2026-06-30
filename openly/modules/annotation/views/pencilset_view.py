"""铅笔设置对话框 —— 铅笔模式和大小的管理。

自包含的 MVVM 对话框，将铅笔模式/大小参数和 UI 控件树整合为单一的
``PencilSetDialog`` 类。

MVVM 数据流
    UI 控件 → mode/size setter → mode_changed 信号 → mixin_tool.pencil_mode
    mixin_tool.img → show() 计算笔触尺寸上限

依赖
    PencilMixin: 外部注入，通过 ``set_mixin()`` 绑定，读写 ``pencil_mode``，
                 图像从 ``mixin_tool.img`` 读取。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal

from openly.modules.annotation.views import pencil_setQT_ui
from openly.modules.annotation.views.annotationtools.pencil import PencilMixin
from openly.ui.framework.base_dialog import FramelessDialog


class PencilSetDialog(FramelessDialog):
    """铅笔设置对话框。

    自包含数据模型和 UI。通过 ``set_mixin()`` 注入 ``PencilMixin`` 实例，
    读写 ``pencil_mode``；从 ``mixin_tool.img`` 读取图像以计算笔触尺寸上限。
    """

    # ── 信号 ──────────────────────────────────────────────────

    mode_changed = Signal(str)   # 铅笔模式变更 ("add" | "sub")
    size_changed = Signal(int)   # 笔触大小变更

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── 内部数据 ──
        self._mode: str = "add"
        self._size: int = 30

        # ── 外部引用 ──
        self._mixin_tool: PencilMixin | None = None

        # ── UI 加载 ──
        self.ui = pencil_setQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self._connect()

    # ═══════════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════════

    @property
    def mode(self) -> str:
        """当前铅笔模式 ("add" | "sub")。"""
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if self._mode == value:
            return
        self._mode = value
        self.mode_changed.emit(value)

    @property
    def size(self) -> int:
        """当前笔触大小。"""
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        if self._size == value:
            return
        self._size = value
        self.size_changed.emit(value)

    # ═══════════════════════════════════════════════════════════
    # 外部引用注入
    # ═══════════════════════════════════════════════════════════

    def set_mixin(self, mixin: PencilMixin) -> None:
        """注入 ``PencilMixin`` 实例，用于读写铅笔模式。
        图像从 ``mixin_tool.img`` 读取。

        通常传入持有 PencilMixin 的 Tool（如 ``SegmentTool``）。

        Args:
            mixin: 实现了 PencilMixin 的对象实例。
        """
        self._mixin_tool = mixin

    @property
    def mixin_tool(self) -> PencilMixin | None:
        """当前绑定的 PencilMixin 实例。"""
        return self._mixin_tool

    # ═══════════════════════════════════════════════════════════
    # 最大笔触尺寸
    # ═══════════════════════════════════════════════════════════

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

    # ═══════════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════════

    def _connect(self) -> None:
        """建立 UI 控件信号 → 槽函数 的连接。"""
        # 铅笔模式单选按钮
        self.ui.Pencil_add_rb.clicked.connect(lambda: setattr(self, 'mode', 'add'))
        self.ui.Pencil_sub_pb.clicked.connect(lambda: setattr(self, 'mode', 'sub'))
        # 笔触大小滑块
        self.ui.Pencil_size_hs.valueChanged.connect(lambda v: setattr(self, 'size', v))

        # 模式变更 → 同步到 mixin_tool
        self.mode_changed.connect(self._on_mode_changed)

    # ═══════════════════════════════════════════════════════════
    # UI 事件响应
    # ═══════════════════════════════════════════════════════════

    def _on_mode_changed(self, mode: str) -> None:
        """铅笔模式变更 → 同步到 mixin_tool.pencil_mode。"""
        if self._mixin_tool is not None:
            self._mixin_tool.pencil_mode = mode

    # ═══════════════════════════════════════════════════════════
    # 显示 / 刷新
    # ═══════════════════════════════════════════════════════════

    def show(self) -> None:
        """显示前从 mixin_tool 加载当前状态并配置 UI 范围。"""
        if self._mixin_tool is not None:
            self._mode = getattr(self._mixin_tool, "pencil_mode", "add")
        img = self._mixin_tool.img if self._mixin_tool is not None else None
        max_sz = self.get_max_pencil_size(img)

        self.ui.Pencil_size_hs.setMaximum(max_sz)
        self.ui.Pencil_size_sb.setMaximum(max_sz)

        if self._mode == "add":
            self.ui.Pencil_add_rb.setChecked(True)
        else:
            self.ui.Pencil_sub_pb.setChecked(True)

        super().show()
