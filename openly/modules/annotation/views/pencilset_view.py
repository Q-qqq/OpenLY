"""铅笔设置对话框 —— 铅笔模式和大小的管理。

遵循 MVVM 架构：View 持有 ``PencilSetViewModel``，UI 控件直接读写 VM 属性。

数据流:
    UI 控件 → VM.set_mode()/set_size() → mode_changed/size_changed 信号
    显示时从 VM 读取当前状态同步到 UI

依赖:
    PencilSetViewModel: 管理模式和大小参数。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from openly.modules.annotation.views import pencil_setQT_ui
from openly.ui.framework.base_dialog import FramelessDialog

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.pencil_set_vm import PencilSetViewModel
    from openly.modules.annotation.views.annotationtools.pencil import PencilMixin


class PencilSetDialog(FramelessDialog):
    """铅笔设置对话框。

    通过 ``PencilSetViewModel`` 管理铅笔模式和笔触大小。
    Mixin 引用通过 VM 的 ``set_mixin()`` 注入。
    """

    # ── 信号 ──
    mode_changed = Signal(str)   # 铅笔模式变更 ("add" | "sub")
    size_changed = Signal(int)   # 笔触大小变更

    def __init__(self, view_model: PencilSetViewModel, parent=None) -> None:
        """初始化铅笔设置对话框。

        Args:
            view_model: 铅笔设置 ViewModel。
            parent: 父窗口。
        """
        super().__init__(parent)
        self.vm = view_model

        # ── UI 加载 ──
        self.ui = pencil_setQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 外部引用注入
    # ═══════════════════════════════════════════════════════

    def set_mixin(self, mixin: PencilMixin) -> None:
        """注入 ``PencilMixin`` 实例，委托给 VM。

        Args:
            mixin: 实现了 PencilMixin 的对象实例。
        """
        self.vm.set_mixin(mixin)

    # ═══════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """建立 UI 控件信号 → VM 方法的连接。"""
        # 铅笔模式单选按钮 → VM
        self.ui.Pencil_add_rb.clicked.connect(
            lambda: self._on_mode_selected("add")
        )
        self.ui.Pencil_sub_pb.clicked.connect(
            lambda: self._on_mode_selected("sub")
        )
        # 笔触大小滑块 → VM
        self.ui.Pencil_size_hs.valueChanged.connect(self._on_size_changed)

    # ═══════════════════════════════════════════════════════
    # UI 事件响应
    # ═══════════════════════════════════════════════════════

    def _on_mode_selected(self, mode: str) -> None:
        """铅笔模式变更 → 同步到 VM 并发射信号。

        Args:
            mode: 铅笔模式（"add" 或 "sub"）。
        """
        self.vm.set_mode(mode)
        self.mode_changed.emit(mode)

    def _on_size_changed(self, value: int) -> None:
        """笔触大小变更 → 同步到 VM 并发射信号。

        Args:
            value: 笔触大小。
        """
        self.vm.set_size(value)
        self.size_changed.emit(value)

    # ═══════════════════════════════════════════════════════
    # 显示 / 刷新
    # ═══════════════════════════════════════════════════════

    def show(self) -> None:
        """显示前从 VM 加载当前状态并配置 UI 范围。"""
        mixin = self.vm.mixin_tool
        img = mixin.img if mixin is not None else None
        max_sz = self.vm.get_max_pencil_size(img)

        self.ui.Pencil_size_hs.setMaximum(max_sz)
        self.ui.Pencil_size_sb.setMaximum(max_sz)

        # 从 VM 同步模式到 UI
        mode = self.vm.mode
        if mode == "add":
            self.ui.Pencil_add_rb.setChecked(True)
        else:
            self.ui.Pencil_sub_pb.setChecked(True)

        super().show()
