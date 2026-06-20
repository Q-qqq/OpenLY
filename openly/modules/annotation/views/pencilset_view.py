"""铅笔设置对话框 —— 铅笔模式和大小的管理。

自包含的 MVVM 对话框：整合了原 ``PencilSetModel``（纯数据）、
``PencilSetViewModel``（状态通知）和 ``PencilSetView``（UI 控件树）
为一个 ``PencilSetDialog`` 类。

MVVM 原则：Dialog 持有 img_label 控件引用，负责将模式/大小同步到控件。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal

from openly.modules.annotation.views import pencil_setQT_ui
from openly.ui.framework.base_dialog import FramelessDialog


class PencilSetDialog(FramelessDialog):
    """铅笔设置对话框。

    自包含数据模型和 UI。持有 ``img_label`` 引用以同步铅笔状态。
    """

    # ── 信号 ──────────────────────────────────────────────────

    mode_changed = Signal(str)   # 铅笔模式变更
    size_changed = Signal(int)   # 笔触大小变更

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── 内部数据 ──
        self._mode: str = "add"
        self._size: int = 30

        # ── 控件引用 ──
        self._img_label = None

        # ── UI 加载 ──
        self.ui = pencil_setQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self._connect()

    # ═══════════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════════

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if self._mode == value:
            return
        self._mode = value
        self.mode_changed.emit(value)

    @property
    def size(self) -> int:
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        if self._size == value:
            return
        self._size = value
        self.size_changed.emit(value)

    # ═══════════════════════════════════════════════════════════
    # img_label 绑定
    # ═══════════════════════════════════════════════════════════

    def set_img_label(self, lbl) -> None:
        """绑定图像标注控件（View 层持有引用）。"""
        self._img_label = lbl

    @property
    def img_label(self):
        return self._img_label

    # ═══════════════════════════════════════════════════════════
    # 最大笔触尺寸
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def get_max_pencil_size(img: np.ndarray | None = None) -> int:
        """获取基于图像尺寸的最大笔触大小。"""
        if img is not None:
            h, w = img.shape[:2]
            return max(h, w)
        return 255

    # ═══════════════════════════════════════════════════════════
    # UI 连接
    # ═══════════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → 状态 + img_label 同步。"""
        self.ui.Pencil_add_rb.clicked.connect(lambda: setattr(self, 'mode', 'add'))
        self.ui.Pencil_sub_pb.clicked.connect(lambda: setattr(self, 'mode', 'sub'))
        self.ui.Pencil_size_hs.valueChanged.connect(lambda v: setattr(self, 'size', v))

        # 模式变更 → img_label
        self.mode_changed.connect(self._on_mode_changed)

    def _on_mode_changed(self, mode: str) -> None:
        """铅笔模式变更 → 同步到 img_label。"""
        if self._img_label is not None:
            self._img_label.pencil_mode = mode

    # ═══════════════════════════════════════════════════════════
    # 显示 / 刷新
    # ═══════════════════════════════════════════════════════════

    def show(self) -> None:
        """显示前从 img_label 加载当前状态并配置 UI。"""
        if self._img_label is not None:
            self._mode = getattr(self._img_label, "pencil_mode", "add")
            max_sz = self.get_max_pencil_size(self._img_label.img)
        else:
            max_sz = self.get_max_pencil_size()

        self.ui.Pencil_size_hs.setMaximum(max_sz)
        self.ui.Pencil_size_sb.setMaximum(max_sz)

        if self._mode == "add":
            self.ui.Pencil_add_rb.setChecked(True)
        else:
            self.ui.Pencil_sub_pb.setChecked(True)

        super().show()

