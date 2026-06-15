"""铅笔设置 View。

MVVM 原则：View 持有 img_label 控件引用，负责从控件读取/写入状态。
ViewModel 仅管理模式/大小状态并通过 Signal 通知。
"""

from __future__ import annotations

from openly.modules.annotation.views import pencil_setQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.annotation.viewmodels.pencilset_vm import PencilSetViewModel


class PencilSetView(FramelessDialog):
    """铅笔设置对话框。

    持有 ``img_label`` 引用以同步铅笔状态。
    ViewModel 仅管理纯数据状态。
    """

    def __init__(self, view_model: PencilSetViewModel, parent=None):
        super().__init__(parent)
        self.vm = view_model
        self._img_label = None  # View 层持有控件引用

        self.ui = pencil_setQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._connect()

    def _connect(self) -> None:
        """连接 UI 控件 → ViewModel，以及 ViewModel 信号 → img_label。"""
        # UI → ViewModel
        self.ui.Pencil_add_rb.clicked.connect(
            lambda: setattr(self.vm, 'mode', 'add')
        )
        self.ui.Pencil_sub_pb.clicked.connect(
            lambda: setattr(self.vm, 'mode', 'sub')
        )
        self.ui.Pencil_size_hs.valueChanged.connect(
            lambda v: setattr(self.vm, 'size', v)
        )

        # ViewModel 信号 → img_label（View 负责桥接）
        self.vm.property_changed.connect(self._on_vm_prop_changed)

    # ── img_label 绑定（仅在 View 层） ──

    def set_img_label(self, lbl) -> None:
        """绑定图像标注控件（仅 View 层持有引用）。"""
        self._img_label = lbl

    @property
    def img_label(self):
        return self._img_label

    # ── 显示/刷新 ──

    def show(self) -> None:
        """显示前从 img_label 加载当前状态并配置 UI。"""
        if self._img_label is not None:
            # 从 img_label 加载当前模式
            self.vm.mode = getattr(self._img_label, "pencil_mode", "add")
            # 根据图像尺寸设置最大笔触
            max_sz = self.vm.get_max_size(self._img_label.img)
        else:
            max_sz = self.vm.get_max_size()

        self.ui.Pencil_size_hs.setMaximum(max_sz)
        self.ui.Pencil_size_sb.setMaximum(max_sz)

        if self.vm.mode == "add":
            self.ui.Pencil_add_rb.setChecked(True)
        else:
            self.ui.Pencil_sub_pb.setChecked(True)

        super().show()

    # ── ViewModel 信号 → img_label ──

    def _on_vm_prop_changed(self, name: str, value: object) -> None:
        """ViewModel 属性变更 → 同步到 img_label。"""
        if self._img_label is not None and name == "pencil_mode":
            self._img_label.pencil_mode = value
