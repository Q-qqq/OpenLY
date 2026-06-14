"""额外参数 View —— ExtraArgs 对话框的薄包装。

从 ``APP.Make.extraargsM.ExtraArgs`` + ``Ui_ExtraArgs`` 迁移。
"""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

from openly.modules.training.views import extra_argsQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.training.viewmodels.extra_args_vm import ExtraArgsViewModel


class ExtraArgsView(FramelessDialog):
    """额外训练参数对话框（模型规模、切片、epochs/batch）。"""

    def __init__(
        self,
        view_model: ExtraArgsViewModel,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model
        self.ui = extra_argsQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._connect_signals()

    def _connect_signals(self) -> None:
        self.ui.OK_pb.clicked.connect(self._on_ok)

        # 控件值变更 → 同步到 ViewModel
        self.ui.Epochs_cbb.currentTextChanged.connect(
            lambda v: setattr(self.vm, 'epochs', int(v) if v.isdigit() else 100)
        )
        self.ui.Batch_cbb.currentTextChanged.connect(
            lambda v: setattr(self.vm, 'batch', int(v) if v.isdigit() else 16)
        )
        self.ui.Scales_cbb.currentTextChanged.connect(
            lambda v: setattr(self.vm, 'scale', v)
        )
        self.ui.Slice_gb.toggled.connect(
            lambda v: setattr(self.vm, 'slice_enabled', v)
        )
        self.ui.Slice_size_cbb.currentTextChanged.connect(
            lambda v: setattr(self.vm, 'slice_size', v)
        )
        self.ui.Overlap_cbb.currentTextChanged.connect(
            lambda v: setattr(self.vm, 'slice_overlap', v)
        )

    def _on_ok(self) -> None:
        try:
            self.vm.save_to_experiment()
            args = self.vm.build_args()
            self._result = (True, args)
            self.done(1)
        except Exception as e:
            QMessageBox.information(self, "提示", str(e))
            self._result = (False, {})
            self.done(0)

    def exec(self) -> tuple[bool, dict]:
        """显示对话框并返回 (确认状态, 额外参数字典)。"""
        super().exec()
        return getattr(self, '_result', (False, {}))
