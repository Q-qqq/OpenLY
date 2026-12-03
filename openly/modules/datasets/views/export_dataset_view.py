"""导出数据集弹窗 —— Designer-backed。

选择导出路径与格式后，委托 DatasetViewModel 执行导出。
"""

from __future__ import annotations

from PySide6.QtWidgets import QFileDialog, QWidget

from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.viewmodels.export_dataset_vm import ExportDatasetViewModel
from openly.modules.datasets.views import export_datasetQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog


class ExportDatasetView(FramelessDialog):
    """导出当前数据集为指定格式。

    Args:
        dataset_vm: 当前数据集 ViewModel。
        parent: 父级 QWidget。
    """

    def __init__(
        self,
        dataset_vm: DatasetViewModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._dataset_vm = dataset_vm
        self.vm = ExportDatasetViewModel(
            project_task=dataset_vm.task,
            parent=self,
        )

        self.ui = export_datasetQT_ui.Ui_ExportDataset()
        self.ui.setupUi(self)
        self.init_ui()
        self._populate_formats()
        self._connect()

    def _populate_formats(self) -> None:
        """按任务填充可用导出格式。"""
        self.ui.format_cbb.clear()
        labels = self.vm.available_format_labels()
        if not labels:
            self.ui.format_cbb.addItem(self.tr("（当前任务无可用格式）"))
            self.ui.ok_pb.setEnabled(False)
            return
        self.ui.format_cbb.addItems(labels)
        self.vm.format = ExportDatasetViewModel.format_from_label(labels[0])

    def _connect(self) -> None:
        """连接控件信号。"""
        self.ui.browse_pb.clicked.connect(self._on_browse)
        self.ui.ok_pb.clicked.connect(self._on_ok)
        self.ui.cancel_pb.clicked.connect(self.reject)
        self.ui.format_cbb.currentTextChanged.connect(self._on_format_changed)
        self.ui.path_le.editingFinished.connect(self._on_path_edited)

    def _on_browse(self) -> None:
        """选择导出文件夹。"""
        path = QFileDialog.getExistingDirectory(
            self, self.tr("选择导出文件夹"),
        )
        if path:
            self.ui.path_le.setText(path)
            self.vm.export_path = path

    def _on_path_edited(self) -> None:
        self.vm.export_path = self.ui.path_le.text()

    def _on_format_changed(self, label: str) -> None:
        self.vm.format = ExportDatasetViewModel.format_from_label(label)

    def _on_ok(self) -> None:
        """校验后关闭弹窗并触发导出。"""
        self.vm.export_path = self.ui.path_le.text()
        self.vm.format = ExportDatasetViewModel.format_from_label(
            self.ui.format_cbb.currentText()
        )
        err = self.vm.validate_for_export()
        if err:
            MessageDialog.warning(self, self.tr("无法导出"), err)
            return
        export_dir = self.vm.export_path
        fmt = self.vm.format
        self.accept()
        self._dataset_vm.export_dataset(export_dir, fmt)

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新 Designer 静态文案与格式占位项。"""
        current = self.ui.format_cbb.currentText()
        enabled = self.ui.ok_pb.isEnabled()
        self.ui.retranslateUi(self)
        self._populate_formats()
        if enabled and current:
            idx = self.ui.format_cbb.findText(current)
            if idx >= 0:
                self.ui.format_cbb.setCurrentIndex(idx)
