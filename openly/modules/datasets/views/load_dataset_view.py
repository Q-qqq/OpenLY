"""加载数据集弹窗 —— Designer-backed。

选择路径与格式 → 解析种类 → 配置映射 → 确认后交给 DatasetViewModel 合并。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHeaderView,
    QSizePolicy,
    QTableWidgetItem,
    QWidget,
)

from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.viewmodels.load_dataset_vm import LoadDatasetViewModel
from openly.modules.datasets.views import load_datasetQT_ui
from openly.modules.datasets.models.importers.types import ClassAction, ParsedDataset
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog

# 划分下拉的中文业务键（与 load_datasetQT.ui / LoadDatasetViewModel 一致）
_SPLIT_KEYS = ("保持源划分", "训练集", "验证集", "非训练集")


class LoadDatasetView(FramelessDialog):
    """加载外部数据集并配置种类映射。

    Args:
        dataset_vm: 当前数据集 ViewModel（提供任务类型、种类列表与导入入口）。
        parent: 父级 QWidget。
    """

    def __init__(
        self,
        dataset_vm: DatasetViewModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._dataset_vm = dataset_vm
        self.vm = LoadDatasetViewModel(
            project_task=dataset_vm.task,
            current_classes=list(dataset_vm.class_names),
            parent=self,
        )

        self.ui = load_datasetQT_ui.Ui_LoadDataset()
        self.ui.setupUi(self)
        self.init_ui()
        self._setup_mapping_table()

        self._connect()

    def _connect(self) -> None:
        """连接控件与 VM 信号。"""
        self.ui.browse_pb.clicked.connect(self._on_browse)
        self.ui.parse_pb.clicked.connect(self._on_parse)
        self.ui.ok_pb.clicked.connect(self._on_ok)
        self.ui.cancel_pb.clicked.connect(self.reject)
        self.ui.format_cbb.currentTextChanged.connect(self._on_format_changed)
        self.ui.split_cbb.currentTextChanged.connect(self._on_split_changed)
        self.ui.path_le.editingFinished.connect(self._on_path_edited)

        self.vm.parse_finished.connect(self._on_parse_finished)
        self.vm.error_occurred.connect(self._on_error)
        self.vm.task_mismatch.connect(self._on_task_mismatch)

    def _mapping_hint(self) -> str:
        """种类映射区默认提示。"""
        return self.tr("种类映射（选择每种源类别的处理方式）")

    def _tr_action_label(self, label: str) -> str:
        """种类映射操作名显示文案（业务键仍为中文）。"""
        return {
            "合并到现有": self.tr("合并到现有"),
            "新增种类": self.tr("新增种类"),
            "不导入": self.tr("不导入"),
        }.get(label, label)

    def _split_key(self) -> str:
        """当前划分下拉对应的中文业务键。"""
        idx = self.ui.split_cbb.currentIndex()
        if 0 <= idx < len(_SPLIT_KEYS):
            return _SPLIT_KEYS[idx]
        return "保持源划分"

    # ═══════════════════════════════════════════════════════
    # 槽
    # ═══════════════════════════════════════════════════════

    def _on_browse(self) -> None:
        """选择数据集文件夹。"""
        path = QFileDialog.getExistingDirectory(
            self, self.tr("选择数据集文件夹"),
        )
        if path:
            self.ui.path_le.setText(path)
            self.vm.dataset_path = path
            self._clear_mapping_table()

    def _on_path_edited(self) -> None:
        self.vm.dataset_path = self.ui.path_le.text()
        self._clear_mapping_table()

    def _on_format_changed(self, label: str) -> None:
        self.vm.format = LoadDatasetViewModel.format_from_label(label)
        self._clear_mapping_table()

    def _on_split_changed(self, _label: str) -> None:
        self.vm.split_mode = LoadDatasetViewModel.split_from_label(self._split_key())

    def _on_parse(self) -> None:
        """触发解析。"""
        self.vm.dataset_path = self.ui.path_le.text()
        self.vm.format = LoadDatasetViewModel.format_from_label(
            self.ui.format_cbb.currentText()
        )
        self.vm.parse()

    def _on_parse_finished(self, parsed: ParsedDataset) -> None:
        """填充种类映射表，并在提示行显示项目任务与数据集任务。"""
        self._fill_mapping_table(parsed)
        dataset_task = self.vm.parsed_task_name
        hint = self.tr("当前项目任务：%1").replace("%1", self.vm.project_task_name)
        if dataset_task:
            hint += self.tr("　数据集任务：%1").replace("%1", dataset_task)
        hint += self.tr("　图像数：%1").replace("%1", str(len(parsed.items)))
        self.ui.map_hint_l.setText(hint + "\n" + self._mapping_hint())

    def _on_error(self, message: str) -> None:
        MessageDialog.warning(self, self.tr("解析失败"), message)
        self._clear_mapping_table()

    def _on_task_mismatch(self, message: str) -> None:
        """数据集任务与当前项目任务不一致 → 明确提示并清空映射表。"""
        MessageDialog.warning(self, self.tr("数据集任务不匹配"), message)
        self._clear_mapping_table()

    def _on_ok(self) -> None:
        """确认映射并委托 DatasetViewModel 导入。"""
        self._sync_mappings_from_table()
        err = self.vm.validate_for_import()
        if err:
            MessageDialog.warning(self, self.tr("无法导入"), err)
            return
        parsed = self.vm.parsed
        if parsed is None:
            return
        # 先关闭弹窗，再由 dataset_vm 弹出等待窗执行
        mappings = self.vm.mappings
        split_mode = self.vm.split_mode
        self.accept()
        self._dataset_vm.import_external_dataset(parsed, mappings, split_mode)

    # ═══════════════════════════════════════════════════════
    # 表格
    # ═══════════════════════════════════════════════════════

    def _setup_mapping_table(self) -> None:
        """配置种类映射表的列宽与表头。"""
        tw = self.ui.mapping_tw
        header = tw.horizontalHeader()
        header.setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        header.setHighlightSections(False)
        header.setSectionsClickable(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        tw.setColumnWidth(1, 156)

    @staticmethod
    def _prepare_cell_combo(combo: QComboBox) -> QComboBox:
        """单元格下拉框撑满行高，样式由表格专用 QSS 控制。"""
        combo.setMinimumHeight(28)
        combo.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        return combo

    def _clear_mapping_table(self) -> None:
        self.ui.mapping_tw.setRowCount(0)
        self.ui.map_hint_l.setText(self._mapping_hint())

    def _fill_mapping_table(self, parsed: ParsedDataset) -> None:
        """按默认映射填充表格。"""
        tw = self.ui.mapping_tw
        tw.setRowCount(0)
        current = self.vm.current_classes

        for row, src_name in enumerate(parsed.classes):
            tw.insertRow(row)
            entry = self.vm.mappings.get(src_name)

            src_item = QTableWidgetItem(src_name)
            src_item.setFlags(src_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            src_item.setTextAlignment(
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
            )
            tw.setItem(row, 0, src_item)

            action_cb = self._prepare_cell_combo(QComboBox())
            action_labels = self.vm.available_action_labels(src_name)
            for label in action_labels:
                action_cb.addItem(self._tr_action_label(label), label)
            if entry:
                desired = LoadDatasetViewModel.label_from_action(entry.action)
            elif src_name in current:
                desired = "合并到现有"
            else:
                desired = "新增种类"
            idx = action_cb.findData(desired)
            if idx >= 0:
                action_cb.setCurrentIndex(idx)
            elif action_cb.count() > 0:
                action_cb.setCurrentIndex(0)
            action_cb.currentTextChanged.connect(
                lambda _t, r=row: self._on_action_changed(r)
            )
            tw.setCellWidget(row, 1, action_cb)

            target_cb = self._prepare_cell_combo(QComboBox())
            target_cb.addItems(current if current else [])
            if entry and entry.action == ClassAction.MERGE and entry.target_name:
                target_cb.setCurrentText(entry.target_name)
            elif current and src_name in current:
                target_cb.setCurrentText(src_name)
            tw.setCellWidget(row, 2, target_cb)

            self._update_target_enabled(row)

    def _on_action_changed(self, row: int) -> None:
        self._update_target_enabled(row)

    def _update_target_enabled(self, row: int) -> None:
        """仅「合并到现有」时可编辑目标种类。"""
        action_cb = self.ui.mapping_tw.cellWidget(row, 1)
        target_cb = self.ui.mapping_tw.cellWidget(row, 2)
        if not isinstance(action_cb, QComboBox) or not isinstance(target_cb, QComboBox):
            return
        is_merge = action_cb.currentData() == "合并到现有"
        target_cb.setEnabled(is_merge and target_cb.count() > 0)

    def _sync_mappings_from_table(self) -> None:
        """从表格拉取最新映射写入 VM。"""
        tw = self.ui.mapping_tw
        for row in range(tw.rowCount()):
            src_item = tw.item(row, 0)
            action_cb = tw.cellWidget(row, 1)
            target_cb = tw.cellWidget(row, 2)
            if src_item is None or not isinstance(action_cb, QComboBox):
                continue
            src_name = src_item.text()
            key = action_cb.currentData()
            if not isinstance(key, str) or not key:
                key = "新增种类"
            action = LoadDatasetViewModel.action_from_label(key)
            target = None
            if isinstance(target_cb, QComboBox) and target_cb.isEnabled():
                target = target_cb.currentText() or None
            self.vm.set_mapping(src_name, action, target)

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新 Designer 静态文案与映射提示。"""
        split_idx = self.ui.split_cbb.currentIndex()
        self.ui.retranslateUi(self)
        if 0 <= split_idx < self.ui.split_cbb.count():
            self.ui.split_cbb.setCurrentIndex(split_idx)
        if self.ui.mapping_tw.rowCount() == 0:
            self.ui.map_hint_l.setText(self._mapping_hint())
