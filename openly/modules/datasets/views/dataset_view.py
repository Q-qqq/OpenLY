"""数据集图像筛选主视图 —— Designer-backed。

左侧 QListView（IconMode 缩略图网格）+ 右侧筛选面板（QGroupBox）。
MVVM 原则：View 纯 UI，不处理业务逻辑，通过信号委托给 ViewModel。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QWidget, QListView, QAbstractItemView, QMenu,
)

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views import datasetQT_ui
from openly.modules.datasets.views.class_manager_view import ClassManagerView
from openly.modules.datasets.viewmodels.image_list_vm import ImageListModel
from openly.modules.datasets.views.image_list_delegate import ImageListDelegate


class DatasetView(QObject):
    """数据集图像筛选主视图。

    左侧 QListView（IconMode 缩略图）+ 右侧筛选面板。

    Args:
        view_model: DatasetViewModel 实例。
        parent: 父级 QObject。
    """

    selection_changed = Signal(dict)

    def __init__(self, view_model : DatasetViewModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.vm = view_model

        # ── 创建根 widget 并加载 Designer UI ──
        self._widget = QWidget()
        self.ui = datasetQT_ui.Ui_Dataset()
        self.ui.setupUi(self._widget)

        # ── 配置 QListView ──
        self._selected_filename: str = ""  # 当前选中图像的文件名，用于修改操作后重新定位
        self._setup_list_view()

        # ── 创建图像列表 Model / Delegate ──
        self._lv_model = ImageListModel(self.ui.images_lv)
        self._delegate = ImageListDelegate("", self.ui.images_lv)
        self.ui.images_lv.setModel(self._lv_model)
        self.ui.images_lv.setItemDelegate(self._delegate)

        # ── 连接图像列表数据信号 → Model 查询 ──
        model = self.vm.model
        self._lv_model.CountRequested.connect(
            lambda cond: self._lv_model.set_total_count(model.query_count(cond))
        )
        self._lv_model.DataBlockRequested.connect(
            lambda off, lim, cond: self._lv_model.append_data(
                [ImageInfo.from_dict(row) for row in model.query_images(cond, off, lim)]
            )
        )

        # ── VM 数据变更 → Model 精准更新 ──
        self.vm.data_mutated.connect(self._lv_model.handle_mutation)

        # ── Model 信号 → View 选中行 ──
        self._lv_model.Reselect_Image_Signal.connect(
            lambda idx: self.ui.images_lv.setCurrentIndex(self._lv_model.index(idx, 0))
            if idx >= 0 else None
        )

        # ── 连接控件信号 ──
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 公开属性
    # ═══════════════════════════════════════════════════════

    @property
    def widget(self) -> QWidget:
        """返回根控件，供 shell 嵌入主窗口布局。"""
        return self._widget

    @property
    def list_model(self) -> ImageListModel:
        """返回图像列表 Model，供外部查询当前数据。"""
        return self._lv_model

    # ═══════════════════════════════════════════════════════
    # QListView 配置
    # ═══════════════════════════════════════════════════════

    def _setup_list_view(self) -> None:
        """配置 images_lv 为 IconMode 缩略图网格。"""
        lv = self.ui.images_lv
        lv.setViewMode(QListView.ViewMode.IconMode)
        lv.setFlow(QListView.Flow.LeftToRight)
        lv.setWrapping(False)
        lv.setResizeMode(QListView.ResizeMode.Adjust)
        lv.setSpacing(10)
        lv.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        lv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        lv.customContextMenuRequested.connect(self._on_context_menu)
        lv.selectionModel().selectionChanged.connect(self._on_selection_changed)

    def init_project(self, project_path: str, init_task: str) -> None:
        """初始化项目相关数据。

        级联委托：ViewModel → Model，完成后取 project_path 设置缩略图路径。

        Args:
            project_path: 项目根路径。
            init_task: 任务类型。
        """
        self.vm.init_project(project_path, init_task)
        thumb_base = f"{self.vm.project_path}/data/thumbnails"
        self._delegate.set_thumb_base(thumb_base)

    def set_experiment(self, experiment_path: str) -> None:
        """刷新混淆矩阵下拉选项。

        级联委托：ViewModel → Model，完成后从 ViewModel 取转换后的下拉选项。

        Args:
            experiment_path: 实验目录路径。
        """
        self.vm.set_experiment(experiment_path)
        options = self.vm.get_confusion_options()
        if options:
            self.set_confusion_options(options)

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """View 控件 → ViewModel，以及 ViewModel → View 更新。"""
        # ── View → VM ──
        self.ui.id_cbb.currentTextChanged.connect(self.vm.set_id_filter)
        self.ui.date_start_de.dateChanged.connect(self._on_date_changed)
        self.ui.date_end_de.dateChanged.connect(self._on_date_changed)
        self.ui.dataset_cbb.currentTextChanged.connect(self._on_dataset_changed)
        self.ui.class_cbb.currentTextChanged.connect(self.vm.set_class_filter)
        self.ui.class_ops_pb.clicked.connect(self._on_class_ops)
        self.ui.confusion_cbb.currentTextChanged.connect(self.vm.set_confusion_filter)
        self.ui.tags_cbb.currentTextChanged.connect(self.vm.set_tag_filter)
        self.ui.search_le.textChanged.connect(self.vm.set_search)

        self.ui.reset_pb.clicked.connect(self._on_reset)
        self.ui.refresh_pb.clicked.connect(self.vm.refresh)
        self.ui.select_all_pb.clicked.connect(self.ui.images_lv.selectAll)
        self.ui.batch_ops_pb.clicked.connect(self._on_batch_ops)

        # ── VM → View ──
        self.vm.total_count_changed.connect(self._on_total_changed)
        self.vm.classes_changed.connect(self._on_classes_changed)

    # ═══════════════════════════════════════════════════════
    # 公开控件填充方法
    # ═══════════════════════════════════════════════════════

    def set_class_options(self, names: list[str]) -> None:
        """设置类别下拉选项。"""
        self.ui.class_cbb.blockSignals(True)
        self.ui.class_cbb.clear()
        self.ui.class_cbb.addItem("all")
        for n in names:
            self.ui.class_cbb.addItem(n)
        self.ui.class_cbb.blockSignals(False)

    def set_tag_options(self, tags: list[str]) -> None:
        """设置标签下拉选项。"""
        self.ui.tags_cbb.blockSignals(True)
        current = self.ui.tags_cbb.currentText()
        self.ui.tags_cbb.clear()
        for t in tags:
            self.ui.tags_cbb.addItem(t)
        if current:
            self.ui.tags_cbb.setCurrentText(current)
        self.ui.tags_cbb.blockSignals(False)

    def set_confusion_options(self, names: list[str]) -> None:
        """设置混淆矩阵下拉选项。"""
        self.ui.confusion_cbb.blockSignals(True)
        self.ui.confusion_cbb.clear()
        self.ui.confusion_cbb.addItem("all")
        for n in names:
            self.ui.confusion_cbb.addItem(n)
        self.ui.confusion_cbb.blockSignals(False)

    def set_ops_options(self, ops: list[str]) -> None:
        """设置批量操作下拉选项。"""
        self.ui.ops_cbb.blockSignals(True)
        self.ui.ops_cbb.clear()
        self.ui.ops_cbb.addItems(ops)
        self.ui.ops_cbb.blockSignals(False)



    @staticmethod
    def _ops_for_dataset(dataset: str) -> list[str]:
        """根据数据集类型返回可用操作列表。"""
        if dataset == "训练集":
            return ["删除", "转验证集", "转未标注集", "设置标签"]
        elif dataset == "验证集":
            return ["删除", "转训练集", "转未标注集", "设置标签"]
        elif dataset in ("未标注集", "no_label"):
            return ["删除", "转训练集", "转验证集", "设置标签"]
        else:
            return ["删除", "转训练集", "转验证集", "转未标注集", "设置标签"]

    # ═══════════════════════════════════════════════════════
    # 获取选中图像
    # ═══════════════════════════════════════════════════════

    def get_selected_images(self) -> list[ImageInfo]:
        """获取当前选中的图像信息列表。"""
        indexes = self.ui.images_lv.selectedIndexes()
        return [
            idx.data(Qt.ItemDataRole.UserRole)
            for idx in indexes
            if idx.isValid()
        ]

    # ═══════════════════════════════════════════════════════
    # 私有槽 —— 用户操作
    # ═══════════════════════════════════════════════════════

    def _on_reset(self) -> None:
        """重置所有筛选条件并清空控件。"""
        self.ui.id_cbb.setCurrentText("")
        self.ui.date_start_de.setDate(self.ui.date_start_de.minimumDate())
        self.ui.date_end_de.setDate(self.ui.date_end_de.maximumDate())
        self.ui.dataset_cbb.setCurrentText("总样本集")
        self.ui.class_cbb.setCurrentText("all")
        self.ui.confusion_cbb.setCurrentText("all")
        self.ui.tags_cbb.setCurrentText("")
        self.ui.search_le.setText("")
        self.vm.reset_filters()

    def _on_dataset_changed(self, ds: str) -> None:
        """数据集下拉切换 → 通知 VM 并直接更新操作下拉框。"""
        self.vm.set_dataset_filter(ds)
        self.set_ops_options(self._ops_for_dataset(ds))

    def _on_date_changed(self) -> None:
        """任一日期控件变更 → 通知 VM。"""
        start = self.ui.date_start_de.date().toString("yyyy-MM-dd")
        end = self.ui.date_end_de.date().toString("yyyy-MM-dd")
        self.vm.set_date_range(start, end)

    def _on_batch_ops(self) -> None:
        """批量操作按钮点击 —— 收集选中图像并委托 VM。"""
        ops = self.ui.ops_cbb.currentText()
        img_infos = self.get_selected_images()
        if not img_infos:
            return
        self.vm.batch_operation(ops, img_infos)

    def _on_class_ops(self) -> None:
        """打开种类管理对话框。"""
        dialog = ClassManagerView(self.vm, self._widget)
        dialog.exec_()

    def _on_context_menu(self, pos) -> None:
        """右键菜单 —— 上下文批量操作。"""
        img_infos = self.get_selected_images()
        if not img_infos:
            return

        dataset = self.ui.dataset_cbb.currentText()

        menu = QMenu(self._widget)
        menu.setObjectName("right_menu")

        delete_a = QAction(text="删除", parent=menu)
        delete_a.setToolTip("删除样本")
        delete_a.triggered.connect(lambda: self.vm.batch_operation("删除", img_infos))

        to_train_a = QAction(text="转训练集", parent=menu)
        to_train_a.setToolTip("数据转移至训练集")
        to_train_a.triggered.connect(lambda: self._modify_and_reselect("转训练集", img_infos))

        to_val_a = QAction(text="转验证集", parent=menu)
        to_val_a.setToolTip("数据转移至验证集")
        to_val_a.triggered.connect(lambda: self._modify_and_reselect("转验证集", img_infos))

        to_no_label_a = QAction(text="转未标注", parent=menu)
        to_no_label_a.setToolTip("转未标注")
        to_no_label_a.triggered.connect(lambda: self._modify_and_reselect("转未标注集", img_infos))

        set_tag_a = QAction(text="设置标签", parent=menu)
        set_tag_a.setToolTip("给图像贴上标签")
        set_tag_a.triggered.connect(lambda: self._modify_and_reselect("设置标签", img_infos))

        export_a = QAction(text="导出原图", parent=menu)
        export_a.setToolTip("导出所选图像的原图")
        export_a.triggered.connect(lambda: self.vm.export_images(img_infos))

        menu.addAction(delete_a)
        if dataset == "训练集":
            menu.addActions([to_val_a, to_no_label_a, set_tag_a, export_a])
        elif dataset == "验证集":
            menu.addActions([to_train_a, to_no_label_a, set_tag_a, export_a])
        elif dataset == "未标注集":
            menu.addActions([to_train_a, to_val_a, set_tag_a, export_a])
        elif dataset == "总样本集":
            menu.addActions([to_train_a, to_val_a, to_no_label_a, set_tag_a, export_a])

        menu.exec_(self.ui.images_lv.mapToGlobal(pos))

    def _modify_and_reselect(self, op_name: str, img_infos: list[ImageInfo]) -> None:
        """修改操作后重新选中当前图像。"""
        filename = self._selected_filename
        self.vm.batch_operation(op_name, img_infos)
        if filename:
            for i, item in enumerate(self._lv_model.images):
                if item.filename == filename:
                    self.ui.images_lv.setCurrentIndex(self._lv_model.index(i, 0))
                    break

    def _on_selection_changed(self) -> None:
        """选中图像变更 → 记录文件名并发射信号。"""
        indexes = self.ui.images_lv.selectedIndexes()
        if indexes:
            idx = indexes[0]
            info = idx.data(Qt.ItemDataRole.UserRole)
            if info:
                self._selected_filename = info.get("filename", "")
                self.selection_changed.emit(info)

    # ═══════════════════════════════════════════════════════
    # 私有槽 —— ViewModel 通知
    # ═══════════════════════════════════════════════════════

    def _on_total_changed(self, total: int) -> None:
        """筛选总数变更 → 更新状态标签和总数标签。"""
        self.ui.status_l.setText(f"共 {total} 张图像")
        self.ui.total_count_l.setText(str(total))

    def _on_classes_changed(self, names: list[str]) -> None:
        """种类变更 → 刷新种类下拉框并触发重新筛选。"""
        self.set_class_options(names)
        self.vm.set_class_filter(self.ui.class_cbb.currentText())


