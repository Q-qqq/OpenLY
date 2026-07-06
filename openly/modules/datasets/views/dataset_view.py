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
from openly.modules.datasets.viewmodels.image_list_vm import ImageListModel
from openly.modules.datasets.views.image_list_delegate import ImageListDelegate
from openly.foundation.logging_ import AppLogger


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
        self._lv_model: ImageListModel | None = None
        self._setup_list_view()

        # ── 连接信号 ──
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 公开属性
    # ═══════════════════════════════════════════════════════

    @property
    def widget(self) -> QWidget:
        """返回根控件，供 shell 嵌入主窗口布局。"""
        return self._widget

    @property
    def list_model(self) -> ImageListModel | None:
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

    def bind_image_model(self, dataset_vm: DatasetViewModel) -> None:
        """绑定 ImageListModel 到 DatasetViewModel 的数据信号。

        ImageListModel 不持有任何外部引用，所有 I/O 通过信号桥接：
        - 请求信号（CountRequested / DataBlockRequested / DeleteDataRequested）
          连接到此处的 lambda，通过 dataset_vm.model.db 执行实际查询。
        - dataset_vm 的数据变更信号连接到 Model 的增删改方法。

        Args:
            dataset_vm: DatasetViewModel 实例，提供数据变更信号和数据库访问。
        """
        db = dataset_vm.model.db

        # 创建 Model（不持有 DB 或渲染资源）
        self._lv_model = ImageListModel(self.ui.images_lv)

        # 创建 Delegate（View 层负责缩略图加载和缓存）
        thumb_base = f"{dataset_vm.model.proj_settings.name}/data/thumbnails"
        delegate = ImageListDelegate(thumb_base, self.ui.images_lv)

        self.ui.images_lv.setModel(self._lv_model)
        self.ui.images_lv.setItemDelegate(delegate)

        # ── 连接请求信号 → 外部 I/O（同步查库，回调回填） ──
        self._lv_model.CountRequested.connect(
            lambda cond: self._lv_model.set_total_count(db.queryCount(cond))
        )
        self._lv_model.DataBlockRequested.connect(
            lambda off, lim, cond: self._lv_model.append_data(
                [ImageInfo.from_dict(row) for row in db.queryImages(cond, off, lim)]
            )
        )
        self._lv_model.DeleteDataRequested.connect(
            lambda path: dataset_vm.model._delete_data([path])
        )

        # ── 连接 dataset_vm 信号 → Model 增删方法 ──
        dataset_vm.Add_Images_Signal.connect(self._lv_model.add_image)
        dataset_vm.Delete_Images_Signal.connect(self._lv_model.delete_image)

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """View 控件 → ViewModel，以及 ViewModel → View 更新。"""
        # ── View → VM ──
        self.ui.id_cbb.currentTextChanged.connect(self.vm.set_id_filter)
        self.ui.date_cbb.currentTextChanged.connect(self.vm.set_date_filter)
        self.ui.dataset_cbb.currentTextChanged.connect(self.vm.set_dataset_filter)
        self.ui.class_cbb.currentTextChanged.connect(self.vm.set_class_filter)
        self.ui.confusion_cbb.currentTextChanged.connect(self.vm.set_confusion_filter)
        self.ui.tags_cbb.currentTextChanged.connect(self.vm.set_tag_filter)
        self.ui.search_le.textChanged.connect(self.vm.set_search)

        self.ui.reset_pb.clicked.connect(self._on_reset)
        self.ui.refresh_pb.clicked.connect(self.vm.refresh)
        self.ui.date_pb.clicked.connect(self._on_pick_date)
        self.ui.select_all_pb.clicked.connect(self.ui.images_lv.selectAll)
        self.ui.batch_ops_pb.clicked.connect(self._on_batch_ops)

        # ── 数据集切换 → 重置批量操作选项 ──
        self.ui.dataset_cbb.currentTextChanged.connect(self._on_dataset_changed)

        # ── VM → View ──
        self.vm.filter_changed.connect(self._on_filter_changed)
        self.vm.total_count_changed.connect(self._on_total_changed)
        self.vm.class_options_changed.connect(self.set_class_options)
        self.vm.tag_options_changed.connect(self.set_tag_options)
        self.vm.confusion_options_changed.connect(self.set_confusion_options)
        self.vm.ops_options_changed.connect(self.set_ops_options)
        if hasattr(self.vm, 'Tip_Signal'):
            self.vm.Tip_Signal.connect(self._on_tip)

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

    # ═══════════════════════════════════════════════════════
    # 获取选中图像
    # ═══════════════════════════════════════════════════════

    def get_selected_images(self) -> list[ImageInfo]:
        """获取当前选中的图像信息列表。"""
        if self._lv_model is None:
            return []
        indexes = self.ui.images_lv.selectedIndexes()
        if len(indexes) == self._lv_model.rowCount():
            # 全选状态 —— 直接查库（避免遍历所有 index）
            data = self.vm.model.db.query_images(
                self._lv_model.filter_conditions, 0, self._lv_model.total_count,
            )
            return [ImageInfo.from_dict(row) for row in data]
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
        self.ui.date_cbb.setCurrentText("所有日期")
        self.ui.dataset_cbb.setCurrentText("总样本集")
        self.ui.class_cbb.setCurrentText("all")
        self.ui.confusion_cbb.setCurrentText("all")
        self.ui.tags_cbb.setCurrentText("")
        self.ui.search_le.setText("")
        self.vm.reset_filters()

    def _on_dataset_changed(self, dataset: str) -> None:
        """数据集切换时更新批量操作可用选项。"""
        if dataset == "训练集":
            ops = ["删除", "转验证集", "转未标注集", "设置标签"]
        elif dataset == "验证集":
            ops = ["删除", "转训练集", "转未标注集", "设置标签"]
        elif dataset in ("未标注集",):
            ops = ["删除", "转训练集", "转验证集", "设置标签"]
        else:
            ops = ["删除", "转训练集", "转验证集", "转未标注集", "设置标签"]
        self.set_ops_options(ops)

    def _on_batch_ops(self) -> None:
        """批量操作按钮点击 —— 收集选中图像并委托 VM。"""
        ops = self.ui.ops_cbb.currentText()
        img_infos = self.get_selected_images()
        if not img_infos:
            return
        self.vm.batch_operation(ops, img_infos)

    def _on_pick_date(self) -> None:
        """弹出日期选择对话框，结果传给 VM。"""
        try:
            from APP.Make.siftdateM import SiftDate
            ok, date = SiftDate(self._widget).exec()
            if ok:
                if self.ui.date_cbb.findText(date) == -1:
                    self.ui.date_cbb.addItem(date)
                self.ui.date_cbb.setCurrentText(date)
        except ImportError:
            AppLogger.warning("SiftDate 对话框不可用")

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
        to_train_a.triggered.connect(lambda: self.vm.batch_operation("转训练集", img_infos))

        to_val_a = QAction(text="转验证集", parent=menu)
        to_val_a.setToolTip("数据转移至验证集")
        to_val_a.triggered.connect(lambda: self.vm.batch_operation("转验证集", img_infos))

        to_no_label_a = QAction(text="转未标注", parent=menu)
        to_no_label_a.setToolTip("转未标注")
        to_no_label_a.triggered.connect(lambda: self.vm.batch_operation("转未标注集", img_infos))

        set_tag_a = QAction(text="设置标签", parent=menu)
        set_tag_a.setToolTip("给图像贴上标签")
        set_tag_a.triggered.connect(lambda: self.vm.batch_operation("设置标签", img_infos))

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

    def _on_selection_changed(self) -> None:
        """选中图像变更 → 发射信号。"""
        indexes = self.ui.images_lv.selectedIndexes()
        if indexes and self._lv_model:
            idx = indexes[0]
            info = idx.data(Qt.ItemDataRole.UserRole)
            if info:
                self.selection_changed.emit(info)

    # ═══════════════════════════════════════════════════════
    # 私有槽 —— ViewModel 通知
    # ═══════════════════════════════════════════════════════

    def _on_filter_changed(self, results: list) -> None:
        """筛选结果变更 → 更新状态标签。"""
        count = len(results) if results else 0
        self.ui.status_l.setText(f"共 {count} 张图像")

    def _on_total_changed(self, total: int) -> None:
        """总数变更 → 更新总数标签。"""
        self.ui.total_count_l.setText(str(total))

    def _on_tip(self, msg: str) -> None:
        """提示信息 → 更新状态标签。"""
        self.ui.status_l.setText(msg)
