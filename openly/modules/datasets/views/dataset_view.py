"""数据集图像筛选主视图 —— Designer-backed。

上方紧凑筛选工具栏 + 可折叠详细筛选区 + 下方 QListView（IconMode 缩略图网格）。
MVVM 原则：View 纯 UI，不处理业务逻辑，通过信号委托给 ViewModel。
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QModelIndex, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QWidget, QListView, QAbstractItemView, QMenu, QDialogButtonBox, QStyle,
    QFileDialog, QApplication,
)

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views import datasetQT_ui
from openly.modules.datasets.viewmodels.image_list_vm import ImageListModel
from openly.modules.datasets.views.image_list_delegate import ImageListDelegate
from openly.ui.framework.dialogs import InputDialog, MessageDialog, WaitDialog

# 等待窗延迟显示阈值（毫秒）。短于此时长的操作不弹窗，避免闪烁。
WAIT_DIALOG_DELAY_MS = 200

# 数据集 / 标注状态下拉的业务键（中文），与 UI 显示文案分离。
_DATASET_KEYS = ("总样本集", "训练集", "验证集", "非训练集")
_ANNOTATED_KEYS = ("all", "已标注", "未标注")


class DatasetView(QObject):
    """数据集图像筛选主视图。

    上方紧凑筛选工具栏 + 可折叠详细筛选区 + 下方缩略图网格。

    Args:
        view_model: DatasetViewModel 实例。
        parent: 父级 QObject。
    """

    def __init__(self, view_model : DatasetViewModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.vm = view_model
        self._wait_dialog: WaitDialog | None = None
        # 等待窗延迟显示：200ms 内完成的操作不弹窗，避免闪一下
        self._pending_message: str | None = None
        self._pending_timer = QTimer()
        self._pending_timer.setSingleShot(True)
        self._pending_timer.setInterval(WAIT_DIALOG_DELAY_MS)
        self._pending_timer.timeout.connect(self._show_wait_dialog)
        self._metric_totals = (0, 0, 0)

        # ── 创建根 widget 并加载 Designer UI ──
        self._widget = QWidget()
        self.ui = datasetQT_ui.Ui_Dataset()
        self.ui.setupUi(self._widget)

        # ── 配置 QListView ──
        self._setup_list_view()

        # 监听根 widget 尺寸变化，确保布局完成后同步 item 高度
        self._widget.installEventFilter(self)

        # ── 创建图像列表 Model / Delegate ──
        self._lv_model = ImageListModel(self.ui.images_lv)
        self._delegate = ImageListDelegate(self.ui.images_lv)
        self.ui.images_lv.setModel(self._lv_model)
        self.ui.images_lv.setItemDelegate(self._delegate)

        # selectionChanged 必须在 setModel 之后连接，否则 selectionModel() 为 None
        self.ui.images_lv.selectionModel().selectionChanged.connect(
            self._on_selection_changed
        )

        # ── ImageListModel 请求信号 → ViewModel 槽 → 回填信号 → ImageListModel ──
        self._lv_model.CountRequested.connect(self.vm.on_count_requested)
        self.vm.total_count_ready.connect(self._lv_model.set_total_count)
        self._lv_model.DataBlockRequested.connect(self.vm.on_data_block_requested)
        self.vm.data_block_ready.connect(self._lv_model.append_data)

        # ── VM 数据变更 → Model 精准更新 ──
        self.vm.data_mutated.connect(self._lv_model.handle_mutation)

        # ── Model 信号 → View 选中行 ──
        self._lv_model.Reselect_Image_Signal.connect(
            lambda idx: self.ui.images_lv.setCurrentIndex(self._lv_model.index(idx, 0))
            if idx >= 0 else None
        )

        # ── 初始化静态下拉框 ──
        self._init_metric_cbb()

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
        lv.setSpacing(5)
        lv.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        lv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        lv.customContextMenuRequested.connect(self._on_context_menu)
        lv.viewport().installEventFilter(self)  # 拦截滚轮事件，优先水平滚动
        lv.installEventFilter(self)             # 监听自身尺寸变化 → 同步 item 高度

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """拦截滚轮事件 → 水平滚动；拦截 resize 事件 → 自适应缩略图高度。

        空白区域左键点击 → 就近选中图像，避免清空选区导致 annotation 变空白。
        """
        # ── 根 widget 尺寸变化 → 同步 item 高度 ──
        if event.type() == QEvent.Type.Resize and watched is self._widget:
            self._sync_item_height()
            return False
        # ── images_lv 自身尺寸变化 → 同步 item 高度 ──
        if event.type() == QEvent.Type.Resize and watched is self.ui.images_lv:
            self._sync_item_height()
            return False
        if event.type() == QEvent.Type.Resize and watched is self.ui.images_lv.viewport():
            self._sync_item_height()
            return False  # 不吞 resize 事件，让 Qt 布局继续处理
        if event.type() == QEvent.Type.Wheel and watched is self.ui.images_lv.viewport():
            hbar = self.ui.images_lv.horizontalScrollBar()
            if hbar:
                delta = event.angleDelta().y()
                hbar.setValue(hbar.value() - delta)
            return True  # 吞掉原始事件，防止垂直滚动
        # ── 空白区域左键 → 就近选中，阻止 Qt 清空选区 ──
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and watched is self.ui.images_lv.viewport()
            and event.button() == Qt.MouseButton.LeftButton
        ):
            pos = event.position().toPoint()
            if not self.ui.images_lv.indexAt(pos).isValid():
                nearest = self._nearest_index_at(pos)
                if nearest.isValid():
                    self.ui.images_lv.setCurrentIndex(nearest)
                return True  # 吞掉，避免 ExtendedSelection 在空白处清空选区
        return super().eventFilter(watched, event)

    def _nearest_index_at(self, pos: QPoint) -> QModelIndex:
        """在空白点击位置附近查找最近的列表项索引。

        IconMode 单行水平布局：先沿视口中线左右探测（覆盖 spacing 间隙），
        再回退到可视范围内按中心点距离取最近项。

        Args:
            pos: 相对 viewport 的点击坐标。

        Returns:
            最近项的 QModelIndex；列表为空时返回无效索引。
        """
        lv = self.ui.images_lv
        model = self._lv_model
        n = model.rowCount()
        if n == 0:
            return QModelIndex()

        mid_y = max(0, lv.viewport().height() // 2)
        hit = lv.indexAt(QPoint(pos.x(), mid_y))
        if hit.isValid():
            return hit

        # 向左右扩展探测，覆盖项间隙与两端空白
        step = 8
        max_dx = max(lv.viewport().width(), 200)
        for dx in range(step, max_dx + 1, step):
            for x in (pos.x() - dx, pos.x() + dx):
                idx = lv.indexAt(QPoint(x, mid_y))
                if idx.isValid():
                    return idx

        # 回退：在可视行范围内按欧氏距离取最近
        first = lv.indexAt(QPoint(0, mid_y))
        last = lv.indexAt(QPoint(max(0, lv.viewport().width() - 1), mid_y))
        start = first.row() if first.isValid() else 0
        end = last.row() if last.isValid() else n - 1
        if start > end:
            start, end = 0, n - 1

        best = QModelIndex()
        best_d2: float | None = None
        for row in range(start, end + 1):
            idx = model.index(row, 0)
            rect = lv.visualRect(idx)
            if rect.isEmpty():
                continue
            c = rect.center()
            d2 = float((c.x() - pos.x()) ** 2 + (c.y() - pos.y()) ** 2)
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = idx
        return best

    def _sync_item_height(self) -> None:
        """将列表项高度同步为 images_lv 视口高度（扣除水平滚动条）。

        由于 images_lv 策略为 ScrollBarAlwaysOn，滚动条始终占据空间，
        不依赖 isVisible() 判断，直接用系统 style 获取滚动条标准高度，
        避免初次加载时 viewport 布局尚未完成导致 isVisible() 为 False。
        """
        lv = self.ui.images_lv
        vp = lv.viewport()
        if not vp:
            return
        h = vp.height()
        hbar = lv.horizontalScrollBar()
        if hbar:
            bar_h = lv.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
            h -= bar_h
        self._delegate.set_item_height(h)

    def _on_project_loaded(self) -> None:
        """VM 项目初始化完成 → 加载图像列表。"""
        self._lv_model.refresh_data()
        self._sync_item_height()

    def _on_experiment_loaded(self) -> None:
        """VM 实验设置完成 → 重置指标筛选。

        列表与预测标注由随后的异步 ``_apply_filters`` / 数据块加载重建，
        避免在主线程同步 enrich 全量图像导致卡顿。
        """
        self.ui.metric_cbb.setCurrentText("all")

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """View 控件 → ViewModel，以及 ViewModel → View 更新。"""
        # ── View → VM ──
        #self.ui.id_cbb.currentTextChanged.connect(self.vm.set_id_filter)
        self.ui.date_cbb.currentTextChanged.connect(self.vm.set_date_filter)
        self.ui.dataset_cbb.currentTextChanged.connect(self._on_dataset_changed)
        self.ui.class_cbb.currentTextChanged.connect(self.vm.set_class_filter)
        self.ui.metric_cbb.currentTextChanged.connect(self.vm.set_metric_filter)
        self.ui.pred_cls_cbb.currentTextChanged.connect(self.vm.set_pred_cls_filter)
        self.ui.annotated_cbb.currentTextChanged.connect(self._on_annotated_changed)
        self.ui.tags_cbb.currentTextChanged.connect(self.vm.set_tag_filter)
        self.ui.search_le.textChanged.connect(self.vm.set_search)
        self.ui.toggle_filter_pb.toggled.connect(self._on_toggle_filter)

        self.ui.Current_index_le.returnPressed.connect(self._on_index_jump)

        self.ui.reset_pb.clicked.connect(self._on_reset)
        self.ui.refresh_pb.clicked.connect(self.vm.refresh)
        self.ui.del_all_pb.clicked.connect(lambda: self._on_all_ops("删除"))
        self.ui.to_train_all_pb.clicked.connect(lambda: self._on_all_ops("转训练集"))
        self.ui.to_val_all_pb.clicked.connect(lambda: self._on_all_ops("转验证集"))
        self.ui.to_not_train_all_pb.clicked.connect(lambda: self._on_all_ops("转非训练集"))

        # ── VM → View ──
        self.vm.total_count_changed.connect(self._on_total_changed)
        self.vm.classes_changed.connect(self._on_classes_changed)
        self.vm.project_loaded.connect(self._on_project_loaded)
        self.vm.experiment_loaded.connect(self._on_experiment_loaded)
        self.vm.import_dates_changed.connect(self.set_date_options)
        self.vm.filter_conditions_changed.connect(self._lv_model.apply_filter)
        self.vm.metric_totals_changed.connect(self._on_metric_totals_changed)

        # ── 预测完成 → 若当前选中图像在更新列表中则重新选中 ──
        self.vm.reselect_requested.connect(self._reselect_image)

        # ── 耗时操作 → 置顶等待窗 ──
        self.vm.busy_started.connect(self._on_busy_started)
        self.vm.busy_progress.connect(self._on_busy_progress)
        self.vm.busy_mode_changed.connect(self._on_busy_mode_changed)
        self.vm.busy_finished.connect(self._on_busy_finished)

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

    def set_date_options(self, dates: list[str]) -> None:
        """用样本导入日期填充下拉框，并尽量保留当前选择。"""
        combo = self.ui.date_cbb
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("all")
        for day in dates:
            combo.addItem(day)
        if current and current != "all" and current in dates:
            combo.setCurrentText(current)
        else:
            combo.setCurrentText("all")
        chosen = combo.currentText()
        combo.blockSignals(False)
        if chosen != current:
            self.vm.set_date_filter(chosen)

    def _init_metric_cbb(self) -> None:
        """初始化 TP/FP/FN 指标筛选下拉框（静态选项，无需实验加载）。"""
        self.ui.metric_cbb.blockSignals(True)
        self.ui.metric_cbb.clear()
        self.ui.metric_cbb.addItems(["all", "TP>0", "FP>0", "FN>0"])
        self.ui.metric_cbb.blockSignals(False)

    def set_pred_cls_options(self, names: list[str]) -> None:
        """根据类别名称列表更新 pred_cls 下拉选项（与种类名称一致）。"""
        self.ui.pred_cls_cbb.blockSignals(True)
        current = self.ui.pred_cls_cbb.currentText()
        self.ui.pred_cls_cbb.clear()
        self.ui.pred_cls_cbb.addItem("all")
        for name in names:
            self.ui.pred_cls_cbb.addItem(name)
        if current:
            self.ui.pred_cls_cbb.setCurrentText(current)
        self.ui.pred_cls_cbb.blockSignals(False)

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
    # 图像导航（上下方向键 / 前后箭头）
    # ═══════════════════════════════════════════════════════

    def select_next_image(self) -> None:
        """选择下一张图像，并滚动到可见区域。"""
        lv = self.ui.images_lv
        model = self._lv_model
        current = lv.currentIndex()
        if not current.isValid():
            return
        next_row = current.row() + 1
        if next_row >= len(model.images):
            return
        lv.setCurrentIndex(model.index(next_row, 0))
        lv.scrollTo(model.index(next_row, 0), QListView.ScrollHint.EnsureVisible)

    def select_previous_image(self) -> None:
        """选择上一张图像，并滚动到可见区域。"""
        lv = self.ui.images_lv
        model = self._lv_model
        current = lv.currentIndex()
        if not current.isValid():
            return
        prev_row = current.row() - 1
        if prev_row < 0:
            return
        lv.setCurrentIndex(model.index(prev_row, 0))
        lv.scrollTo(model.index(prev_row, 0), QListView.ScrollHint.EnsureVisible)

    # ═══════════════════════════════════════════════════════
    # 私有槽 —— 用户操作
    # ═══════════════════════════════════════════════════════

    def _on_toggle_filter(self, checked: bool) -> None:
        """切换详细筛选面板的显示/隐藏。"""
        self.ui.filter_body_f.setVisible(checked)
        self.ui.toggle_filter_pb.setText("▾" if checked else "▸")

    def _dataset_key(self) -> str:
        """当前数据集下拉对应的中文业务键。"""
        idx = self.ui.dataset_cbb.currentIndex()
        if 0 <= idx < len(_DATASET_KEYS):
            return _DATASET_KEYS[idx]
        return "总样本集"

    def _annotated_key(self) -> str:
        """当前标注状态下拉对应的业务键。"""
        idx = self.ui.annotated_cbb.currentIndex()
        if 0 <= idx < len(_ANNOTATED_KEYS):
            return _ANNOTATED_KEYS[idx]
        return "all"

    def _tr_ops(self, ops: str) -> str:
        """批量操作名用于弹窗显示（业务键仍为中文）。"""
        return {
            "删除": self.tr("删除"),
            "转训练集": self.tr("转训练集"),
            "转验证集": self.tr("转验证集"),
            "转非训练集": self.tr("转非训练集"),
            "设置标签": self.tr("设置标签"),
        }.get(ops, ops)

    def _on_reset(self) -> None:
        """重置所有筛选条件并清空控件。"""
        self.ui.date_cbb.setCurrentText("all")
        self.ui.dataset_cbb.setCurrentIndex(0)  # 总样本集
        self.ui.class_cbb.setCurrentText("all")
        self.ui.metric_cbb.setCurrentText("all")
        self.ui.pred_cls_cbb.setCurrentText("all")
        self.ui.annotated_cbb.setCurrentIndex(0)  # all
        self.ui.tags_cbb.setCurrentText("")
        self.ui.search_le.setText("")
        self.vm.reset_filters()

    def _on_dataset_changed(self, _ds: str) -> None:
        """数据集下拉切换 → 通知 VM（传中文业务键）。"""
        self.vm.set_dataset_filter(self._dataset_key())

    def _on_annotated_changed(self, _text: str) -> None:
        """标注状态下拉切换 → 通知 VM（传中文业务键）。"""
        self.vm.set_annotated_filter(self._annotated_key())

    def _on_all_ops(self, ops: str) -> None:
        """对当前筛选的**全部**图像执行批量操作（需确认）。"""
        total = self._lv_model.total_count
        if total <= 0:
            return
        ops_label = self._tr_ops(ops)
        result = MessageDialog.question(
            self._widget,
            self.tr("确认%1").replace("%1", ops_label),
            self.tr("确定要对当前筛选的全部 %1 张图像执行【%2】吗？")
            .replace("%1", str(total))
            .replace("%2", ops_label),
        )
        if result == QDialogButtonBox.StandardButton.Yes:
            self.vm.batch_operation_all(ops)

    def _on_context_menu(self, pos) -> None:
        """右键菜单 —— 上下文批量操作。"""
        img_infos = self.get_selected_images()
        if not img_infos:
            return

        dataset = self._dataset_key()

        menu = QMenu(self._widget)
        menu.setObjectName("right_menu")

        delete_a = QAction(text=self.tr("删除"), parent=menu)
        delete_a.setToolTip(self.tr("删除样本"))
        delete_a.triggered.connect(lambda: self.vm.batch_operation("删除", img_infos))

        to_train_a = QAction(text=self.tr("转训练集"), parent=menu)
        to_train_a.setToolTip(self.tr("数据转移至训练集"))
        to_train_a.triggered.connect(lambda: self._modify_and_reselect("转训练集", img_infos))

        to_val_a = QAction(text=self.tr("转验证集"), parent=menu)
        to_val_a.setToolTip(self.tr("数据转移至验证集"))
        to_val_a.triggered.connect(lambda: self._modify_and_reselect("转验证集", img_infos))

        to_not_train_a = QAction(text=self.tr("转非训练"), parent=menu)
        to_not_train_a.setToolTip(self.tr("转非训练"))
        to_not_train_a.triggered.connect(lambda: self._modify_and_reselect("转非训练集", img_infos))

        set_tag_a = QAction(text=self.tr("设置标签"), parent=menu)
        set_tag_a.setToolTip(self.tr("给图像贴上标签"))
        set_tag_a.triggered.connect(lambda: self._on_set_tags(img_infos))

        export_a = QAction(text=self.tr("导出原图"), parent=menu)
        export_a.setToolTip(self.tr("导出所选图像的原图"))
        export_a.triggered.connect(lambda: self._on_export_images(img_infos))

        menu.addAction(delete_a)
        if dataset == "训练集":
            menu.addActions([to_val_a, to_not_train_a, set_tag_a, export_a])
        elif dataset == "验证集":
            menu.addActions([to_train_a, to_not_train_a, set_tag_a, export_a])
        elif dataset == "非训练集":
            menu.addActions([to_train_a, to_val_a, set_tag_a, export_a])
        elif dataset == "总样本集":
            menu.addActions([to_train_a, to_val_a, to_not_train_a, set_tag_a, export_a])

        menu.exec_(self.ui.images_lv.mapToGlobal(pos))

    def _reselect_image(self) -> None:
        """在列表中定位当前选中图像并重新选中。"""
        filename = self.vm.selected_filename
        for i, item in enumerate(self._lv_model.images):
            if item.filename == filename:
                self.ui.images_lv.setCurrentIndex(
                    self._lv_model.index(i, 0))
                break

    def _modify_and_reselect(self, op_name: str, img_infos: list[ImageInfo]) -> None:
        """修改操作后重新选中当前图像（异步，通过回调实现）。"""
        self.vm.batch_operation(op_name, img_infos, on_completed=self._reselect_image)

    def _on_set_tags(self, img_infos: list[ImageInfo]) -> None:
        """弹出标签输入框，设置标签后执行批量操作。"""
        tag, ok = InputDialog.get_text(
            self._widget,
            self.tr("设置标签"),
            self.tr("请输入标签名称（留空表示清除标签）："),
        )
        if not ok:
            return
        tag = tag.strip()
        # 更新 img_infos 的 tags 字段
        for info in img_infos:
            info.tags = tag
        self.vm.batch_operation("设置标签", img_infos, on_completed=self._reselect_image)

    def _on_export_images(self, img_infos: list[ImageInfo]) -> None:
        """选择导出目录后委托 VM 拷贝原图。"""
        export_dir = QFileDialog.getExistingDirectory(
            self._widget, self.tr("选择导出目录"),
        )
        if export_dir:
            self.vm.export_images(img_infos, export_dir)

    def _on_selection_changed(self) -> None:
        """选中图像变更 → 记录文件名、更新序号并委托 VM 加载标注数据。

        选区为空且列表确实无数据（全部删除/筛选无结果）时才通知 VM 清空标注；
        空白点击导致的空选区由 eventFilter 就近重选，此处兜底不发空信号。
        """
        indexes = self.ui.images_lv.selectedIndexes()
        if indexes:
            idx = indexes[0]
            self.ui.Current_index_le.setText(str(idx.row() + 1))
            info = idx.data(Qt.ItemDataRole.UserRole)
            if info:
                self.vm.on_image_selected(info)
        elif self._lv_model.rowCount() == 0:
            self.vm.on_selection_cleared()

    def _on_index_jump(self) -> None:
        """序号输入框回车 → 逐步滚到最右端触发懒加载，直到目标就位。"""
        text = self.ui.Current_index_le.text().strip()
        if not text:
            return
        try:
            target = int(text) - 1  # 1-based → 0-based
        except ValueError:
            MessageDialog.warning(
                self._widget,
                self.tr("序号无效"),
                self.tr("「%1」不是有效的数字，请输入 1 到 %2 之间的序号。")
                .replace("%1", text)
                .replace("%2", str(self._lv_model.total_count)),
            )
            self.ui.Current_index_le.selectAll()
            self.ui.Current_index_le.setFocus()
            return
        if target < 0 or target >= self._lv_model.total_count:
            MessageDialog.warning(
                self._widget,
                self.tr("序号越界"),
                self.tr("序号 %1 超出范围，当前共 %2 张图像。")
                .replace("%1", text)
                .replace("%2", str(self._lv_model.total_count)),
            )
            self.ui.Current_index_le.selectAll()
            self.ui.Current_index_le.setFocus()
            return

        def _tick() -> None:
            if target < len(self._lv_model.images):
                model_idx = self._lv_model.index(target, 0)
                self.ui.images_lv.setCurrentIndex(model_idx)
                self.ui.images_lv.scrollTo(model_idx, QListView.ScrollHint.EnsureVisible)
                return
            hbar = self.ui.images_lv.horizontalScrollBar()
            if hbar:
                hbar.setValue(hbar.maximum())
            QTimer.singleShot(150, _tick)

        _tick()

    # ═══════════════════════════════════════════════════════
    # 私有槽 —— ViewModel 通知
    # ═══════════════════════════════════════════════════════

    def _on_total_changed(self, total: int) -> None:
        """筛选总数变更 → 更新状态标签和总数标签。"""
        self.ui.total_count_l.setText(str(total))

    def _on_metric_totals_changed(self, tp: int, fp: int, fn: int) -> None:
        """TP/FP/FN 总数变更 → 更新筛选栏标签。"""
        self._metric_totals = (tp, fp, fn)
        self.ui.tp_total_l.setText(f"TP:{tp}")
        self.ui.fp_total_l.setText(f"FP:{fp}")
        self.ui.fn_total_l.setText(f"FN:{fn}")

    def _on_classes_changed(self, names: list[str]) -> None:
        """种类变更 → 刷新种类下拉框 + pred_cls 下拉框并触发重新筛选。"""
        self._lv_model.class_names = names
        self.set_class_options(names)
        self.set_pred_cls_options(names)
        self.vm.set_class_filter(self.ui.class_cbb.currentText())

    def _on_busy_started(self, message: str) -> None:
        """耗时操作开始 → 延迟弹出置顶等待窗。

        200ms 内就完成的操作不弹窗，避免「闪一下」的干扰。
        """
        self._on_busy_finished()
        self._pending_message = message
        self._pending_timer.start()

    def _show_wait_dialog(self) -> None:
        """真正把等待窗显示出来（延迟到期或被后续信号提前唤醒）。"""
        self._pending_timer.stop()
        message = self._pending_message
        if message is None:
            return
        self._pending_message = None
        parent = QApplication.activeWindow()
        if parent is None:
            parent = self._widget.window()
        self._wait_dialog = WaitDialog.start(parent, self.tr("请稍候"), message)
        self._wait_dialog.cancel_requested.connect(self._on_wait_cancel)
        self._wait_dialog.abort_requested.connect(self._on_wait_abort)

    def _on_busy_mode_changed(self, simple: bool) -> None:
        """等待窗模式切换：准备阶段纯文本 ↔ 处理阶段带进度条。"""
        dialog = self._wait_dialog
        if dialog is not None:
            dialog.set_simple_mode(simple)
            return
        # 窗口还没弹（准备阶段 <200ms）：直接按目标模式弹出
        if self._pending_message is not None:
            self._show_wait_dialog()
            if self._wait_dialog is not None:
                self._wait_dialog.set_simple_mode(simple)

    def _on_busy_progress(self, done: int, total: int, detail: str) -> None:
        """耗时操作进度 → 刷新等待窗进度条。"""
        dialog = self._wait_dialog
        if dialog is None:
            # 窗口还没弹：说明已进入实际处理，立刻弹出并直接显示进度
            if self._pending_message is not None:
                self._show_wait_dialog()
                dialog = self._wait_dialog
                if dialog is not None and total > 0:
                    dialog.set_simple_mode(False)
            if dialog is None:
                return
        dialog.set_progress(done, total, detail)

    def _on_busy_finished(self) -> None:
        """耗时操作结束 → 关闭等待窗（或取消尚未弹出的延迟）。"""
        self._pending_timer.stop()
        self._pending_message = None
        dialog = self._wait_dialog
        if dialog is None:
            return
        self._wait_dialog = None
        for sig, slot in (
            (dialog.cancel_requested, self._on_wait_cancel),
            (dialog.abort_requested, self._on_wait_abort),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        dialog.finish()

    def _on_wait_cancel(self) -> None:
        """撤销按钮 → 先暂停写入，二次确认后回滚全部修改。"""
        dialog = self._wait_dialog
        self.vm.begin_cancel_confirm()
        parent = dialog if dialog is not None else self._widget
        result = MessageDialog.question(
            parent,
            self.tr("确认撤销"),
            self.tr("确定要撤销吗？本次已完成的所有修改都会被恢复。"),
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if result == QDialogButtonBox.StandardButton.Yes:
            self.vm.confirm_cancel()
            return
        self.vm.revoke_cancel()
        if dialog is not None:
            dialog.set_buttons_enabled(True)

    def _on_wait_abort(self) -> None:
        """中止按钮 → 二次确认后停止，已完成的部分保留。"""
        dialog = self._wait_dialog
        self.vm.begin_cancel_confirm()
        parent = dialog if dialog is not None else self._widget
        result = MessageDialog.question(
            parent,
            self.tr("确认中止"),
            self.tr("确定要中止吗？已处理的部分会保留，不再继续后续图像。"),
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if result == QDialogButtonBox.StandardButton.Yes:
            self.vm.confirm_abort()
            return
        self.vm.revoke_cancel()
        if dialog is not None:
            dialog.set_buttons_enabled(True)

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新 Designer 静态文案。"""
        # 避免 retranslateUi 改 combo 文案时触发筛选查询
        combos = (
            getattr(self.ui, "dataset_cbb", None),
            getattr(self.ui, "annotated_cbb", None),
        )
        for combo in combos:
            if combo is not None:
                combo.blockSignals(True)
        try:
            self.ui.retranslateUi(self._widget)
        finally:
            for combo in combos:
                if combo is not None:
                    combo.blockSignals(False)
        # retranslateUi 会把计数和筛选箭头写回设计器初值
        if self.ui.toggle_filter_pb.isChecked():
            self.ui.toggle_filter_pb.setText("▾")
        self.ui.total_count_l.setText(str(self._lv_model.total_count))
        tp, fp, fn = self._metric_totals
        self.ui.tp_total_l.setText(f"TP:{tp}")
        self.ui.fp_total_l.setText(f"FP:{fp}")
        self.ui.fn_total_l.setText(f"FN:{fn}")
        self.ui.images_lv.viewport().update()


