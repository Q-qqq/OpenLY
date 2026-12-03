"""主窗口 View —— Shell 层 VM 管理中心。

初始化时接收所有模块 VM 和 View，负责嵌入布局和跨模块信号连线。
VM 之间仅通过 Signal 交互，不进行直接方法调用。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import qasync
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QSplitter, QVBoxLayout, QWidget

from openly.share import LOGGER
from openly.ui.framework.base_window import MainWindow

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.annotation_vm import AnnotationViewModel
    from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
    from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
    from openly.modules.training.viewmodels.training_vm import TrainingViewModel
    from openly.shell.viewmodels.main_window_vm import MainWindowViewModel
    from openly.shell.viewmodels.menu_vm import MenuToolViewModel


class MainWindowView(MainWindow):
    """Shell 主窗口 View，管理所有模块 VM 和 View。

    构造时注入全部 VM，内部创建各模块 View 并嵌入布局。
    VM 之间仅通过 Signal 通信，不持有彼此引用。
    """

    def __init__(
        self,
        main_vm: MainWindowViewModel,
        annotation_vm: AnnotationViewModel,
        dataset_vm: DatasetViewModel,
        experiment_vm: ExperimentViewModel,
        training_vm: TrainingViewModel,
        menu_vm: MenuToolViewModel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("OpenLYMainWindow")

        # ── VM 引用 ──
        self._main_vm = main_vm
        self._annotation_vm = annotation_vm
        self._dataset_vm = dataset_vm
        self._experiment_vm = experiment_vm
        self._training_vm = training_vm
        self._menu_vm = menu_vm

        # 加载 workspaceQT.ui 设计
        from openly.shell.views.workspaceQT_ui import Ui_MainWindow

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 初始化 frameless 窗口（标题栏、min/max/close 按钮）
        self.init()

        # ── 隐藏全局进度条（训练面板已内置） ──
        self.ui.Train_progressbar.setVisible(False)

        # ── 创建模块 View 并嵌入布局 ──
        self._create_module_views()

        # 设置各 UI 块的初始大小
        self._init_splitter_sizes()

        # 跨模块信号连线
        self._wire_all()

        # 构建菜单栏（视图项在此创建，面板显隐接线须在其后）
        self.build_menubar()
        self._setup_view_panels()

    # ═══════════════════════════════════════════════════════
    # 模块 View 创建
    # ═══════════════════════════════════════════════════════

    def _create_module_views(self) -> None:
        """创建各模块 View 并嵌入主窗口布局。"""
        from openly.modules.annotation.views.annotation_panel import AnnotationPanel
        from openly.modules.datasets.views.dataset_view import DatasetView
        from openly.modules.experiments.views.experiment_view import ExperimentView
        from openly.modules.training.views.train_view import TrainView

        # ── 标注面板 ──
        self._annotation_panel = AnnotationPanel(self._annotation_vm)
        self._embed_annotation_panel(self._annotation_panel)

        # ── 数据集筛选面板 ──
        self._dataset_view = DatasetView(self._dataset_vm)
        self._embed_dataset_view(self._dataset_view.widget)

        # ── 实验列表 ──
        self._experiment_view = ExperimentView(self._experiment_vm)
        self._embed_experiment_view(self._experiment_view.widget)

        # ── 训练指标面板 ──
        self._training_view = TrainView(self._training_vm)
        self._embed_metrics_widget(self._training_view)

    def _init_splitter_sizes(self) -> None:
        """设置各 UI 块的初始分割比例。

        训练面板独占右侧全高，左侧区域垂直分为：实验+标注（上方）/ 图像筛选（下方）。
        水平方向：左侧区域 76% | 训练面板 24%。
        """
        total_w = self.width()
        total_h = self.height()

        # ── 水平分割：左侧区域 / 训练面板 ──
        left_w = int(total_w * 0.76)
        train_w = total_w - left_w
        self.ui.Main_hsplitter.setSizes([left_w, train_w])

        # ── 左侧垂直分割：实验+标注 / 图像筛选 ──
        top_h = int(total_h * 0.75)
        dataset_h = total_h - top_h
        self.ui.left_vsplitter.setSizes([top_h, dataset_h])

        # ── 顶部水平分割：实验面板 / 标注画布 ──
        experiment_w = int(left_w * 0.24)
        annotation_w = left_w - experiment_w
        self.ui.top_hsplitter.setSizes([experiment_w, annotation_w])

    # ═══════════════════════════════════════════════════════
    # 属性访问（供 application.py 使用）
    # ═══════════════════════════════════════════════════════

    @property
    def main_vm(self):
        """主窗口 ViewModel。"""
        return self._main_vm

    # ═══════════════════════════════════════════════════════
    # 信号连线（集中管理所有跨模块通信）
    # ═══════════════════════════════════════════════════════

    def _wire_all(self) -> None:
        """集中连接所有跨模块信号。VM 之间仅通过 Signal 交互。"""
        mvm = self._main_vm
        dvm = self._dataset_vm
        dv = self._dataset_view
        evm = self._experiment_vm
        mnu = self._menu_vm
        ap = self._annotation_panel
        avm = self._annotation_vm

        # ── 主 VM 项目打开 → 子 VM 按序初始化 ──
        mvm.project_opened.connect(self._on_project_opened)

        # ── 主 VM 项目打开 → View 标题更新 ──
        mvm.project_opened.connect(
            lambda s: self.setTitle(f"OpenLY - {Path(s.name).name}")
        )

        # ── 菜单 → 项目操作 ──
        mnu.show_start_requested.connect(self.show_start_dialog)
        mnu.exit_requested.connect(self.close)

        # ── 菜单 → 主题切换 ──
        mnu.style_changed.connect(mvm.on_style_changed)

        # ── 菜单 → 语言切换 ──
        mnu.language_changed.connect(mvm.on_language_changed)
        mvm.language_changed.connect(self._on_language_changed)

        # ── 菜单 → 视图面板显隐 ──
        mnu.view_panel_toggled.connect(self._on_view_panel_toggled)

        # ── 菜单 → 数据集操作 ──
        mnu.add_not_train_requested.connect(dvm.add_images)
        mnu.load_dataset_requested.connect(self._show_load_dataset_dialog)
        mnu.export_dataset_requested.connect(self._show_export_dataset_dialog)
        mnu.manage_classes_requested.connect(self._show_class_manager_dialog)

        # ── 实验切换 → 重新加载实验 ──
        evm.experiment_selected.connect(self._on_experiment_changed)

        # ── 训练等级变更 → 实验设置持久化 ──
        self._training_vm.level_changed.connect(self._on_training_level_changed)

        # ── 训练/验证/预测/导出占用中 → 锁定实验切换（PATHES 全局路径）──
        self._training_vm.busy_changed.connect(evm.set_ops_locked)

        # ── 类别变更 → 标注刷新 ──
        dvm.classes_changed.connect(avm.on_classes_changed)

        # ── 图像选中 → 标注面板加载 ──
        dvm.selection_changed.connect(avm.on_image_selected)

        # ── 图像列表清空 → 标注会话清空 ──
        dvm.selection_cleared.connect(avm.on_selection_cleared)

        # ── 标注变更 → 保存标签 ──
        avm.label_changed.connect(dvm.save_label)

        # ── 标注面板方向键 → 数据集图像切换 ──
        ap.next_image_requested.connect(dv.select_next_image)
        ap.last_image_requested.connect(dv.select_previous_image)

        # ── 训练/验证 per-image TP/FP/FN → 数据集 DB ──
        self._training_vm.image_metrics_updated.connect(
            self._dataset_vm.on_image_metrics_updated
        )

        # ── 预测完成 → 数据集更新预测标签及 pred_cls ──
        self._training_vm.predicted_images_updated.connect(
            self._dataset_vm.on_predicted_images_updated
        )

    # ═══════════════════════════════════════════════════════
    # 项目打开编排（子 VM 按序初始化）
    # ═══════════════════════════════════════════════════════

    def _on_project_opened(self, proj_settings) -> None:
        """项目打开后按序初始化各子模块。

        初始化顺序：数据集 → 标注面板 → 训练引擎 → 实验列表。

        Args:
            proj_settings: 已加载的项目设置。
        """
        task = str(proj_settings.task)

        # 1. 初始化数据集（数据库 + 刷新）
        self._dataset_vm.on_project_loaded(task)
        self._dataset_vm.refresh()

        # 2. 初始化标注面板（VM 内部清空 + 创建工具，通过 Signal 驱动 View）
        self._annotation_vm.on_project_loaded(task)

        # 3. 初始化训练引擎
        self._training_vm.on_project_loaded(task)

        # 4. 初始化实验列表
        self._experiment_vm.on_project_loaded(proj_settings.name, task)

    # ═══════════════════════════════════════════════════════
    # 实验切换
    # ═══════════════════════════════════════════════════════

    @qasync.asyncSlot(object)
    async def _on_experiment_changed(self, exp_settings) -> None:
        """实验切换后异步重载数据集与训练历史，结束后解除切换锁。

        Args:
            exp_settings: 新选中的实验设置对象。
        """
        try:
            await asyncio.gather(
                self._dataset_vm.on_experiment_loaded(),
                self._training_vm.on_experiment_loaded(level=exp_settings.level),
            )
        except Exception:
            LOGGER.exception(
                f"实验切换后异步重载失败 name={getattr(exp_settings, 'name', '')}"
            )
        finally:
            self._experiment_vm.end_switch()

    def _on_training_level_changed(self, level: str) -> None:
        """训练参数对话框中等级变化 → 更新实验设置并持久化到 YAML。

        Args:
            level: 新的经验等级（初学/熟练/专业）。
        """
        self._experiment_vm.exp_settings.level = level
        self._experiment_vm.save_exp_settings()

    # ═══════════════════════════════════════════════════════
    # 菜单栏
    # ═══════════════════════════════════════════════════════

    def build_menubar(self) -> None:
        """构建菜单栏 widget 并插入标题栏布局。"""
        head_layout = self.ui.Head_layout
        self._menu_vm.build_menubar(head_layout)

    def _on_language_changed(self, _language: str) -> None:
        """语言切换后刷新菜单与各模块面板动态文案。"""
        self.retranslate()

    def retranslate(self) -> None:
        """刷新主窗口上由代码维护的文案。"""
        super().retranslate()
        self._menu_vm.retranslate()
        ui = self.ui
        ui.Panel_experiments_close_pb.setToolTip(self.tr("关闭实验面板"))
        ui.Train_close_pb.setToolTip(self.tr("关闭训练面板"))
        for panel in (
            getattr(self, "_annotation_panel", None),
            getattr(self, "_dataset_view", None),
            getattr(self, "_experiment_view", None),
            getattr(self, "_training_view", None),
        ):
            if panel is not None and hasattr(panel, "retranslate"):
                panel.retranslate()

    # ═══════════════════════════════════════════════════════
    # 视图面板显隐
    # ═══════════════════════════════════════════════════════

    def _setup_view_panels(self) -> None:
        """记住分割条初始宽度，并接上实验/训练面板的关闭按钮。"""
        ui = self.ui
        menu = self._menu_vm
        self._splitter_panels = {
            "experiment": (ui.Panel_expriments_f, ui.top_hsplitter, menu.open_experiment_a),
            "train": (ui.train_container_f, ui.Main_hsplitter, menu.open_train_a),
            "sift": (ui.Dataset_f, ui.left_vsplitter, menu.open_sift_images_a),
        }
        self._panel_sizes: dict[str, int] = {}
        for key, (widget, splitter, _action) in self._splitter_panels.items():
            index = splitter.indexOf(widget)
            sizes = splitter.sizes()
            saved = sizes[index] if 0 <= index < len(sizes) else 0
            self._panel_sizes[key] = saved if saved > 40 else 240

        for btn, tip in (
            (ui.Panel_experiments_close_pb, self.tr("关闭实验面板")),
            (ui.Train_close_pb, self.tr("关闭训练面板")),
        ):
            btn.setFlat(True)
            btn.setAutoDefault(False)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(tip)

        ui.Panel_experiments_close_pb.clicked.connect(
            lambda: self._set_splitter_panel("experiment", False)
        )
        ui.Train_close_pb.clicked.connect(
            lambda: self._set_splitter_panel("train", False)
        )

    def _on_view_panel_toggled(self, key: str, visible: bool) -> None:
        """视图菜单勾选变化 → 显示或隐藏对应面板。

        Args:
            key: experiment / train / sift。
            visible: True 显示，False 隐藏。
        """
        self._set_splitter_panel(key, visible)

    def _set_splitter_panel(self, key: str, visible: bool) -> None:
        """显示或隐藏分割条中的一块面板，并同步菜单勾选。

        隐藏前记下宽度。QSplitter 重新显示子控件时不会恢复原宽度，
        这里按记下的宽度从相邻面板匀出空间。

        用 ``isHidden`` 判断显式隐藏。窗口尚未 show 时 ``isVisible`` 也为 False，
        不能用来区分「被关掉」和「还没显示」。

        Args:
            key: experiment / train / sift。
            visible: True 显示，False 隐藏。
        """
        widget, splitter, action = self._splitter_panels[key]
        self._sync_check(action, visible)
        if (not widget.isHidden()) == visible:
            return

        index = splitter.indexOf(widget)
        if index < 0:
            return

        if not visible:
            sizes = splitter.sizes()
            if index < len(sizes) and sizes[index] > 40:
                self._panel_sizes[key] = sizes[index]
            widget.setVisible(False)
            return

        widget.setVisible(True)
        self._restore_splitter_size(
            splitter, index, self._panel_sizes.get(key, 240),
        )

    def _restore_splitter_size(self, splitter: QSplitter, index: int, target: int) -> None:
        """把分割条子控件恢复到目标宽度，空间从当前最宽的相邻块匀出。"""
        sizes = list(splitter.sizes())
        if index < 0 or index >= len(sizes):
            return
        target = max(int(target), 120)
        current = sizes[index]
        if current >= target:
            return
        donors = [i for i in range(len(sizes)) if i != index]
        if not donors:
            sizes[index] = target
            splitter.setSizes(sizes)
            return
        donor = max(donors, key=lambda i: sizes[i])
        floor = 80
        available = max(0, sizes[donor] - floor)
        give = min(target - current, available) if available else min(target, sizes[donor])
        if give <= 0:
            give = max(target - current, 0)
        sizes[donor] = max(0, sizes[donor] - give)
        sizes[index] = current + give
        splitter.setSizes(sizes)

    @staticmethod
    def _sync_check(action, checked: bool) -> None:
        """同步菜单勾选，不重复触发 triggered。"""
        if action.isChecked() == checked:
            return
        action.blockSignals(True)
        action.setChecked(checked)
        action.blockSignals(False)

    # ═══════════════════════════════════════════════════════
    # 启动对话框
    # ═══════════════════════════════════════════════════════

    def show_start_dialog(self, quit_on_reject: bool = False) -> None:
        """显示项目启动对话框。

        Args:
            quit_on_reject: 取消时是否退出应用。启动时应为 True，
                菜单触发时（已打开项目）应为 False，此时仅关闭对话框。
        """
        if not self._main_vm.manage_projects(self) and quit_on_reject:
            self.close()

    # ═══════════════════════════════════════════════════════
    # 数据集对话框
    # ═══════════════════════════════════════════════════════

    def _show_load_dataset_dialog(self) -> None:
        """打开加载数据集弹窗。"""
        from openly.modules.datasets.views.load_dataset_view import LoadDatasetView

        dialog = LoadDatasetView(self._dataset_vm, self)
        dialog.exec()

    def _show_export_dataset_dialog(self) -> None:
        """打开导出数据集弹窗。"""
        from openly.modules.datasets.views.export_dataset_view import ExportDatasetView

        dialog = ExportDatasetView(self._dataset_vm, self)
        dialog.exec()

    def _show_class_manager_dialog(self) -> None:
        """打开种类管理弹窗。"""
        from openly.modules.datasets.views.class_manager_view import ClassManagerView

        dialog = ClassManagerView(self._dataset_vm, self)
        dialog.exec()

    # ═══════════════════════════════════════════════════════
    # 嵌入式面板（内部使用）
    # ═══════════════════════════════════════════════════════

    def _embed_annotation_panel(self, widget: QWidget) -> None:
        """将标注面板插入 Annotation_f 容器。"""
        annotation_frame = self.ui.Annotation_f
        layout = annotation_frame.layout()
        if layout is None:
            layout = QGridLayout(annotation_frame)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)

    def _embed_experiment_view(self, widget: QWidget) -> None:
        """将实验列表插入 Experiment_f 容器。"""
        experiment_frame = self.ui.Experiment_f
        layout = experiment_frame.layout()
        if layout is None:
            layout = QVBoxLayout(experiment_frame)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)

    def _embed_dataset_view(self, widget: QWidget) -> None:
        """将筛选面板插入 Dataset_f 容器。"""
        self.ui.Sift_f_layout.addWidget(widget)

    def _embed_metrics_widget(self, widget: QWidget) -> None:
        """将指标面板插入 Train_content_f 容器。"""
        container = self.ui.Train_content_f
        layout = container.layout()
        if layout is None:
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
        layout.addWidget(widget)

    # ═══════════════════════════════════════════════════════
    # 标题栏
    # ═══════════════════════════════════════════════════════

    def setTitle(self, title: str) -> None:
        """设置标题栏文本，并记住它，避免语言事件把它写回设计器占位符。"""
        self.set_title(title)
