"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、DI 容器、加载 QSS、显示主窗口。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from openly.core.constants import ROOT, __version__
from openly.shell._container import AppContainer
from openly.shell.main_window_vm import MainWindowViewModel
from openly.ui.commons.qss_loader import load_qss_style_sheet
from openly.ui.framework.base_window import MainWindow


class OpenLYApplication:
    """OpenLY 应用引导器。

    用法::

        app = QApplication(sys.argv)
        openly = OpenLYApplication()
        openly.initialize()
        openly.show()
        sys.exit(app.exec())
    """

    def __init__(self) -> None:
        self.container = AppContainer()
        self._main_window: MainWindow | None = None
        self._main_vm: MainWindowViewModel | None = None

    def initialize(self) -> None:
        """初始化应用：加载设置、创建 DI 容器。"""
        settings_path = ROOT / "SETTINGS.yaml"
        self.container.app_settings = self.container.settings_repo.load_app_settings(settings_path)

    def show(self) -> None:
        """创建并显示主窗口，启动所有 MVVM 模块。

        替代旧 ``Ui_Train`` (~500行) 的初始化逻辑。
        """
        # ── 1. 创建主窗口 ──
        from openly.modules.training.views.trainQT_ui import Ui_MainWindow

        self._main_window = MainWindow()
        self._main_window.setObjectName("OpenLYMainWindow")

        # 加载 .ui 设计
        self._ui = Ui_MainWindow()
        self._ui.setupUi(self._main_window)

        # ── 2. 创建主 ViewModel ──
        self._main_vm = MainWindowViewModel(self.container, self._main_window)
        self._main_vm.set_ui(self._ui)

        # ── 3. 创建子 ViewModel ──
        self._create_viewmodels()

        # ── 4. 创建子 Views（嵌入式面板） ──
        self._create_views()

        # ── 5. 连线 ──
        self._wire_all()

        # ── 6. 标题 ──
        self._main_window.setTitle(f"OpenLY {__version__}")

        # ── 7. 显示 ──
        self._main_window.show()

        # ── 8. 显示项目启动对话框 ──
        self._show_start_dialog()

    # ═══════════════════════════════════════════════════════
    # 子 ViewModel 创建
    # ═══════════════════════════════════════════════════════

    def _create_viewmodels(self) -> None:
        """创建所有模块 Service（替代直接创建 ViewModel/Model）。

        每个 Service 内部封装其模块的 Model、ViewModel、View，
        外部只通过 Service 的公开方法和信号交互。
        """
        c = self.container

        # ── 模块 Service ──
        from openly.modules.projects.project_service import ProjectService
        from openly.modules.experiments.experiment_service import ExperimentService
        from openly.modules.datasets.dataset_service import DatasetService
        from openly.modules.annotation.annotation_service import AnnotationService
        from openly.modules.training.training_service import TrainingService
        from openly.modules.metrics.metrics_service import MetricsService
        from openly.modules.converter.converter_service import ConverterService

        c.project_service = ProjectService(
            c.app_settings, c.proj_settings, c.settings_repo, self._main_window,
        )
        c.experiment_service = ExperimentService(
            c.proj_settings, c.exp_settings, c.settings_repo, self._main_window,
        )
        c.dataset_service = DatasetService(c.proj_settings, c.exp_settings, self._main_window)
        c.annotation_service = AnnotationService(c.proj_settings, c.exp_settings, self._main_window)
        c.training_service = TrainingService(c.proj_settings, c.exp_settings, self._main_window)
        c.metrics_service = MetricsService(c.exp_settings, self._main_window)
        c.converter_service = ConverterService(self._main_window)

        # ── 实验 DB 列回调 → 数据集 ──
        def on_db_column_change(action: str, name: str, old_name: str = "") -> None:
            ds = c.dataset_service
            if not ds or not ds.db:
                return
            if action == "add":
                ds.db.add_experiment_column(name)
            elif action == "remove":
                ds.db.remove_experiment_column(name)
            elif action == "rename":
                ds.db.rename_experiment_column(old_name, name)
            elif action == "copy":
                ds.db.copy_experiment_column(old_name, name)

        c.experiment_service.set_db_callback(on_db_column_change)

        # ── 菜单（暂不封装为 Service，保持原有方式） ──
        from openly.shell.menu_vm import MenuToolViewModel
        self._main_vm.menu_vm = MenuToolViewModel(c.app_settings, self._main_window)

    # ═══════════════════════════════════════════════════════
    # 子 View 创建（嵌入式面板）
    # ═══════════════════════════════════════════════════════

    def _create_views(self) -> None:
        """创建所有嵌入式 View 并插入主窗口布局。

        通过各模块 Service 的 create_* / get_*_view 方法获取面板，
        不再直接导入和创建 View/ViewModel。
        """
        c = self.container
        vm = self._main_vm

        # ── 标注面板（中央图像显示区 + 工具栏 + 类别面板） ──
        panel = c.annotation_service.create_panel(self._main_window)
        vm.annotation_panel = panel

        # 插入到 Source_show_f 容器
        source_frame = self._ui.Source_show_f
        source_layout = source_frame.layout()
        if source_layout:
            source_layout.addWidget(panel)
        else:
            from PySide6.QtWidgets import QGridLayout
            gl = QGridLayout(source_frame)
            gl.setContentsMargins(0, 0, 0, 0)
            gl.addWidget(panel, 0, 0, 1, 1)

        # ── 兼容别名（供旧代码通过 vm.canvas_view 访问） ──
        vm.canvas_view = panel

        # 旧的 Classes_lv 占位隐藏（已移入 panel 内部）
        if hasattr(self._ui, 'Classes_lv'):
            self._ui.Classes_lv.hide()

        # ── 实验面板 ──
        exp_widget = c.experiment_service.get_experiment_view(self._main_window)
        vm.experiment_view = c.experiment_service._view  # 过渡：保留 View 引用
        exp_layout = self._ui.Panel_experiments_gb.layout()
        if exp_layout:
            exp_layout.addWidget(exp_widget)

        # ── 筛选面板 ──
        sift_widget = c.dataset_service.get_sift_view(self._main_window)
        vm.sift_view = c.dataset_service._sift_view  # 过渡：保留 View 引用
        if hasattr(self._ui, 'Sift_images_lv'):
            sift_parent = self._ui.Sift_images_lv.parent()
            if sift_parent and sift_parent.layout():
                sift_parent.layout().addWidget(sift_widget)

        # ── 运行日志面板 ──
        run_view = c.training_service.create_run_view(self._main_window)
        vm.run_view = run_view  # 过渡：保留 View 引用（LOGGER 桥接用）
        if hasattr(self._ui, 'Show_mes_te'):
            out_parent = self._ui.Show_mes_te.parent()
            if out_parent and out_parent.layout():
                idx = out_parent.layout().indexOf(self._ui.Show_mes_te)
                self._ui.Show_mes_te.hide()
                out_parent.layout().insertWidget(idx, run_view.widget)

        # ── 工具面板绑定由 AnnotationPanel 内部懒创建处理 ──

    # ═══════════════════════════════════════════════════════
    # 全局连线
    # ═══════════════════════════════════════════════════════

    def _wire_all(self) -> None:
        """集中连接所有跨模块信号（Service 之间连线）。

        替代旧 ``Ui_Train.eventConnect()`` (~50处连接)。
        """
        c = self.container
        vm = self._main_vm
        ui = self._ui

        # ── 菜单栏 ──
        head_layout = ui.App_title_f.layout()
        vm.menu_vm.build_menubar(head_layout)

        # 菜单 → 项目操作
        vm.menu_vm.new_project_requested.connect(
            lambda: c.project_service.show_start_dialog(self._main_window)
        )
        vm.menu_vm.show_start_requested.connect(self._show_start_dialog)
        vm.menu_vm.exit_requested.connect(self._main_window.close)

        # 菜单 → 转换器（通过 ConverterService）
        vm.menu_vm.coco_to_yolo_requested.connect(
            lambda: c.converter_service.show_coco_dialog(self._main_window)
        )
        vm.menu_vm.voc_to_yolo_requested.connect(
            lambda: c.converter_service.show_voc_dialog(self._main_window)
        )
        vm.menu_vm.png_to_yolo_requested.connect(
            lambda: c.converter_service.show_png_dialog(self._main_window)
        )

        # ── 项目生命周期 ──
        c.project_service.project_opened.connect(vm.open_project)

        # ── 实验切换 → 容器重新绑定 ──
        c.experiment_service.experiment_changed.connect(self._on_experiment_changed)

        # ── 类别管理 → 数据集（Service 之间连线） ──
        c.annotation_service.class_added.connect(c.dataset_service.add_category)
        c.annotation_service.class_removed.connect(c.dataset_service.remove_category)
        c.annotation_service.class_renamed.connect(c.dataset_service.rename_category)
        c.annotation_service.class_reordered.connect(c.dataset_service.reorder_category)
        c.annotation_service.class_inserted.connect(c.dataset_service.insert_category)

        # ── 数据集提示 → 标注 ──
        c.dataset_service.tip_ready.connect(c.annotation_service.on_tip)

        # ── 数据集图像添加 → 筛选刷新 ──
        c.dataset_service.images_added.connect(
            lambda *args: c.dataset_service.refresh_sift()
        )

        # ── 进度条 LOGGER 桥接 ──
        self._wire_logger()

        # ── 训练按钮 → 训练 Service ──
        if hasattr(ui, 'Train_pb'):
            ui.Train_pb.clicked.connect(self._on_train)
        if hasattr(ui, 'Val_pb'):
            ui.Val_pb.clicked.connect(self._on_val)
        if hasattr(ui, 'Predict_pb'):
            ui.Predict_pb.clicked.connect(self._on_predict)
        if hasattr(ui, 'Export_pb'):
            ui.Export_pb.clicked.connect(self._on_export)

        # ── 子 ViewModel 自身的 _wire_signals ──
        vm._wire_signals()

    def _wire_logger(self) -> None:
        """桥接 ultralytics LOGGER 信号到 RunView。"""
        try:
            from ultralytics.utils import LOGGER
            rv = self._main_vm.run_view
            if rv and hasattr(LOGGER, 'Show_Mes_Signal'):
                LOGGER.Show_Mes_Signal.connect(rv._on_show_message)
            if rv and hasattr(LOGGER, 'Error_Signal'):
                LOGGER.Error_Signal.connect(rv._on_error)
            if rv and hasattr(LOGGER, 'Start_Train_Signal'):
                LOGGER.Start_Train_Signal.connect(rv._on_train_start)
            if rv and hasattr(LOGGER, 'Train_Batch_Signal'):
                LOGGER.Train_Batch_Signal.connect(rv._on_train_batch)
            if rv and hasattr(LOGGER, 'Train_Epoch_Signal'):
                LOGGER.Train_Epoch_Signal.connect(rv._on_train_epoch)
            if rv and hasattr(LOGGER, 'Train_Finish_Signal'):
                LOGGER.Train_Finish_Signal.connect(rv._on_train_finish)
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════
    # 启动对话框 & 转换器
    # ═══════════════════════════════════════════════════════

    def _show_start_dialog(self) -> None:
        """显示项目选择/创建对话框（通过 ProjectService）。"""
        result = self.container.project_service.show_start_dialog(self._main_window)
        if result == 1:
            proj = self.container.proj_settings.name
            if proj:
                self._main_window.setTitle(f"OpenLY - {Path(proj).name}")

    def _show_coco_converter(self) -> None:
        self.container.converter_service.show_coco_dialog(self._main_window)

    def _show_voc_converter(self) -> None:
        self.container.converter_service.show_voc_dialog(self._main_window)

    def _show_png_converter(self) -> None:
        self.container.converter_service.show_png_dialog(self._main_window)

    # ═══════════════════════════════════════════════════════
    # 训练操作槽
    # ═══════════════════════════════════════════════════════

    def _on_train(self) -> None:
        ts = self.container.training_service
        if ts:
            args = ts.collect_args()
            ts.train(**args)

    def _on_val(self) -> None:
        if self.container.training_service:
            self.container.training_service.val()

    def _on_predict(self) -> None:
        if self.container.training_service:
            self.container.training_service.predict()

    def _on_export(self) -> None:
        if self.container.training_service:
            self.container.training_service.export()

    def _on_experiment_changed(self, name: str) -> None:
        """实验切换 → 重新加载实验设置。"""
        self.container.bind_experiment(name)

    # ═══════════════════════════════════════════════════════

    @staticmethod
    def run() -> int:
        """标准入口点（供 ``python -m openly`` 调用）。"""
        app = QApplication(sys.argv)
        openly = OpenLYApplication()
        openly.initialize()

        # 加载 QSS 样式
        try:
            load_qss_style_sheet(app, openly.container.app_settings, ROOT)
        except FileNotFoundError:
            pass

        openly.show()
        return app.exec()
