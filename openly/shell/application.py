"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、DI 容器、加载 QSS、显示主窗口。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from openly.core.constants import ROOT, __version__
from openly.shell._container import AppContainer
from openly.shell.views.main_window_view import MainWindowView
from openly.shell.viewmodels.main_window_vm import MainWindowViewModel
from openly.ui.commons.qss_loader import load_qss_style_sheet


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
        self._main_window: MainWindowView | None = None
        self._main_vm: MainWindowViewModel | None = None

    def initialize(self) -> None:
        """初始化应用：加载设置、创建 DI 容器。"""
        settings_path = ROOT / "SETTINGS.json"
        self.container.app_settings = self.container.settings_repo.load_app_settings(settings_path)

    def show(self) -> None:
        """创建并显示主窗口，启动所有 MVVM 模块。

        替代旧 ``Ui_Train`` (~500行) 的初始化逻辑。
        """
        # ── 1. 创建主窗口 View ──
        self._main_window = MainWindowView()

        # ── 2. 创建主 ViewModel ──
        self._main_vm = MainWindowViewModel(self.container, self._main_window)
        self._main_vm.set_ui(self._main_window.ui)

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
        from openly.modules.experiments.experiment_service import ExperimentService
        from openly.modules.datasets.dataset_service import DatasetService
        from openly.modules.annotation.annotation_service import AnnotationService
        from openly.modules.training.training_service import TrainingService
        from openly.modules.metrics.metrics_service import MetricsService
        from openly.modules.converter.converter_service import ConverterService

        c.experiment_service = ExperimentService(self._main_window)
        c.dataset_service = DatasetService(self._main_window)
        c.annotation_service = AnnotationService(c.proj_settings, c.exp_settings, self._main_window)
        c.training_service = TrainingService(c.proj_settings, c.exp_settings, self._main_window)
        c.metrics_service = MetricsService(c.exp_settings, self._main_window)
        c.converter_service = ConverterService(self._main_window)

        # ── 菜单（暂不封装为 Service，保持原有方式） ──
        from openly.shell.viewmodels.menu_vm import MenuToolViewModel
        self._main_vm.menu_vm = MenuToolViewModel(c.app_settings, self._main_window)

    # ═══════════════════════════════════════════════════════
    # 子 View 创建（嵌入式面板）
    # ═══════════════════════════════════════════════════════

    def _create_views(self) -> None:
        """创建所有嵌入式 View 并插入主窗口布局。

        通过 MainWindowView 的嵌入 API 和各模块 Service 获取面板。
        """
        c = self.container
        vm = self._main_vm
        mw = self._main_window

        # ── 标注面板（中央图像显示区 + 工具栏 + 类别面板） ──
        panel = c.annotation_service.create_panel(mw)
        vm.annotation_panel = panel
        vm.canvas_view = panel
        mw.embed_annotation_panel(panel)

        # ── 实验面板 ──
        exp_widget = c.experiment_service.get_experiment_view()
        vm.experiment_view = c.experiment_service._view  # 过渡：保留 View 引用
        mw.embed_experiment_view(exp_widget)

        # ── 筛选面板 ──
        dataset_widget = c.dataset_service.get_dataset_view()
        vm.dataset_view = c.dataset_service._dataset_view  # 过渡：保留 View 引用
        mw.embed_dataset_view(dataset_widget)

        # ── 运行日志面板 ──
        run_view = c.training_service.create_run_view(mw)
        vm.run_view = run_view  # 过渡：保留 View 引用（LOGGER 桥接用）
        mw.embed_run_view(run_view.widget)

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
        ui = self._main_window.ui

        # ── 菜单栏 ──
        head_layout = ui.App_title_f.layout()
        vm.menu_vm.build_menubar(head_layout)

        # 菜单 → 项目操作
        vm.menu_vm.new_project_requested.connect(
            lambda: self._show_start_dialog()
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

        # ── 实验切换 → 容器重新绑定 ──
        c.experiment_service.experiment_changed.connect(self._on_experiment_changed)

        # ── 类别状态变更 → 标注刷新显示 ──
        c.dataset_service.classes_changed.connect(
            c.annotation_service._on_classes_changed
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
        """显示项目管理对话框（通过 StartDialog）。"""
        from openly.shell.views.start_dialog import StartDialog

        result, proj_path = StartDialog.show_dialog(
            self.container.app_settings, self._main_window
        )
        if result == 1 and proj_path:
            self._main_vm.open_project(proj_path)
            self._main_window.setTitle(f"OpenLY - {Path(proj_path).name}")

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
