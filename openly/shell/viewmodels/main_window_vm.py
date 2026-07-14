"""主窗口 ViewModel —— 应用连线中心。

替代 ``APP.Make.trainM.Ui_Train`` (~500行)。
负责 Service 创建、跨模块信号连接、训练操作调度。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.shell._container import AppContainer


class MainWindowViewModel(Observable):
    """主窗口的 ViewModel —— 持有 View 引用和菜单 ViewModel。

    负责 Service 创建、跨模块信号连接、训练操作调度。
    """

    project_opened = Signal(str)
    project_closed = Signal()

    def __init__(
        self,
        container: AppContainer,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self._ui = None

        # ── 菜单 ViewModel（暂未封装 Service） ──
        self.menu_vm = None

        # ── View 引用（由 MainWindowView.create_views 填充） ──
        self.annotation_panel = None
        self.canvas_view = None
        self.experiment_view = None
        self.dataset_view = None
        self.run_view = None

    def set_ui(self, ui) -> None:
        """注入 Qt Designer 生成的 UI 对象。"""
        self._ui = ui

    # ═══════════════════════════════════════════════════════
    # Service 创建
    # ═══════════════════════════════════════════════════════

    def create_viewmodels(self) -> None:
        """创建所有模块 Service 并存储到容器。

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

        c.experiment_service = ExperimentService(self.parent())
        c.dataset_service = DatasetService(self.parent())
        c.annotation_service = AnnotationService(self.parent())
        c.training_service = TrainingService(c.proj_settings, c.exp_settings, self.parent())
        c.metrics_service = MetricsService(c.exp_settings, self.parent())
        c.converter_service = ConverterService(self.parent())

        # ── 菜单（暂不封装为 Service，保持原有方式） ──
        from openly.shell.viewmodels.menu_vm import MenuToolViewModel
        self.menu_vm = MenuToolViewModel(c.app_settings, self.parent())

    # ═══════════════════════════════════════════════════════
    # 跨模块信号连接
    # ═══════════════════════════════════════════════════════

    def wire_all(self, main_window) -> None:
        """集中连接所有跨模块信号（Service 之间连线）。

        替代旧 ``Ui_Train.eventConnect()`` (~50处连接)。

        Args:
            main_window: MainWindowView 实例，用于获取 ui 和 View 方法引用。
        """
        c = self.container
        ui = main_window.ui

        # ── 菜单栏 ──
        head_layout = ui.App_title_f.layout()
        self.menu_vm.build_menubar(head_layout)

        # 菜单 → 项目操作
        self.menu_vm.new_project_requested.connect(
            lambda: main_window.show_start_dialog(c.app_settings, self)
        )
        self.menu_vm.show_start_requested.connect(
            lambda: main_window.show_start_dialog(c.app_settings, self)
        )
        self.menu_vm.exit_requested.connect(main_window.close)

        # 菜单 → 转换器
        self.menu_vm.coco_to_yolo_requested.connect(
            lambda: c.converter_service.show_coco_dialog(main_window)
        )
        self.menu_vm.voc_to_yolo_requested.connect(
            lambda: c.converter_service.show_voc_dialog(main_window)
        )
        self.menu_vm.png_to_yolo_requested.connect(
            lambda: c.converter_service.show_png_dialog(main_window)
        )

        # ── 实验切换 → 容器重新绑定 ──
        c.experiment_service.experiment_changed.connect(self._on_experiment_changed)

        # ── 类别状态变更 → 标注刷新显示 ──
        c.dataset_service.classes_changed.connect(
            c.annotation_service._on_classes_changed
        )

        # ── 进度条 LOGGER 桥接 ──
        self._wire_logger()

        # ── 训练按钮 ──
        main_window._connect_training_buttons(self)

        # ── 实验 View 信号（内部连线） ──
        if self.experiment_view and hasattr(c.experiment_service, '_vm'):
            exp_vm = c.experiment_service._vm
            self.experiment_view.experiment_selected.connect(
                exp_vm.switch_experiment
            )

        # ── RunView 进度 → QProgressBar ──
        if self.run_view and hasattr(ui, 'ProgressBar'):
            if hasattr(self.run_view, 'progress_updated'):
                self.run_view.progress_updated.connect(self._on_progress_updated)

    # ═══════════════════════════════════════════════════════
    # LOGGER 桥接
    # ═══════════════════════════════════════════════════════

    def _wire_logger(self) -> None:
        """桥接 SignalLogHandler 和 ultralytics LOGGER 信号到 RunView。"""
        rv = self.run_view

        # ── openly.share SignalLogHandler → RunView ──
        sh = self.container.signal_log_handler
        if rv and sh is not None and hasattr(sh, 'log_emitted'):
            sh.log_emitted.connect(
                lambda level, msg, ts: rv._on_show_message(level, msg)
            )

        # ── ultralytics LOGGER → RunView ──
        try:
            from ultralytics_old.utils import LOGGER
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
    # 训练操作
    # ═══════════════════════════════════════════════════════

    def _on_train(self) -> None:
        ts = self.container.training_service
        if ts:
            ts.train()

    def _on_val(self) -> None:
        if self.container.training_service:
            self.container.training_service.val()

    def _on_predict(self) -> None:
        if self.container.training_service:
            self.container.training_service.predict()

    def _on_export(self) -> None:
        if self.container.training_service:
            self.container.training_service.export()

    # ═══════════════════════════════════════════════════════
    # 实验切换
    # ═══════════════════════════════════════════════════════

    def _on_experiment_changed(self, name: str) -> None:
        """实验切换 → 重新加载实验设置。"""
        self.container.bind_experiment(name)

    # ═══════════════════════════════════════════════════════
    # 项目生命周期
    # ═══════════════════════════════════════════════════════

    def open_project(self, project_path: str) -> None:
        """打开项目并初始化所有子模块。"""
        project_path = str(Path(project_path))
        self.container.bind_project(project_path)

        c = self.container

        # 初始化数据集
        if c.dataset_service:
            c.dataset_service.initial(c.proj_settings)

        # 初始化筛选
        if c.dataset_service:
            c.dataset_service.refresh_dataset()

        # 初始化标注面板（Tool 切换 + 清空画布）
        if c.annotation_service:
            c.annotation_service.initial(c.proj_settings)

        # 初始化训练引擎
        if c.training_service:
            c.training_service.initialize()

        self.project_opened.emit(project_path)

    def close(self) -> None:
        """关闭项目并清理。"""
        self.project_closed.emit()

    # ═══════════════════════════════════════════════════════

    def _on_progress_updated(self, value: int, fmt: str) -> None:
        """RunView 进度更新 → QProgressBar。"""
        ui = self._ui
        if ui and hasattr(ui, 'ProgressBar'):
            if value > 0:
                ui.ProgressBar.setValue(value)
            ui.ProgressBar.setFormat(fmt)
