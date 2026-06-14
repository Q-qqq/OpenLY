"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、DI 容器、加载 QSS、显示主窗口。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from openly.core.constants import ROOT, __version__
from openly.core.settings import AppSettings
from openly.core.repository import SettingsRepository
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
        """创建所有子 ViewModel 并存入 main_vm。"""
        c = self.container

        # 菜单
        from openly.shell.menu_vm import MenuToolViewModel
        self._main_vm.menu_vm = MenuToolViewModel(c.app_settings, self._main_window)

        # 项目启动
        from openly.modules.projects.viewmodels.start_vm import StartViewModel
        self._main_vm.start_vm = StartViewModel(
            c.app_settings, c.proj_settings, c.settings_repo, self._main_window,
        )

        # 实验
        from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
        self._main_vm.experiment_vm = ExperimentViewModel(
            c.proj_settings, c.exp_settings, c.settings_repo, self._main_window,
        )

        # 数据集
        from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
        from openly.modules.datasets.viewmodels.sift_vm import SiftViewModel
        self._main_vm.dataset_vm = DatasetViewModel(c.proj_settings, self._main_window)
        self._main_vm.sift_vm = SiftViewModel(self._main_window)

        # 训练
        from openly.modules.training.viewmodels.training_vm import TrainingViewModel
        from openly.modules.training.viewmodels.run_vm import RunViewModel
        from openly.modules.training.models.yolo_model import YoloModel
        self._main_vm.yolo_model = YoloModel(c.proj_settings, c.exp_settings)
        self._main_vm.training_vm = TrainingViewModel(self._main_window)
        self._main_vm.run_vm = RunViewModel(self._main_window)

        # 标注
        from openly.modules.annotation.models.painter_model import PainterModel
        from openly.modules.annotation.viewmodels.painter_vm import PainterViewModel
        from openly.modules.annotation.viewmodels.classes_vm import ClassesViewModel
        painter_model = PainterModel(c.exp_settings)
        self._main_vm.painter_vm = PainterViewModel(
            c.proj_settings, c.exp_settings, painter_model, self._main_window,
        )
        self._main_vm.classes_vm = ClassesViewModel(self._main_window)

        # 指标
        from openly.modules.metrics.viewmodels.metrics_vm import MetricsViewModel
        self._main_vm.metrics_vm = MetricsViewModel(self._main_window)

    # ═══════════════════════════════════════════════════════
    # 子 View 创建（嵌入式面板）
    # ═══════════════════════════════════════════════════════

    def _create_views(self) -> None:
        """创建所有嵌入式 View 并插入主窗口布局。"""
        vm = self._main_vm

        # ── 标注面板（中央图像显示区 + 工具栏 + 类别面板） ──
        from openly.modules.annotation.views.annotation_panel import AnnotationPanel
        vm.annotation_panel = AnnotationPanel(
            vm.painter_vm,
            classes_vm=vm.classes_vm,
            parent=self._main_window,
        )
        # 插入到 Source_show_f 容器
        source_frame = self._ui.Source_show_f
        source_layout = source_frame.layout()
        if source_layout:
            source_layout.addWidget(vm.annotation_panel)
        else:
            from PySide6.QtWidgets import QGridLayout
            gl = QGridLayout(source_frame)
            gl.setContentsMargins(0, 0, 0, 0)
            gl.addWidget(vm.annotation_panel, 0, 0, 1, 1)

        # ── 兼容别名（供旧代码通过 vm.canvas_view 访问） ──
        vm.canvas_view = vm.annotation_panel

        # 旧的 Classes_lv 占位隐藏（已移入 panel 内部）
        if hasattr(self._ui, 'Classes_lv'):
            self._ui.Classes_lv.hide()

        # ── 实验面板 ──
        from openly.modules.experiments.views.experiment_view import ExperimentView
        vm.experiment_view = ExperimentView(vm.experiment_vm, self._main_window)
        exp_layout = self._ui.Panel_experiments_gb.layout()
        if exp_layout:
            exp_layout.addWidget(vm.experiment_view.widget)

        # ── 筛选面板 ──
        from openly.modules.datasets.views.sift_view import SiftView
        vm.sift_view = SiftView(vm.sift_vm, self._main_window)
        # 找到 sift 容器
        if hasattr(self._ui, 'Sift_images_lv'):
            sift_parent = self._ui.Sift_images_lv.parent()
            if sift_parent and sift_parent.layout():
                sift_parent.layout().addWidget(vm.sift_view.widget)

        # ── 运行日志面板 ──
        from openly.modules.training.views.run_view import RunView
        vm.run_view = RunView(self._main_window)
        # 找到输出容器
        if hasattr(self._ui, 'Show_mes_te'):
            out_parent = self._ui.Show_mes_te.parent()
            if out_parent and out_parent.layout():
                idx = out_parent.layout().indexOf(self._ui.Show_mes_te)
                self._ui.Show_mes_te.hide()
                out_parent.layout().insertWidget(idx, vm.run_view.widget)

        # ── 工具面板绑定由 AnnotationPanel 内部懒创建处理 ──

    # ═══════════════════════════════════════════════════════
    # 全局连线
    # ═══════════════════════════════════════════════════════

    def _wire_all(self) -> None:
        """集中连接所有跨模块信号。

        替代旧 ``Ui_Train.eventConnect()`` (~50处连接)。
        """
        vm = self._main_vm
        ui = self._ui

        # ── 菜单栏 ──
        head_layout = ui.App_title_f.layout()
        vm.menu_vm.build_menubar(head_layout)

        # 菜单 → 项目操作
        vm.menu_vm.new_project_requested.connect(vm.start_vm.new_project)
        vm.menu_vm.show_start_requested.connect(self._show_start_dialog)
        vm.menu_vm.exit_requested.connect(self._main_window.close)

        # 菜单 → 转换器
        vm.menu_vm.coco_to_yolo_requested.connect(self._show_coco_converter)
        vm.menu_vm.voc_to_yolo_requested.connect(self._show_voc_converter)
        vm.menu_vm.png_to_yolo_requested.connect(self._show_png_converter)

        # ── 项目生命周期 ──
        vm.start_vm.open_project_requested.connect(vm.open_project)

        # ── 实验 ──
        vm.experiment_vm.experiment_changed.connect(self._on_experiment_changed)

        # ── 标注画布 → 类别面板（已由 AnnotationPanel 内部处理） ──

        # ── 进度条 LOGGER 桥接 ──
        self._wire_logger()

        # ── 训练按钮 ──
        if hasattr(ui, 'Train_pb'):
            ui.Train_pb.clicked.connect(self._on_train)
        if hasattr(ui, 'Val_pb'):
            ui.Val_pb.clicked.connect(self._on_val)
        if hasattr(ui, 'Predict_pb'):
            ui.Predict_pb.clicked.connect(self._on_predict)
        if hasattr(ui, 'Export_pb'):
            ui.Export_pb.clicked.connect(self._on_export)

        # ── 数据集 Tip 信号 → 画布 ──
        if vm.dataset_vm and hasattr(vm.dataset_vm, 'Tip_Signal'):
            if vm.annotation_panel and vm.annotation_panel.img_label and hasattr(vm.annotation_panel.img_label, 'addTip'):
                vm.dataset_vm.Tip_Signal.connect(vm.annotation_panel.img_label.addTip)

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
        """显示项目选择/创建对话框。"""
        from openly.modules.projects.views.start_view import StartView

        start_view = StartView(self._main_vm.start_vm, self._main_window)
        if start_view.exec() == 1:
            # 项目已打开，更新标题
            proj = self.container.proj_settings.name
            if proj:
                self._main_window.setTitle(f"OpenLY - {Path(proj).name}")

    def _show_coco_converter(self) -> None:
        from openly.modules.converter.viewmodels.coco_to_yolo_vm import CocoToYoloViewModel
        from openly.modules.converter.views.coco_to_yolo_view import CocoToYoloView
        vm = CocoToYoloViewModel(self._main_window)
        dialog = CocoToYoloView(vm, self._main_window)
        dialog.exec()

    def _show_voc_converter(self) -> None:
        from openly.modules.converter.viewmodels.voc_to_yolo_vm import VocToYoloViewModel
        from openly.modules.converter.views.voc_to_yolo_view import VocToYoloView
        vm = VocToYoloViewModel(self._main_window)
        dialog = VocToYoloView(vm, self._main_window)
        dialog.exec()

    def _show_png_converter(self) -> None:
        from openly.modules.converter.viewmodels.png_to_yolo_vm import PngToYoloViewModel
        from openly.modules.converter.views.png_to_yolo_view import PngToYoloView
        vm = PngToYoloViewModel(self._main_window)
        dialog = PngToYoloView(vm, self._main_window)
        dialog.exec()

    # ═══════════════════════════════════════════════════════
    # 训练操作槽
    # ═══════════════════════════════════════════════════════

    def _on_train(self) -> None:
        vm = self._main_vm
        if vm.yolo_model:
            args = vm.training_vm.collect_args() if vm.training_vm else {}
            vm.yolo_model.train(**args)

    def _on_val(self) -> None:
        if self._main_vm.yolo_model:
            self._main_vm.yolo_model.val()

    def _on_predict(self) -> None:
        if self._main_vm.yolo_model:
            self._main_vm.yolo_model.predict()

    def _on_export(self) -> None:
        if self._main_vm.yolo_model:
            self._main_vm.yolo_model.export()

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
