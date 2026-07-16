"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、DI 容器、加载 QSS、显示主窗口。
中介逻辑（Service 创建、跨模块信号连线）集中在 ``__init__`` 中完成。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from openly.core.constants import ROOT, __version__
from openly.share import LOGGER, signal_log_handler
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

        # ── 1. 创建主窗口 View ──
        self._main_window = MainWindowView()

        # ── 2. 创建纯 ViewModel（不持有任何 View 引用） ──
        self._main_vm = MainWindowViewModel(self.container, self._main_window)

        # ── 3. 创建模块 Service ──
        self._create_services()

        # ── 4. 创建菜单 VM（延迟 menubar 构建到 show()） ──
        self._create_menu_vm()

        # ── 5. 创建嵌入式子 Views ──
        self._main_window.create_views(self.container)

        # ── 6. MainWindowView 内部连线（进度条） ──
        self._main_window._wire_progress_bar()

        # ── 7. 跨模块 Service 间信号连线 ──
        self._wire_all()

    def initialize(self) -> None:
        """初始化应用：加载设置、配置日志。"""
        # ── 日志：FileHandler + SignalLogHandler 已由 import 时自动配置 ──
        self.container.signal_log_handler = signal_log_handler
        LOGGER.info("OpenLY %s 启动", __version__)

        # ── 设置 ──
        settings_path = ROOT / "SETTINGS.json"
        self.container.app_settings = self.container.settings_repo.load_app_settings(settings_path)

    def show(self) -> None:
        """显示主窗口和启动对话框。"""
        # ── 构建 menubar（需 settings 已加载） ──
        self._build_menubar()

        # ── LOGGER 桥接（需 signal_log_handler 已设置） ──
        self._main_window._wire_logger(signal_log_handler)

        # ── 显示 ──
        self._main_window.setTitle(f"OpenLY {__version__}")
        self._main_window.show()
        self._show_start_dialog()

    # ═══════════════════════════════════════════════════════
    # 初始化辅助方法
    # ═══════════════════════════════════════════════════════

    def _create_services(self) -> None:
        """创建所有模块 Service 并存入容器。"""
        c = self.container

        from openly.modules.experiments.experiment_service import ExperimentService
        from openly.modules.datasets.dataset_service import DatasetService
        from openly.modules.annotation.annotation_service import AnnotationService
        from openly.modules.training.training_service import TrainingService
        from openly.modules.converter.converter_service import ConverterService

        c.experiment_service = ExperimentService(self._main_window)
        c.dataset_service = DatasetService(self._main_window)
        c.annotation_service = AnnotationService(self._main_window)
        c.training_service = TrainingService(self._main_window)
        c.converter_service = ConverterService(self._main_window)

    def _create_menu_vm(self) -> None:
        """创建菜单 ViewModel（不构建 menubar widget，延迟到 show()）。"""
        from openly.shell.viewmodels.menu_vm import MenuToolViewModel

        menu_vm = MenuToolViewModel(self.container.app_settings, self._main_window)
        self._main_vm.menu_vm = menu_vm

    def _build_menubar(self) -> None:
        """构建菜单栏 widget 并插入标题栏布局。

        必须在 settings 加载后调用（initialize() 之后）。
        """
        head_layout = self._main_window.ui.App_title_f.layout()
        self._main_vm.menu_vm.build_menubar(head_layout)

    # ═══════════════════════════════════════════════════════
    # 跨模块信号连线（从 MainWindowViewModel.wire_all 移入）
    # ═══════════════════════════════════════════════════════

    def _wire_all(self) -> None:
        """集中连接所有跨模块 Service 间信号。"""
        c = self.container
        vm = self._main_vm
        mw = self._main_window

        # ── 菜单 → 项目操作 ──
        vm.menu_vm.new_project_requested.connect(self._show_start_dialog)
        vm.menu_vm.show_start_requested.connect(self._show_start_dialog)
        vm.menu_vm.exit_requested.connect(mw.close)

        # ── 菜单 → 转换器 ──
        vm.menu_vm.coco_to_yolo_requested.connect(
            lambda: c.converter_service.show_coco_dialog(mw))
        vm.menu_vm.voc_to_yolo_requested.connect(
            lambda: c.converter_service.show_voc_dialog(mw))
        vm.menu_vm.png_to_yolo_requested.connect(
            lambda: c.converter_service.show_png_dialog(mw))

        # ── 实验切换 → 容器重新绑定 ──
        c.experiment_service.experiment_changed.connect(c.bind_experiment)

        # ── 类别变更 → 标注刷新 ──
        # FIX: _on_classes_changed → on_classes_changed
        c.dataset_service.classes_changed.connect(
            c.annotation_service.on_classes_changed)

        # ── 标注变更 → 保存标签 ──
        # FIX: 原代码缺失此连线，标注无法持久化
        c.annotation_service.label_changed.connect(
            c.dataset_service.on_annotation_changed)

    # ═══════════════════════════════════════════════════════
    # 对话框
    # ═══════════════════════════════════════════════════════

    def _show_start_dialog(self) -> None:
        """显示项目启动对话框，成功则打开项目。"""
        result, proj_path = self._main_window.show_start_dialog(
            self.container.app_settings)
        if result == 1 and proj_path:
            self._main_vm.open_project(proj_path)
            self._main_window.setTitle(f"OpenLY - {Path(proj_path).name}")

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
