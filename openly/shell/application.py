"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、加载 QSS、显示主窗口。
``__init__`` 轻量初始化，``initialize`` 中创建全部 VM 和 View 并连线。
"""
import asyncio
import sys
from pathlib import Path

import qasync
from PySide6.QtWidgets import QApplication

# 将项目根目录加入 Python 路径，支持直接运行此文件
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from openly.share import LOGGER, ROOT, __version__, signal_log_handler
from openly.shell.viewmodels.main_window_vm import MainWindowViewModel
from openly.shell.views.main_window_view import MainWindowView
from openly.ui.commons.qss_loader import load_qss_style_sheet


class OpenLYApplication:
    """OpenLY 应用引导器。

    用法::

        app = QApplication(sys.argv)
        loop = qasync.QEventLoop(app)
        asyncio.set_event_loop(loop)
        openly = OpenLYApplication()
        openly.initialize()
        openly.show()
        with loop:
            loop.run_forever()
    """

    def __init__(self) -> None:
        self.signal_log_handler = None

    def initialize(self) -> None:
        """初始化应用：创建 VM/View、配置日志、连接信号。"""
        # ═══════════════════════════════════════════════════════
        # 1. 定义 VM（纯数据/逻辑层，parent=None）
        # ═══════════════════════════════════════════════════════

        # ── 主 VM（项目生命周期编排，内部创建 SettingsModel） ──
        self._main_vm = MainWindowViewModel()

        # ── 模块 VM ──
        from openly.modules.annotation.viewmodels.annotation_vm import AnnotationViewModel
        from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
        from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
        from openly.modules.training.viewmodels.training_vm import TrainingViewModel

        self._annotation_vm = AnnotationViewModel()
        self._dataset_vm = DatasetViewModel()
        self._experiment_vm = ExperimentViewModel()
        self._training_vm = TrainingViewModel()

        # ── 菜单 VM ──
        from openly.shell.viewmodels.menu_vm import MenuToolViewModel
        self._menu_vm = MenuToolViewModel(
            self._main_vm.style, None,
        )

        # ═══════════════════════════════════════════════════════
        # 2. 主窗口 View（构造时注入 VM，内部创建子 View 并连线）
        # ═══════════════════════════════════════════════════════

        self._main_window = MainWindowView(
            main_vm=self._main_vm,
            annotation_vm=self._annotation_vm,
            dataset_vm=self._dataset_vm,
            experiment_vm=self._experiment_vm,
            training_vm=self._training_vm,
            menu_vm=self._menu_vm,
        )

        # ── 日志 → Tip_te ──
        self.signal_log_handler = signal_log_handler
        signal_log_handler.log_emitted.connect(
            self._main_window._on_log_message)

        LOGGER.info("OpenLY %s 启动", __version__)


    def show(self) -> None:
        """显示主窗口和启动对话框。"""
        # ── 显示 ──
        self._main_window.setTitle(f"OpenLY {__version__}")
        self._main_window.show()
        self._main_window.show_start_dialog()

    # ═══════════════════════════════════════════════════════
    # 对话框
    # ═══════════════════════════════════════════════════════

    def _show_start_dialog(self) -> None:
        """显示项目启动对话框。"""
        self._main_window.show_start_dialog()

    # ═══════════════════════════════════════════════════════

    @staticmethod
    def run() -> int:
        """标准入口点（供 ``python -m openly`` 调用）。"""
        app = QApplication(sys.argv)
        loop = qasync.QEventLoop(app)
        asyncio.set_event_loop(loop)

        openly = OpenLYApplication()
        openly.initialize()

        # 加载 QSS 样式
        try:
            load_qss_style_sheet(app, openly._main_vm.style, ROOT)
        except FileNotFoundError:
            pass

        openly.show()

        with loop:
            loop.run_forever()
        return 0
