"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、加载 QSS、显示主窗口。
``__init__`` 轻量初始化，``initialize`` 中创建全部 VM 和 View 并连线。
"""
import asyncio
import os
import sys
from pathlib import Path


import qasync
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

# 将项目根目录加入 Python 路径，支持直接运行此文件
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from openly.share import LOGGER, ROOT, __version__, enable_error_popups
from openly.share.i18n import install_language
from openly.shell.viewmodels.main_window_vm import MainWindowViewModel
from openly.shell.views.main_window_view import MainWindowView
from openly.ui.commons.qss_loader import load_qss_style_sheet
from openly.ui.commons.smooth_scroll import install_smooth_scroll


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
        pass

    def initialize(self) -> None:
        """初始化应用：创建 VM/View、配置日志、连接信号。"""
        # ═══════════════════════════════════════════════════════
        # 1. 定义 VM（纯数据/逻辑层，parent=None）
        # ═══════════════════════════════════════════════════════

        # ── 主 VM（项目生命周期编排，内部创建 SettingsModel） ──
        self._main_vm = MainWindowViewModel()

        # 在创建任何界面之前安装翻译器，避免先中文后跳英文
        install_language(self._main_vm.language)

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
            style=self._main_vm.style,
            language=self._main_vm.language,
            parent=None,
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

        # 启用 ERROR 及以上日志自动弹窗
        enable_error_popups()

        LOGGER.info("OpenLY %s 启动", __version__)


    def show(self) -> None:
        """显示主窗口和启动对话框。"""
        # ── 显示 ──
        self._main_window.setTitle(f"OpenLY {__version__}")
        self._main_window.show()
        self._main_window.show_start_dialog(quit_on_reject=True)

    # ═══════════════════════════════════════════════════════
    # 对话框
    # ═══════════════════════════════════════════════════════

    def _show_start_dialog(self) -> None:
        """显示项目启动对话框。"""
        self._main_window.show_start_dialog()

    # ═══════════════════════════════════════════════════════
    # 窗口图标
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _apply_window_icon(app: QApplication) -> None:
        """设置窗口/任务栏图标，与 exe 图标同用 ``resources/images/logo.png``。

        打包后 ``ROOT`` 指向 ``_internal``，spec 已把 ``resources`` 放进去；
        源码运行时 ``ROOT`` 即项目根目录，两种场景都能找到同一份文件。
        """
        icon_path = ROOT / "resources" / "images" / "logo.png"
        if icon_path.is_file():
            app.setWindowIcon(QIcon(str(icon_path)))
        else:
            LOGGER.warning(f"程序图标不存在 path={icon_path}，使用默认图标")

    @staticmethod
    def run() -> int:
        """标准入口点（供 ``python -m openly`` 调用）。"""
        app = QApplication(sys.argv)
        OpenLYApplication._apply_window_icon(app)
        install_smooth_scroll(app)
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

        # 启动对话框被取消时主窗口已关闭，直接退出，不启动事件循环
        if not openly._main_window.isVisible():
            return 0

        with loop:
            loop.run_forever()
        return 0
