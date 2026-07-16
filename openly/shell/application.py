"""OpenLY 应用启动器。

替代旧 ``OpenLY.py`` 入口。创建 QApplication、DI 容器、加载 QSS、显示主窗口。
"""

from __future__ import annotations

import sys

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

    def initialize(self) -> None:
        """初始化应用：加载设置、配置日志。"""
        # ── 日志：FileHandler + SignalLogHandler 已由 import 时自动配置 ──
        self.container.signal_log_handler = signal_log_handler
        LOGGER.info("OpenLY %s 启动", __version__)

        # ── 设置 ──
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

        # ── 3. 创建子 Service ──
        self._main_vm.create_viewmodels()

        # ── 4. 创建子 Views（嵌入式面板） ──
        self._main_window.create_views(self.container, self._main_vm)

        # ── 5. 连线 ──
        self._main_vm.wire_all(self._main_window)

        # ── 6. 标题 ──
        self._main_window.setTitle(f"OpenLY {__version__}")

        # ── 7. 显示 ──
        self._main_window.show()

        # ── 8. 显示项目启动对话框 ──
        self._main_window.show_start_dialog(
            self.container.app_settings, self._main_vm
        )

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
