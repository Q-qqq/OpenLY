"""OpenLY 应用外壳模块 —— DI 容器、主窗口连接和入口点。

功能：
- ``AppContainer``: 依赖注入容器（替代全局单例）
- ``OpenLYApplication``: 应用引导器（替代旧 ``OpenLY.py``）
"""

from openly.shell._container import AppContainer
from openly.shell.application import OpenLYApplication
from openly.shell.main_window_vm import MainWindowViewModel
from openly.shell.menu_vm import MenuToolViewModel

__all__ = ["AppContainer", "OpenLYApplication", "MainWindowViewModel", "MenuToolViewModel"]
