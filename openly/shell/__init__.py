"""OpenLY 应用外壳模块 —— DI 容器、主窗口连接和入口点。

功能：
- ``AppContainer``: 依赖注入容器（替代全局单例）
- ``OpenLYApplication``: 应用引导器
- ``MainWindowView`` / ``MainWindowViewModel``: 主窗口 MVVM
- ``StartDialog``: 项目管理 Dialog

为防循环导入，View/ViewModel 通过 ``__getattr__`` 懒加载。
"""

from openly.shell._container import AppContainer
from openly.shell.contracts.app_settings import AppSettings
from openly.shell.contracts.project_settings import ProjectSettings
from openly.shell.models.project_model import ProjectInfo, check_project

__all__ = [
    "AppContainer",
    "AppSettings",
    "ProjectSettings",
    "ProjectInfo",
    "check_project",
    "OpenLYApplication",
    "MainWindowView",
    "MainWindowViewModel",
    "MenuToolViewModel",
    "StartDialog",
]

_lazy = {
    "OpenLYApplication": ("openly.shell.application", "OpenLYApplication"),
    "MainWindowView": ("openly.shell.views.main_window_view", "MainWindowView"),
    "StartDialog": ("openly.shell.views.start_dialog", "StartDialog"),
    "MainWindowViewModel": ("openly.shell.viewmodels.main_window_vm", "MainWindowViewModel"),
    "MenuToolViewModel": ("openly.shell.viewmodels.menu_vm", "MenuToolViewModel"),
}


def __getattr__(name: str):
    """懒加载 re-export（避免 Qt/Service 导致的循环导入）。"""
    if name in _lazy:
        import importlib
        mod_name, attr_name = _lazy[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
