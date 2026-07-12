"""OpenLY 核心模块 —— 设置、常量和持久化。

提供：
- 类型化的设置数据类（AppSettings，ProjectSettings/ExperimentSettings 已迁移至各模块）
- YAML 持久化仓库
- 应用级常量
- MVVM Observable 基类（ViewModel 属性变更通知）
- BaseService 基类（模块 Service 公共父类）
"""

from openly.core.base_service import BaseService
from openly.core.constants import __version__, ROOT, get_app_root
from openly.core.observable import Observable

__all__ = [
    "BaseService",
    "AppSettings",
    "ProjectSettings",
    "ExperimentSettings",
    "SettingsRepository",
    "Observable",
    "__version__",
    "ROOT",
    "get_app_root",
]


def __getattr__(name: str):
    """懒加载向后兼容。

    ``SettingsRepository`` 延迟导入以避免循环依赖。
    ``AppSettings`` / ``ProjectSettings`` 已迁移至 ``openly.shell.contracts``。
    ``ExperimentSettings`` 已迁移至 ``openly.modules.experiments.contracts``。
    """
    if name == "SettingsRepository":
        from openly.core.repository import SettingsRepository
        return SettingsRepository
    if name == "AppSettings":
        from openly.shell.contracts.app_settings import AppSettings
        return AppSettings
    if name == "ProjectSettings":
        from openly.shell.contracts.project_settings import ProjectSettings
        return ProjectSettings
    if name == "ExperimentSettings":
        from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
        return ExperimentSettings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
