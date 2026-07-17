"""OpenLY 核心模块 —— MVVM 基础设施。

提供：
- MVVM Observable 基类（ViewModel 属性变更通知）
- 向后兼容的类型化设置数据类懒加载
"""

from openly.share import ROOT, __version__
from openly.core.observable import Observable

__all__ = [
    "AppSettings",
    "ProjectSettings",
    "ExperimentSettings",
    "Observable",
    "__version__",
    "ROOT",
]


def __getattr__(name: str):
    """懒加载向后兼容。

    ``AppSettings`` / ``ProjectSettings`` 已迁移至 ``openly.shell.contracts``。
    ``ExperimentSettings`` 已迁移至 ``openly.modules.experiments.contracts``。
    """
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
