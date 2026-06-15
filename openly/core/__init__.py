"""OpenLY 核心模块 —— 设置、常量和持久化。

提供：
- 类型化的设置数据类（AppSettings、ProjectSettings、ExperimentSettings）
- YAML 持久化仓库
- 应用级常量
- MVVM Observable 基类（ViewModel 属性变更通知）
"""

from openly.core.constants import __version__, ROOT, get_app_root
from openly.core.settings import AppSettings, ProjectSettings, ExperimentSettings
from openly.core.repository import SettingsRepository
from openly.core.observable import Observable

__all__ = [
    "AppSettings",
    "ProjectSettings",
    "ExperimentSettings",
    "SettingsRepository",
    "Observable",
    "__version__",
    "ROOT",
    "get_app_root",
]
