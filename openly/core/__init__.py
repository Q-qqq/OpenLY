"""OpenLY 核心模块 —— 设置、常量和持久化。

提供：
- 类型化的设置数据类（AppSettings、ProjectSettings、ExperimentSettings）
- YAML 持久化仓库
- 应用级常量
"""

from openly.core.constants import __version__, ROOT, get_app_root
from openly.core.settings import AppSettings, ProjectSettings, ExperimentSettings
from openly.core.repository import SettingsRepository

__all__ = [
    "AppSettings",
    "ProjectSettings",
    "ExperimentSettings",
    "SettingsRepository",
    "__version__",
    "ROOT",
    "get_app_root",
]
