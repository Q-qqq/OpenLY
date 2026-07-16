"""模块服务基类。

提供所有模块 Service 的公共功能：项目初始化、实验初始化、widget 访问器。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from openly.shell.contracts.project_settings import ProjectSettings
    from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings


class BaseService(QObject):
    """模块服务基类。

    所有模块 Service 的公共父类，提供：
    - 统一的 QObject 父对象管理
    - 标准的项目初始化入口 on_project_loaded()
    - 标准的实验初始化入口 on_experiment_loaded()
    - 标准的 widget 访问器接口 get_widget()

    子类应覆盖 on_project_loaded() / on_experiment_loaded() 和 get_widget()。
    """

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化服务。

        Args:
            parent: Qt 父对象，用于生命周期管理。
        """
        super().__init__(parent)

    def on_project_loaded(self, project_settings: ProjectSettings) -> None:
        """项目打开后初始化服务。

        项目打开时由 shell 调用。子类应覆盖此方法，
        从 project_settings 中提取所需字段完成初始化。
        默认空操作。

        Args:
            project_settings: 项目设置数据对象。
        """
        pass

    def on_experiment_loaded(self, experiment_settings: ExperimentSettings) -> None:
        """实验切换后初始化服务。

        实验切换时由 shell 调用。子类应覆盖此方法，
        完成实验相关的初始化（如加载混淆矩阵、历史指标）。
        默认空操作。

        Args:
            experiment_settings: 实验设置数据对象。
        """
        pass

    def get_widget(self) -> QWidget | None:
        """返回此服务管理的根 widget，默认返回 None。

        持有持久视图的 Service 应覆盖此方法。
        """
        return None
