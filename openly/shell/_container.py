"""应用依赖注入容器。

替代旧代码中的全局单例 ``APP_SETTINGS / PROJ_SETTINGS / EXPERIMENT_SETTINGS``。
所有服务在此创建并通过构造函数注入到 ViewModel。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openly.core.settings import AppSettings, ProjectSettings, ExperimentSettings
from openly.core.repository import SettingsRepository


@dataclass
class AppContainer:
    """应用级 DI 容器 —— 持有所有单例服务。

    由 ``OpenLYApplication.initialize()`` 创建并填充。
    """

    app_settings: AppSettings = field(default_factory=AppSettings)
    proj_settings: ProjectSettings = field(default_factory=ProjectSettings)
    exp_settings: ExperimentSettings = field(default_factory=ExperimentSettings)
    settings_repo: SettingsRepository = field(default_factory=SettingsRepository)

    # ── 模块 Service（由 shell 在 _create_viewmodels 中创建） ──
    project_service: object | None = None
    experiment_service: object | None = None
    dataset_service: object | None = None
    annotation_service: object | None = None
    training_service: object | None = None
    metrics_service: object | None = None
    converter_service: object | None = None

    def bind_project(self, project_path: str) -> None:
        """绑定项目设置和实验设置。"""
        self.proj_settings = self.settings_repo.load_project_settings(
            project_path, self.app_settings
        )

    def bind_experiment(self, experiment_name: str) -> None:
        """绑定实验设置。"""
        self.exp_settings = self.settings_repo.load_experiment_settings(
            experiment_name, self.proj_settings
        )
