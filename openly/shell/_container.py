"""应用依赖注入容器。

替代旧代码中的全局单例 ``APP_SETTINGS / PROJ_SETTINGS / EXPERIMENT_SETTINGS``。
所有服务在此创建并通过构造函数注入到 ViewModel。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openly.core.repository import SettingsRepository
from openly.shell.contracts.app_settings import AppSettings
from openly.shell.contracts.project_settings import ProjectSettings
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings


@dataclass
class AppContainer:
    """应用级 DI 容器 —— 持有所有单例服务。

    由 ``OpenLYApplication.initialize()`` 创建并填充。
    """

    app_settings: AppSettings = field(default_factory=AppSettings)
    proj_settings: ProjectSettings = field(default_factory=ProjectSettings)
    exp_settings: ExperimentSettings = field(default_factory=ExperimentSettings)

    # ── 模块 Service（由 shell 在 _create_viewmodels 中创建） ──
    experiment_service: object | None = None
    dataset_service: object | None = None
    annotation_service: object | None = None
    training_service: object | None = None
    converter_service: object | None = None

    # ── 日志信号桥接（SignalLogHandler，由 application.initialize 设置） ──
    signal_log_handler: object | None = None

    # ── 设置持久化 ──
    settings_repo: object = field(default_factory=lambda: SettingsRepository())

    def bind_project(self, project_path: str) -> None:
        """绑定项目设置和实验设置。"""
        self.proj_settings = ProjectSettings.load(project_path)

    def bind_experiment(self, exp_settings: ExperimentSettings) -> None:
        """绑定实验设置。"""
        self.exp_settings = exp_settings
