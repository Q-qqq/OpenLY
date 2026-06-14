"""设置仓库模块 —— YAML 持久化的纯 Python 实现。

将旧的 ``Setting(dict).save()/.load()`` 模式替换为独立仓库类，
对类型化数据类进行操作。
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import TypeVar

from ultralytics.utils import yaml_load, yaml_save, LOGGER

from openly.core.settings import (
    AppSettings,
    ProjectSettings,
    ExperimentSettings,
)
from openly.core.constants import __version__, ROOT

T = TypeVar("T", AppSettings, ProjectSettings, ExperimentSettings)


class SettingsRepository:
    """使用 YAML 持久化加载和保存设置数据类的仓库。"""

    @staticmethod
    def _to_dict(instance: object) -> dict:
        """将数据类实例转换为普通字典（仅数据类字段）。"""
        return asdict(instance)

    @staticmethod
    def _from_dict(cls: type[T], data: dict) -> T:
        """从字典构建数据类实例，仅设置已声明的字段。"""
        field_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in field_names}
        return cls(**filtered)

    # ── AppSettings ──

    def load_app_settings(self, file_path: str | Path | None = None) -> AppSettings:
        """加载或创建 AppSettings。

        Args:
            file_path: YAML 文件路径。默认 ``ROOT / "SETTINGS.yaml"``。
        """
        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.yaml"
        settings = AppSettings()
        return self._load_into(settings, file_path)

    def save_app_settings(self, settings: AppSettings, file_path: str | Path | None = None) -> None:
        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.yaml"
        settings._dedupe_projects()
        yaml_save(str(file_path), self._to_dict(settings))

    # ── ProjectSettings ──

    def load_project_settings(
        self, project_path: str | Path, app_settings: AppSettings | None = None
    ) -> ProjectSettings:
        """加载项目设置并更新 AppSettings.current_project。

        Args:
            project_path: 项目根目录路径。
            app_settings: 可选的应用设置，用于同步 current_project。
        """
        project_path = Path(project_path)
        file_path = project_path / "SETTINGS.yaml"
        settings = ProjectSettings(name=str(project_path))
        settings = self._load_into(settings, file_path)
        settings.name = str(project_path)
        if app_settings:
            app_settings.current_project = str(project_path)
        return settings

    def save_project_settings(self, settings: ProjectSettings) -> None:
        settings.save_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        file_path = Path(settings.name) / "SETTINGS.yaml"
        yaml_save(str(file_path), self._to_dict(settings))

    # ── ExperimentSettings ──

    def load_experiment_settings(
        self,
        experiment_name: str,
        proj_settings: ProjectSettings,
    ) -> ExperimentSettings:
        """加载实验设置并更新 ProjectSettings.current_experiment。

        Args:
            experiment_name: 实验名称（目录名）。
            proj_settings: 所属项目设置。
        """
        file_path = Path(proj_settings.name) / "experiments" / experiment_name / "SETTINGS.yaml"
        settings = ExperimentSettings(name=experiment_name)
        settings = self._load_into(settings, file_path)
        settings.name = experiment_name
        settings.bind_project(proj_settings)
        proj_settings.current_experiment = experiment_name
        return settings

    def save_experiment_settings(self, settings: ExperimentSettings) -> None:
        settings.save_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        file_path = settings.path / "SETTINGS.yaml"
        yaml_save(str(file_path), self._to_dict(settings))

    # ── 内部 ──

    def _load_into(self, settings: T, file_path: Path) -> T:
        """将 YAML 加载到现有数据类实例，如果配置不匹配则重置。"""
        if not file_path.exists():
            yaml_save(str(file_path), self._to_dict(settings))
            return settings

        data = yaml_load(str(file_path))
        defaults = self._to_dict(settings)

        # 键检查
        correct_keys = data.keys() == defaults.keys()
        # 类型检查
        correct_type = all(
            type(a) is type(b) for a, b in zip(data.values(), defaults.values())
            if a is not None and b is not None
        )
        # 版本检查
        correct_version = True
        if data.get("version"):
            correct_version = (
                data["version"].split(":")[0] == defaults["version"].split(":")[0]
            )

        if not (correct_keys and correct_type and correct_version):
            LOGGER.warning(f"配置与软件不匹配，重置为默认值: {file_path}")
            yaml_save(str(file_path), defaults)
            return settings

        # 仅应用已声明字段
        for k in settings.keys():
            if k in data:
                setattr(settings, k, data[k])
        return settings
