"""设置仓库模块 —— JSON 持久化的纯 Python 实现。

将旧的 ``Setting(dict).save()/.load()`` 模式替换为独立仓库类，
对类型化数据类进行操作。
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import TypeVar

from openly.foundation.file_io import read_json, write_json

from openly.shell.contracts.app_settings import AppSettings
from openly.shell.contracts.project_settings import ProjectSettings
from openly.core.constants import __version__, ROOT

T = TypeVar("T", AppSettings, ProjectSettings)


class SettingsRepository:
    """使用 JSON 持久化加载和保存设置数据类的仓库。"""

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
            file_path: JSON 文件路径。默认 ``ROOT / "SETTINGS.json"``。
        """
        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.json"
        settings = AppSettings()
        return self._load_into(settings, file_path)

    def save_app_settings(self, settings: AppSettings, file_path: str | Path | None = None) -> None:
        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.json"
        settings._dedupe_projects()
        write_json(str(file_path), self._to_dict(settings))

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
        file_path = project_path / "SETTINGS.json"
        settings = ProjectSettings(name=str(project_path))
        settings = self._load_into(settings, file_path)
        settings.name = str(project_path)
        if app_settings:
            app_settings.current_project = str(project_path)
        return settings

    def save_project_settings(self, settings: ProjectSettings) -> None:
        settings.save_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        file_path = Path(settings.name) / "SETTINGS.json"
        write_json(str(file_path), self._to_dict(settings))

    # ── 内部 ──

    def _load_into(self, settings: T, file_path: Path) -> T:
        """将 JSON 加载到现有数据类实例，如果配置不匹配则重置。"""
        if not file_path.exists():
            write_json(str(file_path), self._to_dict(settings))
            return settings

        data = read_json(str(file_path))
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
            write_json(str(file_path), defaults)
            return settings

        # 仅应用已声明字段
        for k in settings.keys():
            if k in data:
                setattr(settings, k, data[k])
        return settings
