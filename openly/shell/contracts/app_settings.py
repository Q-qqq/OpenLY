"""应用级全局设置数据实体 —— AppSettings。

定义应用级持久化配置字段。从 ``openly.core.settings`` 迁移至
应用外壳 Contracts 层。

纯数据合约，自行处理 JSON 持久化。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from openly.core.constants import __version__


@dataclass
class AppSettings:
    """应用级全局设置。

    Attributes:
        version: 软件版本号。
        projects: 项目路径列表。
        current_project: 当前打开的项目路径。
        default_dir: 默认目录。
        default_file: 默认文件路径。
        style: UI 样式名（"technology" 或 "cute"）。
    """

    version: str = __version__
    projects: list[str] = field(default_factory=list)
    current_project: str = ""
    default_dir: str = "C://"
    default_file: str = "C://"
    style: str = "technology"

    # ── 字典式访问（过渡期兼容） ──

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        if hasattr(self, key):
            setattr(self, key, value)
        else:
            raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return self.__dataclass_fields__.keys()

    def values(self):
        return (getattr(self, k) for k in self.keys())

    # ── 项目列表管理 ──

    def add_project(self, project: str | Path) -> None:
        project = str(Path(project))
        self.projects.append(project)
        self.current_project = project
        self._dedupe_projects()

    def remove_project(self, project: str | Path) -> None:
        project = str(Path(project))
        if project in self.projects:
            self.projects.remove(project)
            if self.current_project == project:
                self.current_project = ""
        self._dedupe_projects()

    def _dedupe_projects(self) -> None:
        """删除不存在或重复的项目路径。"""
        self.projects = [str(Path(p)) for p in self.projects]
        cleaned: list[str] = []
        for p in self.projects:
            if p in cleaned:
                continue
            if not Path(p).exists() or p == "":
                continue
            cleaned.append(p)
        self.projects = cleaned

    @property
    def valid_projects(self) -> list[str]:
        self._dedupe_projects()
        return copy.deepcopy(self.projects)

    # ── 持久化 ──

    def save(self, file_path: str | Path | None = None) -> None:
        """将应用设置保存为 JSON。

        Args:
            file_path: JSON 文件路径。默认 ``ROOT / "SETTINGS.json"``。
        """
        from openly.core.constants import ROOT
        from openly.foundation.file_io import write_json

        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.json"
        self._dedupe_projects()
        write_json(str(file_path), asdict(self))
