"""应用级全局设置数据实体 —— AppSettings。

定义应用级持久化配置字段。从 ``openly.core.settings`` 迁移至
应用外壳 Contracts 层。

纯数据合约，自行处理 JSON 持久化。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openly.share import __version__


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
        language: 界面语言码（"zh_CN" 或 "en"）。
    """

    version: str = __version__
    projects: list[str] = field(default_factory=list)
    current_project: str = ""
    default_dir: str = "C://"
    default_file: str = "C://"
    style: str = "technology"
    language: str = "zh_CN"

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
        """注册项目，并把它排到列表首位。

        新建项目和打开项目都经过这里：最近使用的项目始终在最前，
        下次打开项目管理对话框时可直接双击首项。已有记录必须先剔除
        再插入首位 —— 若只追加，``dedupe_projects`` 会保留旧位置，
        顺序不会变化。

        Args:
            project: 项目根目录路径。
        """
        project = str(Path(project))
        self.projects = [
            p for p in self.projects if str(p).strip() and str(Path(p)) != project
        ]
        self.projects.insert(0, project)
        self.current_project = project
        self.dedupe_projects()

    def remove_project(self, project: str | Path) -> None:
        project = str(Path(project))
        if project in self.projects:
            self.projects.remove(project)
            if self.current_project == project:
                self.current_project = ""
        self.dedupe_projects()

    def dedupe_projects(self) -> None:
        """删除重复和空的项目路径。

        这里只做去重和空值清理，**不**校验磁盘存在性：路径临时失效
        （移动硬盘未挂载、网络盘断开等）时若静默丢弃，用户会永久
        丢失项目记录。失效路径保留在列表中，由视图层禁用展示并
        允许用户手动清理。
        """
        self.projects = [str(Path(p)) for p in self.projects if str(p).strip()]
        cleaned: list[str] = []
        for p in self.projects:
            if p in cleaned:
                continue
            cleaned.append(p)
        self.projects = cleaned

    @property
    def all_projects(self) -> list[str]:
        """所有项目路径（去重，包含磁盘上已失效的路径）。"""
        self.dedupe_projects()
        return copy.deepcopy(self.projects)

    @property
    def valid_projects(self) -> list[str]:
        """磁盘上仍存在的项目路径。"""
        self.dedupe_projects()
        return [p for p in self.projects if Path(p).exists()]

