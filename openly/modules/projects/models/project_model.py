"""项目管理纯 Python 模型。

无 Qt 依赖。管理项目列表的验证和操作。
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field

from ultralytics.utils import yaml_load

from openly.core.constants import __version__


@dataclass
class ProjectInfo:
    """项目信息数据结构。"""

    path: str
    name: str = ""
    task: str = "detect"
    exists: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            self.name = Path(self.path).name
        self.exists = Path(self.path).exists()


@dataclass
class ProjectListModel:
    """项目列表的纯数据模型。

    管理项目路径集合，提供 CRUD 操作和验证。
    """

    projects: list[str] = field(default_factory=list)
    current_project: str = ""

    def add(self, project: str) -> None:
        """添加项目到列表。

        Args:
            project: 项目根目录路径。
        """
        project = str(Path(project))
        if project not in self.projects:
            self.projects.append(project)
        self.current_project = project

    def remove(self, project: str) -> None:
        """从列表移除项目。

        Args:
            project: 项目根目录路径。
        """
        project = str(Path(project))
        if project in self.projects:
            self.projects.remove(project)
        if self.current_project == project:
            self.current_project = ""

    def clean(self) -> None:
        """清理不存在的或重复的项目。"""
        self.projects = [str(Path(p)) for p in self.projects]
        cleaned: list[str] = []
        for p in self.projects:
            if p in cleaned:
                continue
            if not Path(p).exists() or p == "":
                continue
            cleaned.append(p)
        self.projects = cleaned

    def get_valid(self) -> list[str]:
        """返回有效（存在且不重复）的项目列表。"""
        self.clean()
        return list(self.projects)

    def find(self, project: str) -> int:
        """查找项目索引，不存在则返回 -1。"""
        project = str(Path(project))
        try:
            return self.projects.index(project)
        except ValueError:
            return -1


# ═══════════════════════════════════════════════════════════
# 项目路径验证（纯 Python，由 ViewModel 调用）
# ═══════════════════════════════════════════════════════════

def check_project(project_path: str | Path) -> tuple[bool, str]:
    """核查项目路径是否为有效的 OpenLY 项目。

    在 APP/Utils/__init__.py 版本的基础上改为返回 (结果, 消息)，
    由 ViewModel/View 层负责显示 UI 反馈。

    Args:
        project_path: 项目根目录路径。

    Returns:
        ``(is_valid, message)`` 元组。
    """
    project_path = Path(project_path)
    settings_path = project_path / "SETTINGS.yaml"

    # 检测存在
    if not project_path.exists() or not settings_path.exists():
        return False, "项目不存在"

    # 检测是否项目路径
    proj_data = yaml_load(settings_path)
    if proj_data.get("current_experiment", None) is None:
        return False, "项目参数缺失，该项目可能不是 OpenLY 项目"

    # 检测版本
    version = proj_data.get("version", "")
    if not version or version.split(":")[0] != __version__.split(":")[0]:
        return False, "软件版本错误"

    return True, ""
