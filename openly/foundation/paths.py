"""路径工具模块 —— 项目相对路径解析。

所有函数接受设置对象作为显式参数，不读取全局变量。
"""

from __future__ import annotations

from pathlib import Path

from openly.shell.contracts.project_settings import ProjectSettings
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings


def get_experiment_path(
    proj_settings: ProjectSettings,
    exp_settings: ExperimentSettings | None = None,
    name: str = "",
) -> str:
    """获取实验目录的绝对路径。

    Args:
        proj_settings: 项目设置。
        exp_settings: 实验设置（用于获取当前实验名）。
        name: 可选，覆盖的实验名称。

    Returns:
        实验目录的绝对路径字符串。
    """
    project = proj_settings.name
    experiment = name if name else (exp_settings.name if exp_settings else "")
    return str(Path(project) / "experiments" / experiment)


def get_path_to_project(path: str, proj_settings: ProjectSettings) -> str:
    """将相对路径转换为项目的绝对路径。

    Args:
        path: 相对于项目根目录的相对路径。
        proj_settings: 项目设置（用于获取项目根目录 name 字段）。

    Returns:
        绝对路径字符串。
    """
    return str(Path(proj_settings.name) / path)


def remove_project_from_path(path: str, proj_settings: ProjectSettings) -> str:
    """将绝对路径转换为相对于项目根目录的路径。

    Args:
        path: 绝对路径。
        proj_settings: 项目设置。

    Returns:
        相对路径字符串（以 ``.`` 开头）。
    """
    return str(Path(path)).replace(proj_settings.name, ".")
