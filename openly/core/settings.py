"""OpenLY 设置数据类模块。

纯 Python 数据类，不依赖 Qt。所有 YAML 持久化由 SettingsRepository 处理。
提供 __getitem__/__setitem__ 以兼容旧 dict 式访问中的过渡期。
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from openly.core.constants import __version__


# ── 基础设置数据类 ──────────────────────────────────────────────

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


@dataclass
class ProjectSettings:
    """单个项目的设置。

    注意：``name`` 字段存储项目根目录路径（与旧代码兼容）。
    """

    name: str = ""
    version: str = __version__
    time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    save_time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    experiments: list[str] = field(default_factory=list)
    current_experiment: str = ""
    init_task: str = "detect"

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

    # ── 派生路径属性 ──

    @property
    def dataset(self) -> Path:
        root = Path(self.name) / "data" / "dataset"
        return root / "dataset.yaml" if self.init_task != "classify" else root

    @property
    def slice_dataset_path(self) -> Path:
        return Path(self.name) / "data" / "slice_data" / "dataset.yaml"

    # ── 实验列表管理 ──

    def add_experiment(self, experiment: str) -> None:
        if experiment not in self.experiments:
            self.experiments.append(experiment)

    def remove_experiment(self, experiment: str) -> None:
        if experiment in self.experiments:
            self.experiments.remove(experiment)
            if self.current_experiment == experiment:
                self.current_experiment = ""

    def rename_experiment(self, old_name: str, new_name: str) -> None:
        if old_name in self.experiments:
            idx = self.experiments.index(old_name)
            self.experiments[idx] = new_name
            if self.current_experiment == old_name:
                self.current_experiment = new_name

    def check_experiments(self) -> None:
        """移除不存在的实验。"""
        experiments_path = Path(self.name) / "experiments"
        checked: list[str] = []
        for exp in self.experiments:
            if exp in checked:
                continue
            if (experiments_path / exp).exists():
                checked.append(exp)
        self.experiments = checked

    @property
    def valid_experiments(self) -> list[str]:
        self.check_experiments()
        return copy.deepcopy(self.experiments)


@dataclass
class ExperimentSettings:
    """单个实验的设置。

    注意：路径属性依赖 ``proj_settings`` 注入，以避免全局变量。
    """

    name: str = ""
    version: str = __version__
    time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    save_time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    task: str = "detect"
    description: str = "暂无描述"
    confusion: list[str] = field(default_factory=list)
    slice: bool = False
    level: str = "初学者"

    # 非持久化引用，由 SettingsRepository 注入
    _proj_settings: ProjectSettings | None = field(default=None, repr=False, compare=False)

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

    # ── 派生路径属性 ──

    @property
    def proj_root(self) -> Path:
        return Path(self._proj_settings.name) if self._proj_settings else Path(".")

    @property
    def path(self) -> Path:
        return self.proj_root / "experiments" / self.name

    @property
    def loss_path(self) -> Path:
        return self.path / "metrics" / "loss.csv"

    @property
    def pr_path(self) -> Path:
        return self.path / "metrics" / "PR.csv"

    @property
    def map_path(self) -> Path:
        return self.path / "metrics" / "map.csv"

    @property
    def confusion_path(self) -> Path:
        return self.path / "metrics" / "Confusion_Matrix_Imfiles.yaml"

    @property
    def train_cfg_path(self) -> Path:
        return self.path / "cfgs" / "train_cfg.yaml"

    @property
    def val_cfg_path(self) -> Path:
        return self.path / "cfgs" / "val_cfg.yaml"

    @property
    def predict_cfg_path(self) -> Path:
        return self.path / "cfgs" / "predict_cfg.yaml"

    def get_pred_path(self, im_file: str | Path) -> Path:
        im_name = Path(im_file).stem
        return self.path / "labels" / f"{im_name}.txt"

    def set_description(self, des: str) -> None:
        self.description = des

    # ── 绑定项目设置 ──

    def bind_project(self, proj_settings: ProjectSettings) -> None:
        """注入项目设置引用，用于解析实验路径。"""
        self._proj_settings = proj_settings
