"""项目数据合约 —— ProjectSettings 与 ProjectEntry。

``ProjectSettings`` 定义单个项目的持久化配置字段；``ProjectEntry``
是项目列表的展示条目（路径 + 存在性 + 任务类型）。从
``openly.core.settings`` 迁移至项目管理模块 Contracts 层。

纯数据合约，无外部依赖注入。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any

from openly.share.enums.models import ModelType
from openly.share.enums.tasks import TaskType, parse_task_type


@dataclass
class ProjectSettings:
    """单个项目的设置。

    注意：``name`` 字段存储项目根目录路径（与旧代码兼容）。
    """

    name: str = ""
    time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    save_time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    task: TaskType = TaskType.DETECT
    model: ModelType = ModelType.YOLO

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
        return root / "dataset.yaml" if self.task != TaskType.CLASSIFY else root

    @property
    def slice_dataset_path(self) -> Path:
        return Path(self.name) / "data" / "slice_data" / "dataset.yaml"

    # ── 持久化 ──

    def save(self) -> None:
        """将项目设置保存到 ``{name}/SETTINGS.json``。"""
        import time

        from openly.share.file_io import write_json

        self.save_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        file_path = Path(self.name) / "SETTINGS.json"
        write_json(str(file_path), asdict(self))

    @classmethod
    def load(cls, project_path: str | Path) -> ProjectSettings:
        """从 ``{project_path}/SETTINGS.json`` 加载项目设置。

        如果文件不存在或字段缺失，创建并返回默认设置。

        Args:
            project_path: 项目根目录路径。

        Returns:
            加载或新建的 ProjectSettings 实例。
        """
        from openly.share.file_io import read_json, write_json

        project_path = Path(project_path)
        file_path = project_path / "SETTINGS.json"
        settings = cls(name=str(project_path))

        if not file_path.exists():
            write_json(str(file_path), asdict(settings))
            return settings

        data = read_json(str(file_path))

        # 仅应用已声明字段，枚举字段自动转换
        field_names = {f.name for f in fields(settings)}
        for k, v in data.items():
            if k in field_names:
                if k == "model" and isinstance(v, str):
                    v = ModelType(v)
                elif k == "task" and isinstance(v, str):
                    v = parse_task_type(v)
                setattr(settings, k, v)
        settings.name = str(project_path)
        return settings


@dataclass(frozen=True)
class ProjectEntry:
    """项目列表展示条目。

    Attributes:
        path: 项目根目录路径。
        exists: 路径在磁盘上是否存在。
        task: ``SETTINGS.json`` 中的规范任务名；路径失效或无法读取时为 None。
    """

    path: str
    exists: bool
    task: str | None = None
