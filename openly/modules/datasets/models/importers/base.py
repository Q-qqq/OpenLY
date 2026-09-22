"""外部数据集解析器基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from openly.modules.datasets.models.importers.types import ParsedDataset
from openly.share import IMG_FORMATS


class BaseDatasetParser(ABC):
    """外部数据集解析器抽象基类。"""

    format_id: str = ""
    # 该解析器支持的项目任务类型（空表示不限制）
    supported_tasks: frozenset[str] = frozenset()

    def __init__(self, project_task: str) -> None:
        """初始化解析器。

        Args:
            project_task: 当前项目任务类型（detect / segment / classify 等）。
        """
        self.project_task = project_task

    def check_task_compatible(self) -> None:
        """校验当前项目任务是否与本解析器兼容。

        Raises:
            ValueError: 任务不兼容时。
        """
        if self.supported_tasks and self.project_task not in self.supported_tasks:
            allowed = "、".join(sorted(self.supported_tasks))
            raise ValueError(
                f"格式 {self.format_id} 不适用于当前任务「{self.project_task}」，"
                f"仅支持：{allowed}"
            )

    @abstractmethod
    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析外部数据集。

        Args:
            dataset_path: 数据集根路径。

        Returns:
            统一中间结构 ``ParsedDataset``。

        Raises:
            ValueError: 结构无效或任务不兼容。
        """
        ...

    @staticmethod
    def collect_images(directory: Path, recursive: bool = True) -> list[str]:
        """收集目录下的图像文件。

        Args:
            directory: 目标目录。
            recursive: 是否递归。

        Returns:
            图像绝对路径列表（已排序）。
        """
        if not directory.exists():
            return []
        pattern = "**/*" if recursive else "*"
        files: list[str] = []
        for p in directory.glob(pattern):
            if p.is_file() and p.suffix.lstrip(".").lower() in IMG_FORMATS:
                files.append(str(p.resolve()))
        return sorted(files)
