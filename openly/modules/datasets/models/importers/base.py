"""外部数据集解析器基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from openly.modules.datasets.models.importers.task_compat import (
    DatasetTaskMismatchError,
    check_parsed_dataset_task,
    task_display_name,
)
from openly.modules.datasets.models.importers.types import ParsedDataset
from openly.share import IMG_FORMATS, LOGGER
from openly.share.enums.tasks import canonical_task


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
        # 统一规范为注册表使用的任务名，避免别名（如 keypoints → pose）导致比较失效
        self.project_task = canonical_task(project_task)

    def check_task_compatible(self) -> None:
        """校验当前项目任务是否与本解析器兼容。

        Raises:
            ValueError: 任务不兼容时。
        """
        if not self.supported_tasks:
            return
        allowed = {canonical_task(t) for t in self.supported_tasks}
        if self.project_task not in allowed:
            names = "、".join(task_display_name(t) for t in sorted(allowed))
            raise ValueError(
                f"格式 {self.format_id} 不适用于当前任务"
                f"「{task_display_name(self.project_task)}」，仅支持：{names}"
            )

    def finalize(self, parsed: ParsedDataset, declared_task: str = "") -> ParsedDataset:
        """解析收尾：校验数据集实际任务与项目任务是否一致。

        子类在 ``parse`` 返回前调用本方法，确保标注几何与项目任务匹配。

        Args:
            parsed: 原始解析结果。
            declared_task: 数据集自身声明的任务（如 YOLO yaml 的 task 字段）。

        Returns:
            校验通过（已回写 ``task``）的解析结果。

        Raises:
            ValueError: 数据集任务与项目任务不一致时。
        """
        err = check_parsed_dataset_task(self.project_task, parsed, declared_task)
        if err:
            LOGGER.warning(
                f"数据集任务校验失败 format={self.format_id} "
                f"project_task={self.project_task} dataset_task={parsed.task} "
                f"path={parsed.path}"
            )
            raise DatasetTaskMismatchError(err)
        return parsed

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
