"""外部数据集解析器注册表。"""

from __future__ import annotations

from pathlib import Path

from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.coco_parser import CocoParser
from openly.modules.datasets.models.importers.hk_parser import HkParser
from openly.modules.datasets.models.importers.png_parser import PngParser
from openly.modules.datasets.models.importers.task_compat import (
    DatasetTaskMismatchError,
    check_parsed_dataset_task,
    task_display_name,
)
from openly.modules.datasets.models.importers.types import DatasetFormat, ParsedDataset
from openly.modules.datasets.models.importers.voc_parser import VocParser
from openly.modules.datasets.models.importers.yolo_parser import YoloParser

_PARSER_MAP: dict[str, type[BaseDatasetParser]] = {
    DatasetFormat.YOLO.value: YoloParser,
    DatasetFormat.COCO.value: CocoParser,
    DatasetFormat.VOC.value: VocParser,
    DatasetFormat.PNG.value: PngParser,
    DatasetFormat.HK.value: HkParser,
}

__all__ = [
    "BaseDatasetParser",
    "CocoParser",
    "DatasetFormat",
    "DatasetTaskMismatchError",
    "HkParser",
    "ParsedDataset",
    "PngParser",
    "VocParser",
    "YoloParser",
    "check_parsed_dataset_task",
    "get_parser",
    "parse_dataset",
    "task_display_name",
]


def get_parser(fmt: str, project_task: str) -> BaseDatasetParser:
    """按格式创建解析器。

    Args:
        fmt: 格式标识（yolo / coco / voc / png / hk）。
        project_task: 当前项目任务类型。

    Returns:
        解析器实例。

    Raises:
        ValueError: 未知格式。
    """
    key = fmt.lower().strip()
    cls = _PARSER_MAP.get(key)
    if cls is None:
        raise ValueError(f"不支持的数据集格式 format={fmt}")
    return cls(project_task)


def parse_dataset(
    dataset_path: str | Path,
    fmt: str,
    project_task: str,
) -> ParsedDataset:
    """解析外部数据集的便捷入口。

    Args:
        dataset_path: 数据集根路径。
        fmt: 格式标识。
        project_task: 当前项目任务类型。

    Returns:
        ``ParsedDataset``。
    """
    return get_parser(fmt, project_task).parse(dataset_path)
