"""数据集格式导出器注册表。"""

from __future__ import annotations

from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.coco_writer import CocoExporter
from openly.modules.datasets.models.exporters.hk_writer import HkExporter
from openly.modules.datasets.models.exporters.png_writer import PngExporter
from openly.modules.datasets.models.exporters.voc_writer import VocExporter
from openly.modules.datasets.models.exporters.yolo_writer import YoloExporter
from openly.modules.datasets.models.importers.types import DatasetFormat

_EXPORTER_MAP: dict[str, type[BaseDatasetExporter]] = {
    DatasetFormat.YOLO.value: YoloExporter,
    DatasetFormat.COCO.value: CocoExporter,
    DatasetFormat.VOC.value: VocExporter,
    DatasetFormat.PNG.value: PngExporter,
    DatasetFormat.HK.value: HkExporter,
}

# 界面显示名 → 格式 id（与加载弹窗一致）
FORMAT_LABELS: dict[str, str] = {
    "YOLO": DatasetFormat.YOLO.value,
    "COCO": DatasetFormat.COCO.value,
    "VOC": DatasetFormat.VOC.value,
    "PNG": DatasetFormat.PNG.value,
    "HK": DatasetFormat.HK.value,
}


def get_exporter(fmt: str, project_task: str) -> BaseDatasetExporter:
    """按格式创建导出器。

    Args:
        fmt: 格式标识（yolo / coco / voc / png / hk）。
        project_task: 当前项目任务类型。

    Returns:
        导出器实例。

    Raises:
        ValueError: 未知格式。
    """
    key = fmt.lower().strip()
    cls = _EXPORTER_MAP.get(key)
    if cls is None:
        raise ValueError(f"不支持的数据集格式 format={fmt}")
    return cls(project_task)


def formats_for_task(project_task: str) -> list[str]:
    """返回当前任务可用的格式界面标签列表。

    Args:
        project_task: 项目任务类型。

    Returns:
        如 ``["YOLO", "HK"]``。
    """
    labels: list[str] = []
    for label, fmt in FORMAT_LABELS.items():
        exporter_cls = _EXPORTER_MAP[fmt]
        tasks = exporter_cls.supported_tasks
        if not tasks or project_task in tasks:
            labels.append(label)
    return labels
