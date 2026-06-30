"""任务模型注册表与导出。

模式对齐 ``annotation_panel.py`` 中的 ``_TOOL_MAP``。
通过 ``TASK_MODEL_MAP`` 将任务类型字符串映射到对应的模型类。
"""

from __future__ import annotations

from openly.modules.datasets.models.task_models.base import BaseTaskModel
from openly.modules.datasets.models.task_models.yolo import YoloTaskModel
from openly.modules.datasets.models.task_models.detect import DetectTaskModel
from openly.modules.datasets.models.task_models.segment import SegmentTaskModel
from openly.modules.datasets.models.task_models.keypoint import KeypointTaskModel
from openly.modules.datasets.models.task_models.obb import ObbTaskModel
from openly.modules.datasets.models.task_models.classify import ClassifyTaskModel

# ── 任务类型 → 模型类注册表 ──
TASK_MODEL_MAP: dict[str, type[BaseTaskModel]] = {
    "detect": DetectTaskModel,
    "v5detect": DetectTaskModel,
    "rt-detr": DetectTaskModel,
    "segment": SegmentTaskModel,
    "v5segment": SegmentTaskModel,
    "obb": ObbTaskModel,
    "pose": KeypointTaskModel,
    "classify": ClassifyTaskModel,
}

__all__ = [
    "BaseTaskModel",
    "YoloTaskModel",
    "DetectTaskModel",
    "SegmentTaskModel",
    "KeypointTaskModel",
    "ObbTaskModel",
    "ClassifyTaskModel",
    "TASK_MODEL_MAP",
]
