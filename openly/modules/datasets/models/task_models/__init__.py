"""任务模型注册表与导出。

任务别名与 ``openly.share.enums.tasks.TASK_ALIASES`` /
``tools.registry.TOOL_MAP`` 对齐。
通过 ``TASK_MODEL_MAP`` 将任务类型字符串映射到对应的模型类。
"""

from __future__ import annotations

from openly.modules.datasets.models.task_models.base_task_model import BaseTaskModel
from openly.modules.datasets.models.task_models.yolo_task_model import YoloTaskModel
from openly.modules.datasets.models.task_models.yolo_detect_task_model import YoloDetectTaskModel
from openly.modules.datasets.models.task_models.detect_task_model import DetectTaskModel
from openly.modules.datasets.models.task_models.segment_task_model import SegmentTaskModel
from openly.modules.datasets.models.task_models.yoloe_task_model import YoloeTaskModel
from openly.modules.datasets.models.task_models.semantic_task_model import SemanticTaskModel
from openly.modules.datasets.models.task_models.keypoint_task_model import KeypointTaskModel
from openly.modules.datasets.models.task_models.obb_task_model import ObbTaskModel
from openly.modules.datasets.models.task_models.classify_task_model import ClassifyTaskModel

# 规范任务名 → 模型类（别名由 canonical_task 收口）
TASK_MODEL_MAP: dict[str, type[BaseTaskModel]] = {
    "detect": DetectTaskModel,
    "segment": SegmentTaskModel,
    "yoloe": YoloeTaskModel,
    "semantic": SemanticTaskModel,
    "obb": ObbTaskModel,
    "pose": KeypointTaskModel,
    "classify": ClassifyTaskModel,
}

__all__ = [
    "BaseTaskModel",
    "YoloTaskModel",
    "YoloDetectTaskModel",
    "DetectTaskModel",
    "SegmentTaskModel",
    "YoloeTaskModel",
    "SemanticTaskModel",
    "KeypointTaskModel",
    "ObbTaskModel",
    "ClassifyTaskModel",
    "TASK_MODEL_MAP",
]
