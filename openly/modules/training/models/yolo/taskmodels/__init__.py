"""YOLO 按任务区分的训练器。"""

from __future__ import annotations

from openly.modules.training.models.yolo.taskmodels.yolo_detect import YoloDetect
from openly.modules.training.models.yolo.taskmodels.yolo_classify import YoloClassify
from openly.modules.training.models.yolo.taskmodels.yolo_segment import YoloSegment
from openly.modules.training.models.yolo.taskmodels.yolo_yoloe import YoloYoloe
from openly.modules.training.models.yolo.taskmodels.yolo_keypoints import YoloKeypoints
from openly.modules.training.models.yolo.taskmodels.yolo_obb import YoloOBB
from openly.modules.training.models.yolo.taskmodels.yolo_semantic import YoloSemantic

__all__ = [
    "YoloDetect",
    "YoloClassify",
    "YoloSegment",
    "YoloYoloe",
    "YoloKeypoints",
    "YoloOBB",
    "YoloSemantic",
]
