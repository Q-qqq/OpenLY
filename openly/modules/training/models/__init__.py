"""训练模型层 —— 使用 ultralytics 原生 callbacks/threaded/TryExcept。

薄包装 ultralytics YOLO/RTDETR，不重新发明回调机制。

类层次：
- ``TrainModel`` — 训练模型抽象基类（路径、配置、信号桥接）
- ``YoloModel`` — YOLO 编排基类（``yolo/model.py`` + ``yolo/mixins/``）
- ``YoloDetect`` / ``YoloClassify`` / ``YoloSegment`` / ``YoloSemantic`` /
  ``YoloKeypoints`` / ``YoloOBB`` — 任务训练器（``yolo/taskmodels/``）
"""

from __future__ import annotations

from openly.share.enums.tasks import canonical_task
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.training_session import TrainingRunSession
from openly.modules.training.models.yolo.model import YoloModel
from openly.modules.training.models.yolo.taskmodels import (
    YoloClassify,
    YoloDetect,
    YoloKeypoints,
    YoloOBB,
    YoloSegment,
    YoloSemantic,
    YoloYoloe,
)
from openly.modules.training.models.slice_results import SliceResults
from openly.modules.training.models.slice_utils import get_sahi_slices

# 规范任务名 → 训练器类（别名由 canonical_task 收口）
YOLO_TRAINER_MAP: dict[str, type[YoloModel]] = {
    "detect": YoloDetect,
    "classify": YoloClassify,
    "segment": YoloSegment,
    "yoloe": YoloYoloe,
    "semantic": YoloSemantic,
    "pose": YoloKeypoints,
    "obb": YoloOBB,
}


def create_yolo_trainer(task: str = "detect") -> YoloModel:
    """根据任务类型创建对应的 YOLO 训练器。

    Args:
        task: 任务类型或历史别名（detect / classify / segment / pose / obb 等）。

    Returns:
        对应任务的 YoloModel 子类实例。
    """
    resolved = canonical_task(task)
    trainer_cls = YOLO_TRAINER_MAP.get(resolved, YoloDetect)
    trainer = trainer_cls()
    # 供新建实验默认参数对齐项目任务（见 TrainModel._make_default_params）
    trainer._project_task = resolved
    return trainer


__all__ = [
    "TrainModel",
    "TrainingRunSession",
    "YoloModel",
    "YoloDetect",
    "YoloClassify",
    "YoloSegment",
    "YoloYoloe",
    "YoloSemantic",
    "YoloKeypoints",
    "YoloOBB",
    "SliceResults",
    "get_sahi_slices",
    "YOLO_TRAINER_MAP",
    "create_yolo_trainer",
]
