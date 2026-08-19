"""训练模型层 —— 使用 ultralytics 原生 callbacks/threaded/TryExcept。

薄包装 ultralytics YOLO/RTDETR，不重新发明回调机制。

类层次：
- ``TrainModel`` — 训练模型抽象基类（路径、配置、信号桥接）
- ``YoloModel`` — YOLO 模型基类（train/val/predict/export 共用逻辑）
- ``YoloDetect`` / ``YoloClassify`` / ``YoloSegment`` / ``YoloKeypoints`` / ``YoloOBB`` / ``YoloRTDETR`` — 任务训练器
"""

from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.yolo.yolo_model import YoloModel
from openly.modules.training.models.yolo.yolo_detect import YoloDetect
from openly.modules.training.models.yolo.yolo_classify import YoloClassify
from openly.modules.training.models.yolo.yolo_segment import YoloSegment
from openly.modules.training.models.yolo.yolo_semantic import YoloSemantic
from openly.modules.training.models.yolo.yolo_keypoints import YoloKeypoints
from openly.modules.training.models.yolo.yolo_obb import YoloOBB
from openly.modules.training.models.slice_results import SliceResults

# 任务名 → 训练器类的映射
YOLO_TRAINER_MAP: dict[str, type[YoloModel]] = {
    "detect": YoloDetect,
    "classify": YoloClassify,
    "segment": YoloSegment,
    "semantic": YoloSemantic,
    "pose": YoloKeypoints,
    "obb": YoloOBB,
    "rt_detr": YoloDetect,  # TODO: RTDETR 训练器
}


def create_yolo_trainer(task: str = "detect") -> YoloModel:
    """根据任务类型创建对应的 YOLO 训练器。

    Args:
        task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。

    Returns:
        对应任务的 YoloModel 子类实例。
    """
    trainer_cls = YOLO_TRAINER_MAP.get(task, YoloDetect)
    return trainer_cls()


__all__ = [
    "TrainModel",
    "YoloModel",
    "YoloDetect",
    "YoloClassify",
    "YoloSegment",
    "YoloSemantic",
    "YoloKeypoints",
    "YoloOBB",
    "SliceResults",
    "YOLO_TRAINER_MAP",
    "create_yolo_trainer",
]
