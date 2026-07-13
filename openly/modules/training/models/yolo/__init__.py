"""YOLO 模型训练器 —— 按任务类型区分的训练器集合。

类层次：
- ``YoloModel`` — 基类，包含 train/val/predict/export 共用逻辑
- ``YoloDetect`` — 目标检测
- ``YoloClassify`` — 图像分类
- ``YoloSegment`` — 实例分割
- ``YoloKeypoints`` — 姿态估计（关键点）
- ``YoloOBB`` — 旋转框检测
- ``YoloRTDETR`` — RTDETR 检测
"""

from openly.modules.training.models.yolo.yolo_model import YoloModel
from openly.modules.training.models.yolo.yolo_detect import YoloDetect
from openly.modules.training.models.yolo.yolo_classify import YoloClassify
from openly.modules.training.models.yolo.yolo_segment import YoloSegment
from openly.modules.training.models.yolo.yolo_keypoints import YoloKeypoints
from openly.modules.training.models.yolo.yolo_obb import YoloOBB
from openly.modules.training.models.yolo.yolo_rtdetr import YoloRTDETR

__all__ = [
    "YoloModel",
    "YoloDetect",
    "YoloClassify",
    "YoloSegment",
    "YoloKeypoints",
    "YoloOBB",
    "YoloRTDETR",
]
