"""YOLO 模型训练器 —— 按任务类型区分的训练器集合。

类层次：
- ``YoloModel`` — 基类，包含 train/val/predict/export 共用逻辑
- ``YoloDetect`` — 目标检测
- ``YoloClassify`` — 图像分类
- ``YoloSegment`` — 实例分割
- ``YoloKeypoints`` — 姿态估计（关键点）
- ``YoloOBB`` — 旋转框检测
"""

from __future__ import annotations

import sys
from pathlib import Path

# vendored ultralytics 内部使用 ``from ultralytics.xxx`` 绝对导入，
# 必须在加载该包之前把其所在目录加入 sys.path。
# 放在本文件（父包）而非 ultralytics/__init__.py，避免改动第三方源码。
_vendored_parent = str(Path(__file__).resolve().parent)
if _vendored_parent not in sys.path:
    sys.path.insert(0, _vendored_parent)

from openly.modules.training.models.yolo.yolo_model import YoloModel
from openly.modules.training.models.yolo.yolo_detect import YoloDetect
from openly.modules.training.models.yolo.yolo_classify import YoloClassify
from openly.modules.training.models.yolo.yolo_segment import YoloSegment
from openly.modules.training.models.yolo.yolo_keypoints import YoloKeypoints
from openly.modules.training.models.yolo.yolo_obb import YoloOBB

__all__ = [
    "YoloModel",
    "YoloDetect",
    "YoloClassify",
    "YoloSegment",
    "YoloKeypoints",
    "YoloOBB",
]
