"""YOLO 目标检测训练器。

继承 ``YoloModel`` 基类，使用默认钩子行为（detect 任务）。
"""

from __future__ import annotations

from openly.modules.training.models.yolo.yolo_model import YoloModel
from openly.modules.training.models.yolo.ultralytics.models.rtdetr.model import RTDETR


class YoloDetect(YoloModel):
    """YOLO 目标检测训练器。

    使用 YOLO 模型进行目标检测任务的训练、验证、预测和导出。
    """
    def _hook_create_model(self, model_path: str, task: str) -> RTDETR:
        """RTDETR 使用 RTDETR 类加载模型。"""
        if task == "rt-detr":
            return RTDETR(model_path)
        return super()._hook_create_model(model_path, task)
