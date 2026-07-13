"""YOLO RTDETR 训练器。

重写模型创建钩子以使用 RTDETR 类而非 YOLO 类。
"""

from __future__ import annotations

from ultralytics import RTDETR, YOLO

from openly.modules.training.models.yolo.yolo_model import YoloModel


class YoloRTDETR(YoloModel):
    """RTDETR 目标检测训练器。

    RTDETR 使用 ``ultralytics.RTDETR`` 类创建模型，
    预测结果格式与 YOLO detect 一致。
    """

    def _hook_create_model(self, model_path: str, task: str) -> RTDETR:
        """RTDETR 使用 RTDETR 类加载模型。"""
        return RTDETR(model_path)
