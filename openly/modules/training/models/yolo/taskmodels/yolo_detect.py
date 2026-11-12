"""YOLO 目标检测训练器。

继承 ``YoloModel`` 基类，使用默认钩子行为（detect 任务）。
``slice=True`` 时注入在线切片 Trainer / Validator / Predictor。
"""

from __future__ import annotations

from typing import Any

from openly.modules.training.contracts.yolo_utils import is_rtdetr_model
from openly.modules.training.models.yolo.model import YoloModel
from openly.modules.training.models.yolo.ultralytics import RTDETR, YOLO


class YoloDetect(YoloModel):
    """YOLO 目标检测训练器。

    使用 YOLO 模型进行目标检测任务的训练、验证、预测和导出。
    RT-DETR 与检测共用任务和框标签，按模型架构选择 ``RTDETR`` 与切片引擎。
    """

    def _hook_create_model(self, model_path: str, task: str) -> YOLO | RTDETR:
        """RT-DETR 权重或 yaml 使用 ``RTDETR`` 加载，其余走 YOLO。"""
        if is_rtdetr_model(model_path):
            return RTDETR(model_path)
        return super()._hook_create_model(model_path, task)

    def _active_model_path(self) -> str:
        """当前已解析的模型路径；组装配置前退回参数里的文件名。"""
        resolved = str(getattr(self, "_resolved_model_path", "") or "")
        if resolved:
            return resolved
        return str(self.params.get("model", "") or "")

    def _hook_engine_overrides(self, mode: str) -> dict[str, Any]:
        """``slice=True`` 时注入检测在线切片引擎。

        RT-DETR 与 YOLO 检测共用框标签，但解码器不同，切片后处理不能互换。

        Args:
            mode: ``train`` / ``val`` / ``predict``。

        Returns:
            传给 ultralytics 的自定义类字典。
        """
        if not self.params.get("slice", False) or not self._hook_supports_sahi():
            return {}
        if is_rtdetr_model(self._active_model_path()):
            from openly.modules.training.models.yolo.slice_rtdetr import (
                SliceRTDETRPredictor,
                SliceRTDETRTrainer,
                SliceRTDETRValidator,
            )

            engines = {
                "train": {"trainer": SliceRTDETRTrainer},
                "val": {"validator": SliceRTDETRValidator},
                "predict": {"predictor": SliceRTDETRPredictor},
            }
            return engines.get(mode, {})
        from openly.modules.training.models.yolo.slice_detect import (
            SliceDetectPredictor,
            SliceDetectTrainer,
            SliceDetectValidator,
        )

        if mode == "train":
            return {"trainer": SliceDetectTrainer}
        if mode == "val":
            return {"validator": SliceDetectValidator}
        if mode == "predict":
            return {"predictor": SliceDetectPredictor}
        return {}
