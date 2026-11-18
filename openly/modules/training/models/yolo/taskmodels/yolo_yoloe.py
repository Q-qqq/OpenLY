"""YOLOE 开放词汇分割训练器。

继承 ``YoloSegment``，标注与预测逻辑与实例分割相同；
项目任务名为 ``yoloe``，交给 ultralytics 前由参数层改写为 ``segment``。
模型为 ``.pt`` / ``.pth`` 时训练走微调；``slice=True`` 时数据集改为在线切片。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from openly.share import LOGGER
from openly.modules.training.models.yolo.taskmodels.yolo_segment import YoloSegment


class YoloYoloe(YoloSegment):
    """YOLOE 开放词汇分割训练器。

    预测结果提取与切片掩膜合并均沿用 ``YoloSegment``。
    """

    def _hook_engine_overrides(self, mode: str) -> dict[str, Any]:
        """按权重类型和切片开关选择 YOLOE 训练器。

        ``.pt`` / ``.pth`` 启动微调，把类名融入分类头。同时 ``slice=True`` 时
        仍走在线切片数据集。yaml 权重保持开放词汇训练器。

        Args:
            mode: ``train`` / ``val`` / ``predict``。

        Returns:
            传给 ultralytics 的自定义类字典。
        """
        sliced = bool(self.params.get("slice", False)) and self._hook_supports_sahi()
        if mode == "train" and self._is_pt_model():
            model_name = Path(self._resolved_model_path).name
            LOGGER.info(f"YOLOE 启动微调模式 model={model_name} slice={sliced}", show_popups=True)
            if sliced:
                from openly.modules.training.models.yolo.slice_segment import SliceYOLOEPESegTrainer
                return {"trainer": SliceYOLOEPESegTrainer}
            from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer
            return {"trainer": YOLOEPESegTrainer}

        if not sliced:
            return {}
        from openly.modules.training.models.yolo.slice_segment import (
            SliceSegmentPredictor,
            SliceSegmentValidator,
            SliceYOLOESegTrainer,
        )
        if mode == "train":
            return {"trainer": SliceYOLOESegTrainer}
        if mode == "val":
            return {"validator": SliceSegmentValidator}
        if mode == "predict":
            return {"predictor": SliceSegmentPredictor}
        return {}

    def _is_pt_model(self) -> bool:
        """当前解析后的模型是否为权重文件。"""
        return Path(self._resolved_model_path).suffix.lower() in {".pt", ".pth"}
