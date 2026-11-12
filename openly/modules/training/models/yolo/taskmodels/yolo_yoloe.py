"""YOLOE 开放词汇分割训练器。

继承 ``YoloSegment``，标注与预测逻辑与实例分割相同；
项目任务名为 ``yoloe``，交给 ultralytics 前由参数层改写为 ``segment``。
``slice=True`` 时 train/val 注入 ``SliceYOLOESegTrainer``，predict 用分割切片预测器。
"""

from __future__ import annotations

from typing import Any

from openly.modules.training.models.yolo.taskmodels.yolo_segment import YoloSegment


class YoloYoloe(YoloSegment):
    """YOLOE 开放词汇分割训练器。

    预测结果提取与切片掩膜合并均沿用 ``YoloSegment``。
    """

    def _hook_engine_overrides(self, mode: str) -> dict[str, Any]:
        """``slice=True`` 时注入 YOLOE 切片训练器与分割切片验证/预测器。

        Args:
            mode: ``train`` / ``val`` / ``predict``。

        Returns:
            传给 ultralytics 的自定义类字典。
        """
        if not self.params.get("slice", False) or not self._hook_supports_sahi():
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
