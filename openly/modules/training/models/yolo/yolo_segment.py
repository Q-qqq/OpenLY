"""YOLO 实例分割训练器。

重写 SAHI 切片合并策略以适配分割任务（mask 合并）。
"""

from __future__ import annotations

from typing import Any

from openly.modules.training.models.yolo.yolo_model import YoloModel
from openly.modules.training.models.slice_results import SliceResults


class YoloSegment(YoloModel):
    """YOLO 实例分割训练器。

    分割任务与检测共享大部分逻辑，差异在于 SAHI 预测时
    提取分割多边形并使用 ``concate()`` 合并策略。
    """

    def _hook_extract_slice_segments(self, result) -> Any:
        """分割任务提取 masks.xy 作为切片分割多边形。"""
        return result.masks.xy if result.masks is not None else None

    def _hook_sahi_concat(
        self, slice_results: list[SliceResults], ori_w: int, ori_h: int,
    ) -> SliceResults:
        """分割任务使用 segment→mask→NMS→merge 策略。"""
        return SliceResults.concate(slice_results, ori_w, ori_h)
