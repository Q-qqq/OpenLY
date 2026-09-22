"""YOLO 实例分割训练器。

重写 SAHI 切片合并策略以适配分割任务（mask 合并），
并重写预测结果提取以包含 segmentation 数据。
"""

from __future__ import annotations

from typing import Any

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Bboxes

from openly.modules.training.models.yolo.taskmodels.yolo_detect import YoloDetect
from openly.modules.training.models.slice_results import SliceResults


class YoloSegment(YoloDetect):
    """YOLO 实例分割训练器。

    分割任务与检测共享大部分逻辑，差异在于 SAHI 预测时
    提取分割多边形并使用 ``concate()`` 合并策略。
    """

    def _hook_extract_prediction(self, result) -> AnnotationInstances:
        """从预测结果中提取 boxes + segments。"""
        boxes = result.boxes.xyxyn if result.boxes is not None else None
        if boxes is None:
            raise SyntaxError("预测结果中无检测框数据")

        boxes_list = AnnotationInstances._array_to_boxes(
            boxes, cls=result.boxes.cls, conf=result.boxes.conf,
        )
        segments = (
            AnnotationInstances._array_to_segments(
                result.masks.xyn,
                cls=result.boxes.cls, conf=result.boxes.conf,
            )
            if result.masks is not None else None
        )
        return AnnotationInstances(
            bboxes=Bboxes(boxes_list) if boxes_list else None,
            segments=segments,
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _hook_extract_slice_segments(self, result) -> Any:
        """分割任务提取 masks.xy 作为切片分割多边形。"""
        return result.masks.xy if result.masks is not None else None

    def _hook_sahi_concat(
        self, slice_results: list[SliceResults], ori_w: int, ori_h: int,
    ) -> SliceResults:
        """分割任务使用 segment→mask→NMS→merge 策略。"""
        return SliceResults.concate(slice_results, ori_w, ori_h)
