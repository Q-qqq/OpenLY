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
        """分割任务使用 Greedy-NMM + mask 并集（与 detect 同一套合并）。"""
        return SliceResults.concate(slice_results, ori_w, ori_h)

    def _hook_engine_overrides(self, mode: str) -> dict[str, Any]:
        """``slice=True`` 时注入分割在线切片引擎。

        分割项目可以把训练任务改成 detect（含 RT-DETR 模型）。此时走检测切片引擎，
        避免 ``SliceSegmentTrainer`` 强制 ``task=segment`` 并用分割损失训检测头。

        预测和验证不能看 schema 里的 ``task``：该字段只属于训练参数，加载
        预测配置时会先被重置成默认 ``detect``，而预测 JSON 又不保存它。
        分割权重的输出是 ``((boxes, proto), raw)``，交给检测预测器后 NMS
        只会拆开一层，剩下的元组没有 ``shape``。这里改按权重自身的任务选择。

        Args:
            mode: ``train`` / ``val`` / ``predict``。

        Returns:
            传给 ultralytics 的自定义类字典。
        """
        task = self._slice_engine_task(mode)
        if task == "detect":
            return super()._hook_engine_overrides(mode)
        if not self.params.get("slice", False) or not self._hook_supports_sahi():
            return {}
        from openly.modules.training.models.yolo.slice_segment import (
            SliceSegmentPredictor,
            SliceSegmentTrainer,
            SliceSegmentValidator,
        )

        if mode == "train":
            return {"trainer": SliceSegmentTrainer}
        if mode == "val":
            return {"validator": SliceSegmentValidator}
        if mode == "predict":
            return {"predictor": SliceSegmentPredictor}
        return {}

    def _slice_engine_task(self, mode: str) -> str:
        """决定这次切片该用检测引擎还是分割引擎。

        训练看参数里的任务：分割项目允许改成检测再训练。
        预测和验证看已加载模型的 ``task``，读不到时回退项目任务。
        预测参数会把 schema 里的任务重置成 ``detect``，不能用它选后处理。

        Args:
            mode: ``train`` / ``val`` / ``predict``。

        Returns:
            ``detect`` 或权重/项目上的任务名。
        """
        if mode == "train":
            return str(self.params.get("task", "segment") or "segment")
        # 已加载模型的 task 与输出格式一致；预测参数里的 task 常被重置成 detect
        loaded = str(getattr(self, "_weight_task", "") or "").strip()
        if loaded:
            return loaded
        return str(getattr(self, "_project_task", "") or "segment")
