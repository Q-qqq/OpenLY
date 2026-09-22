"""YOLO 姿态估计（关键点检测）训练器。

重写预测结果提取钩子以处理关键点数据。
"""

from __future__ import annotations

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Bboxes

from openly.modules.training.models.yolo.taskmodels.yolo_detect import YoloDetect


class YoloKeypoints(YoloDetect):
    """YOLO 姿态估计训练器。

    关键点任务在预测结果中额外提取 keypoints 字段，
    其他逻辑与检测任务一致。
    """

    def _hook_extract_prediction(self, result) -> AnnotationInstances:
        """从预测结果中提取 boxes + keypoints（含可见性）。"""
        boxes = result.boxes.xyxyn if result.boxes is not None else None
        if boxes is None:
            raise SyntaxError("预测结果中无检测框数据")

        boxes_list = AnnotationInstances._array_to_boxes(
            boxes, cls=result.boxes.cls, conf=result.boxes.conf,
        )
        if result.keypoints is not None:
            if result.keypoints.has_visible:
                import torch
                import numpy as np
                kpts = result.keypoints.xyn
                kpts = (
                    torch.cat([kpts, result.keypoints.conf], -1)
                    if isinstance(kpts, torch.Tensor)
                    else np.concatenate([kpts, result.keypoints.conf], -1)
                )
            else:
                kpts = result.keypoints.xyn
            keypoints = AnnotationInstances._array_to_keypoints(
                kpts, cls=result.boxes.cls, conf=result.boxes.conf,
            )
        else:
            keypoints = None
        return AnnotationInstances(
            bboxes=Bboxes(boxes_list) if boxes_list else None,
            keypoints=keypoints,
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _hook_supports_sahi(self) -> bool:
        """关键点任务不支持 SAHI 切片。"""
        return False
