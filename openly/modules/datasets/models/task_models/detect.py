"""目标检测任务模型。"""

from __future__ import annotations

import numpy as np

from openly.modules.datasets.models.task_models.yolo import YoloTaskModel


class DetectTaskModel(YoloTaskModel):
    """目标检测任务模型。

    无标注数据时默认创建空 bboxes 数组。
    """

    task: str = "detect"

    def _create_empty_instances(self):
        """创建空 bboxes 实例容器。"""
        from openly.modules.annotation.contracts.AnnotationInstances import QInstances
        return QInstances(
            bboxes=np.array([], dtype=np.float32),
            segments=None,
            keypoints=None,
            bbox_format="xywh",
            normalized=True,
        )
