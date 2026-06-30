"""关键点检测任务模型。"""

from __future__ import annotations

import numpy as np

from openly.modules.datasets.models.task_models.yolo import YoloTaskModel


class KeypointTaskModel(YoloTaskModel):
    """关键点检测任务模型。

    - 启用 ``uses_keypoints`` 使标签解析支持关键点维度。
    - 无标注数据时默认创建空 keypoints 数组。
    """

    task: str = "pose"

    @property
    def uses_keypoints(self) -> bool:
        return True

    def _create_empty_instances(self):
        """创建空 keypoints 实例容器。"""
        from openly.modules.annotation.contracts.AnnotationInstances import QInstances
        return QInstances(
            bboxes=None,
            segments=None,
            keypoints=np.array([], dtype=np.float32),
            bbox_format="xywh",
            normalized=True,
        )
