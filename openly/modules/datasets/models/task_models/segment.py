"""实例分割任务模型。"""

from __future__ import annotations

from openly.modules.datasets.models.task_models.yolo import YoloTaskModel


class SegmentTaskModel(YoloTaskModel):
    """实例分割任务模型。

    无标注数据时默认创建空 segments 列表。
    """

    task: str = "segment"

    def _create_empty_instances(self):
        """创建空 segments 实例容器。"""
        from openly.modules.annotation.contracts.AnnotationInstances import QInstances
        return QInstances(
            bboxes=None,
            segments=[],
            keypoints=None,
            bbox_format="xywh",
            normalized=True,
        )
