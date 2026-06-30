"""旋转框检测任务模型。"""

from __future__ import annotations

from openly.modules.datasets.models.task_models.yolo import YoloTaskModel


class ObbTaskModel(YoloTaskModel):
    """旋转框检测任务模型。

    无标注数据时默认创建空 segments 列表（OBB 使用多边形表达）。
    """

    task: str = "obb"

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
