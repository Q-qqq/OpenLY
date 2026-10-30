"""YOLOE 任务模型 —— 标签格式与实例分割相同。"""

from __future__ import annotations

from openly.modules.datasets.models.task_models.segment_task_model import SegmentTaskModel


class YoloeTaskModel(SegmentTaskModel):
    """YOLOE 任务模型。

    标签读写与 ``SegmentTaskModel`` 相同（多边形顶点）。
    """

    task: str = "yoloe"
