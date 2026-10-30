"""YOLOE 开放词汇分割训练器。

继承 ``YoloSegment``，标注与预测逻辑与实例分割相同；
项目任务名为 ``yoloe``，交给 ultralytics 前由参数层改写为 ``segment``。
"""

from __future__ import annotations

from openly.modules.training.models.yolo.taskmodels.yolo_segment import YoloSegment


class YoloYoloe(YoloSegment):
    """YOLOE 开放词汇分割训练器。

    预测结果提取与 SAHI 掩膜合并均沿用 ``YoloSegment``。
    """
