"""OpenLY 标注控件模块 —— 图像标注控件层级。

提供：
- ``QBboxes`` / ``QInstances`` —— 标注数据结构
- ``QSizeLabel`` → ``QTransformerLabel`` → ``QFastSelectLabel`` —— 图像显示与标注控件
- ``DetectTransformerLabel`` / ``SegmentTransformerLabel`` / ``KeypointsTransformerLabel`` / ``ObbTransformerLabel`` / ``ClassifyTransformerLabel`` / ``ConfusionMatrixLabel`` —— 任务特定标注控件
"""

from openly.share.datamodel.instances import QBboxes, QInstances
from openly.ui.widgets.labels import (
    QSizeLabel,
    QTransformerLabel,
    QFastSelectLabel,
    DetectTransformerLabel,
    SegmentTransformerLabel,
    KeypointsTransformerLabel,
    ObbTransformerLabel,
    ClassifyTransformerLabel,
    ConfusionMatrixLabel,
)
from openly.ui.widgets.geometry import (
    cvImg2Qpix,
    generate_distinct_colors,
    segment2Box,
    segmentArea,
    twoPoints2box,
    distPointToLine,
    judgePointInCircle,
    box2qrect,
)

__all__ = [
    "QBboxes",
    "QInstances",
    "QSizeLabel",
    "QTransformerLabel",
    "QFastSelectLabel",
    "DetectTransformerLabel",
    "SegmentTransformerLabel",
    "KeypointsTransformerLabel",
    "ObbTransformerLabel",
    "ClassifyTransformerLabel",
    "ConfusionMatrixLabel",
]
