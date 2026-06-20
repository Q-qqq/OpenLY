"""OpenLY 标注控件模块 —— 图像标注控件层级。

新 canvas 层（推荐）:

- ``AnnotationCanvas`` + ``DetectTool`` / ``SegmentTool`` / ``KeypointTool`` / ``ObbTool`` / ``ClassifyTool``

旧 labels 层（迁移中，部分功能可能不可用）:

- ``QSizeLabel`` → ``QTransformerLabel`` → ``QFastSelectLabel`` —— 图像显示与标注控件
- ``DetectTransformerLabel`` / ``SegmentTransformerLabel`` / ...
"""

from openly.ui.widgets.canvas import (
    AnnotationCanvas,
    DetectTool,
    SegmentTool,
    KeypointTool,
    ObbTool,
    ClassifyTool,
    CoordinateTransform,
    AnnotationTool,
)

# Legacy labels —— 迁移期间可能因 datamodel 变更导致导入失败
try:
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
except ImportError:
    QSizeLabel = None  # type: ignore
    QTransformerLabel = None  # type: ignore
    QFastSelectLabel = None  # type: ignore
    DetectTransformerLabel = None  # type: ignore
    SegmentTransformerLabel = None  # type: ignore
    KeypointsTransformerLabel = None  # type: ignore
    ObbTransformerLabel = None  # type: ignore
    ClassifyTransformerLabel = None  # type: ignore
    ConfusionMatrixLabel = None  # type: ignore

from openly.ui.widgets.editable_list import EditableListWidget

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
    # New canvas
    "AnnotationCanvas",
    "DetectTool",
    "SegmentTool",
    "KeypointTool",
    "ObbTool",
    "ClassifyTool",
    "CoordinateTransform",
    "AnnotationTool",
    # Editable list
    "EditableListWidget",
    # Legacy labels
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
