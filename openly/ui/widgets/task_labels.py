"""已弃用 —— 请改用 ``openly.ui.widgets.labels``。

为保持向后兼容，从新位置重新导出。
"""

import warnings

from openly.ui.widgets.labels.detect_label import DetectTransformerLabel
from openly.ui.widgets.labels.segment_label import SegmentTransformerLabel
from openly.ui.widgets.labels.keypoints_label import KeypointsTransformerLabel
from openly.ui.widgets.labels.obb_label import ObbTransformerLabel
from openly.ui.widgets.labels.classify_label import ClassifyTransformerLabel
from openly.ui.widgets.labels.confusion_matrix_label import ConfusionMatrixLabel

warnings.warn(
    "openly.ui.widgets.task_labels 已弃用，请从 openly.ui.widgets.labels 导入",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "DetectTransformerLabel",
    "SegmentTransformerLabel",
    "KeypointsTransformerLabel",
    "ObbTransformerLabel",
    "ClassifyTransformerLabel",
    "ConfusionMatrixLabel",
]
