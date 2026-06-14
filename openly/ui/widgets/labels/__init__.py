"""OpenLY 标注控件 —— 每个 Label 类独立一个文件。"""

from openly.ui.widgets.labels.size_label import QSizeLabel
from openly.ui.widgets.labels.transformer_label import QTransformerLabel
from openly.ui.widgets.labels.fast_select_label import QFastSelectLabel
from openly.ui.widgets.labels.detect_label import DetectTransformerLabel
from openly.ui.widgets.labels.segment_label import SegmentTransformerLabel
from openly.ui.widgets.labels.keypoints_label import KeypointsTransformerLabel
from openly.ui.widgets.labels.obb_label import ObbTransformerLabel
from openly.ui.widgets.labels.classify_label import ClassifyTransformerLabel
from openly.ui.widgets.labels.confusion_matrix_label import ConfusionMatrixLabel

__all__ = [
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
