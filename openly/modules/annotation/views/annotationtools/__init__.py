"""标注工具层 —— Tool 策略类和各种 Mixin。

Tool 类：AnnotationTool 基类和各任务子类（Detect/Segment/Keypoint/OBB/Classify）。
Mixin：Levels / FastSelect / Pencil。
"""

from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.modules.annotation.views.annotationtools.detect_tool import DetectTool
from openly.modules.annotation.views.annotationtools.segment_tool import SegmentTool
from openly.modules.annotation.views.annotationtools.keypoint_tool import KeypointTool
from openly.modules.annotation.views.annotationtools.obb_tool import ObbTool
from openly.modules.annotation.views.annotationtools.classify_tool import ClassifyTool
from openly.modules.annotation.views.annotationtools.levels import LevelsMixin
from openly.modules.annotation.views.annotationtools.fast_select import FastSelectMixin
from openly.modules.annotation.views.annotationtools.pencil import PencilMixin

__all__ = [
    "AnnotationTool",
    "DetectTool",
    "SegmentTool",
    "KeypointTool",
    "ObbTool",
    "ClassifyTool",
    "LevelsMixin",
    "FastSelectMixin",
    "PencilMixin",
]
