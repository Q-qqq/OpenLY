"""标注工具层 —— Tool 策略类和插件。

Tool 类：AnnotationTool 基类和各任务子类（Detect/Segment/Keypoint/OBB/Classify）。
Plugin：自包含的弹窗插件（AnnotationPlugin / Levels / FastSelect / Pencil）。
"""

from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.modules.annotation.views.annotationtools.detect_tool import DetectTool
from openly.modules.annotation.views.annotationtools.segment_tool import SegmentTool
from openly.modules.annotation.views.annotationtools.semantic_tool import SemanticTool
from openly.modules.annotation.views.annotationtools.keypoint_tool import KeypointTool
from openly.modules.annotation.views.annotationtools.obb_tool import ObbTool
from openly.modules.annotation.views.annotationtools.classify_tool import ClassifyTool
from openly.modules.annotation.views.annotationtools.plugins.base import AnnotationPlugin
from openly.modules.annotation.views.annotationtools.plugins.levels_plugin import LevelsPlugin
from openly.modules.annotation.views.annotationtools.plugins.fast_select_plugin import FastSelectPlugin
from openly.modules.annotation.views.annotationtools.plugins.pencil_plugin import PencilPlugin
from openly.modules.annotation.views.annotationtools.registry import (
    TOOL_MAP,
    create_annotation_tool,
)

__all__ = [
    "AnnotationTool",
    "DetectTool",
    "SegmentTool",
    "SemanticTool",
    "KeypointTool",
    "ObbTool",
    "ClassifyTool",
    "AnnotationPlugin",
    "LevelsPlugin",
    "FastSelectPlugin",
    "PencilPlugin",
    "TOOL_MAP",
    "create_annotation_tool",
]
