"""标注工具层 —— ``tools/`` 下的 Tool 策略类与 Plugin。

Tool：``AnnotationTool`` 基类与各任务子类（Detect/Segment/Keypoint/OBB/Classify）。
Plugin：纯逻辑 QObject（Levels / FastSelect / Pencil），弹窗 UI 在 ``views/dialogs/``。
"""

from openly.modules.annotation.tools.annotation_tool import AnnotationTool
from openly.modules.annotation.tools.detect_tool import DetectTool
from openly.modules.annotation.tools.segment_tool import SegmentTool
from openly.modules.annotation.tools.semantic_tool import SemanticTool
from openly.modules.annotation.tools.keypoint_tool import KeypointTool
from openly.modules.annotation.tools.obb_tool import ObbTool
from openly.modules.annotation.tools.classify_tool import ClassifyTool
from openly.modules.annotation.tools.plugins.base import AnnotationPlugin
from openly.modules.annotation.tools.plugins.levels_plugin import LevelsPlugin
from openly.modules.annotation.tools.plugins.fast_select_plugin import FastSelectPlugin
from openly.modules.annotation.tools.plugins.pencil_plugin import PencilPlugin
from openly.modules.annotation.tools.registry import (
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
