"""标注 Tool 工厂 —— View 层按任务类型创建策略实例。

``AnnotationViewModel`` 不 import 具体 Tool 类，由 View 调用本模块创建后再
``vm.set_tool()``。
"""

from __future__ import annotations

from PySide6.QtCore import QObject

from openly.share.enums.tasks import canonical_task
from openly.modules.annotation.tools.annotation_tool import AnnotationTool
from openly.modules.annotation.tools.detect_tool import DetectTool
from openly.modules.annotation.tools.segment_tool import SegmentTool
from openly.modules.annotation.tools.semantic_tool import SemanticTool
from openly.modules.annotation.tools.keypoint_tool import KeypointTool
from openly.modules.annotation.tools.obb_tool import ObbTool
from openly.modules.annotation.tools.classify_tool import ClassifyTool

# 规范任务名 → Tool 类（别名由 canonical_task 收口）
# FastSelect：仅 Detect/Segment/Semantic 声明；OBB/pose 刻意不挂
TOOL_MAP: dict[str, type[AnnotationTool]] = {
    "detect": DetectTool,
    "segment": SegmentTool,
    "yoloe": SegmentTool,  # YOLOE 标注与实例分割相同
    "semantic": SemanticTool,
    "obb": ObbTool,
    "pose": KeypointTool,
    "classify": ClassifyTool,
}


def create_annotation_tool(
    task: str,
    parent: QObject | None = None,
) -> AnnotationTool:
    """根据任务类型创建对应的标注 Tool。

    Args:
        task: 任务类型或别名（如 ``detect`` / ``v5detect`` / ``pose``）。
        parent: Tool 的 Qt 父对象。

    Returns:
        对应任务的 ``AnnotationTool`` 子类实例；未知任务回退为 ``DetectTool``。
    """
    tool_cls = TOOL_MAP.get(canonical_task(task), DetectTool)
    return tool_cls(parent)
