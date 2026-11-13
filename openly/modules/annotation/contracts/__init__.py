"""标注模块契约：枚举与共享绘制工具。"""

from __future__ import annotations

from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.contracts.draw_utils import (
    box_center,
    box_corners,
    draw_box,
    draw_class_label,
    draw_convert_button_rect,
    draw_corner_points,
    draw_delete_button,
    draw_pred_label,
    draw_text_with_background,
    two_points_to_box,
)
from openly.modules.annotation.contracts.shortcuts import (
    ANNOTATION_SHORTCUTS,
    ShortcutBinding,
)

__all__ = [
    "ANNOTATION_SHORTCUTS",
    "AnnotationMode",
    "ShortcutBinding",
    "box_center",
    "box_corners",
    "draw_box",
    "draw_class_label",
    "draw_convert_button_rect",
    "draw_corner_points",
    "draw_delete_button",
    "draw_pred_label",
    "draw_text_with_background",
    "two_points_to_box",
]
