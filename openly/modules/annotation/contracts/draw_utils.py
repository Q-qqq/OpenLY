"""向后兼容 re-export。绘制函数已迁移到 ``openly.ui.widgets.draw_utils``。"""
from __future__ import annotations

from openly.ui.widgets.draw_utils import (
    box_center,
    box_corners,
    box_from_rect,
    box_to_qrect,
    draw_bboxes,
    draw_box,
    draw_class_label,
    draw_classify,
    draw_convert_button_rect,
    draw_corner_points,
    draw_delete_button,
    draw_keypoints,
    draw_obbs,
    draw_pred_label,
    draw_segments,
    draw_text_with_background,
    segment_to_box,
    two_points_to_box,
)

__all__ = [
    "box_center",
    "box_corners",
    "box_from_rect",
    "box_to_qrect",
    "draw_bboxes",
    "draw_box",
    "draw_class_label",
    "draw_classify",
    "draw_convert_button_rect",
    "draw_corner_points",
    "draw_delete_button",
    "draw_keypoints",
    "draw_obbs",
    "draw_pred_label",
    "draw_segments",
    "draw_text_with_background",
    "segment_to_box",
    "two_points_to_box",
]
