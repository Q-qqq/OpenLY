"""缩略图上的标注叠加。

数据集列表和 YOLOE 示例选择共用。不接收数据集的 ImageInfo。
"""

from __future__ import annotations

import copy

from PySide6.QtCore import QRect
from PySide6.QtGui import QPainter

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.draw_utils import (
    draw_bboxes,
    draw_classify,
    draw_keypoints,
    draw_obbs,
    draw_segments,
)
from openly.ui.widgets.geometry import generate_distinct_colors

_COLOR_CACHE: dict[int, list[list[int]]] = {}


def class_colors(n_classes: int) -> list[list[int]]:
    """按类别数取一组稳定的 RGB 颜色。

    Args:
        n_classes: 类别数量。小于 1 时按 1 种处理。

    Returns:
        ``[[R, G, B], ...]``。
    """
    count = max(int(n_classes), 1)
    cached = _COLOR_CACHE.get(count)
    if cached is None:
        cached = generate_distinct_colors(count)
        _COLOR_CACHE[count] = cached
    return cached


def paint_thumbnail_annotations(
    painter: QPainter,
    instances: AnnotationInstances | None,
    dst: QRect,
    src_w: int,
    src_h: int,
    *,
    pred: bool = False,
    colors: list[list[int]] | None = None,
) -> None:
    """把一套标注画进缩略图矩形。

    坐标从归一化或原图像素变到 ``dst``。调用方负责 ``painter.save/restore`` 之外的列表装饰。

    Args:
        painter: Qt 绘制器。
        instances: 要绘制的标注。为空则直接返回。
        dst: 缩略图在项内的显示矩形。
        src_w: 原图宽度。非归一化标注需要它。
        src_h: 原图高度。非归一化标注需要它。
        pred: 为真时用预测样式（红色）。
        colors: 类别颜色。为空时按 ``instances.class_names`` 生成。
    """
    if instances is None or dst.width() <= 0 or dst.height() <= 0:
        return
    if not instances.normalized and (src_w <= 0 or src_h <= 0):
        return

    n_cls = max(len(instances.class_names), 1)
    palette = colors if colors is not None else class_colors(n_cls)

    inst = copy.deepcopy(instances)
    inst.transform_coords(dst.width(), dst.height(), dst.x(), dst.y(), src_w, src_h)
    inst.getBoundingRect()

    draw_bboxes(
        painter, inst, palette, pred=pred,
        line_width=1, corner_size=0, show_labels=False,
    )
    draw_segments(painter, inst, palette, pred=pred, line_width=1, show_labels=False)
    draw_keypoints(
        painter, inst, palette, pred=pred, point_size=2, show_labels=False,
    )
    draw_obbs(
        painter, inst, palette, pred=pred, line_width=1, show_controls=False,
    )
    # 分类文字避开左上角的「已标注」标记
    draw_classify(
        painter, inst, pred=pred,
        x=dst.x(), y=dst.y() + 28, font_size=12,
    )
