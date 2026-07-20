"""Box-aware 几何工具和共享绘制函数。

所有函数只接受/返回 Box 或基本 Python 类型，绝不使用 tensor/array。
旧的 geometry.py（tensor + format 参数）不直接在 canvas 中使用。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QPoint, QRect
from PySide6.QtGui import QPainter, QPen, QBrush, QColor, QFont, QFontMetrics

from openly.share.datamodel.LYBox import Box
from openly.share.datamodel.LYSegment import Segment


# ── Box ↔ QRect 转换 ────────────────────────────────────────

def box_to_qrect(box: Box) -> QRect:
    """Box (xyxy) → QRect。"""
    return QRect(
        int(box.x1), int(box.y1),
        int(box.x2 - box.x1), int(box.y2 - box.y1),
    )


def box_from_rect(rect: QRect) -> Box:
    """QRect → Box (xyxy)。"""
    return Box(rect.x(), rect.y(), rect.x() + rect.width(), rect.y() + rect.height())


# ── 点 / 线段 → Box ─────────────────────────────────────────

def two_points_to_box(
    p1: tuple[float, float], p2: tuple[float, float]
) -> Box:
    """两个点 → 包围 Box（自动取 min/max）。"""
    x1, x2 = min(p1[0], p2[0]), max(p1[0], p2[0])
    y1, y2 = min(p1[1], p2[1]), max(p1[1], p2[1])
    return Box(x1, y1, x2, y2)


def segment_to_box(segment: Segment) -> Box:
    """从 Segment 计算包围 Box。"""
    return segment.bounding_box()


# ── Box 控制点 ───────────────────────────────────────────────

def box_corners(box: Box) -> tuple[QPoint, QPoint, QPoint, QPoint]:
    """返回 Box 的四个角点 (LU, RU, LD, RD)。"""
    return (
        QPoint(int(box.x1), int(box.y1)),
        QPoint(int(box.x2), int(box.y1)),
        QPoint(int(box.x1), int(box.y2)),
        QPoint(int(box.x2), int(box.y2)),
    )


def box_center(box: Box) -> QPoint:
    """返回 Box 的中心点。"""
    return QPoint(int((box.x1 + box.x2) / 2), int((box.y1 + box.y2) / 2))


# ── 绘制辅助 ────────────────────────────────────────────────

def draw_box(
    painter: QPainter,
    box: Box,
    color: QColor,
    width: int = 3,
    fill: QColor | None = None,
) -> None:
    """绘制矩形框。"""
    rect = box_to_qrect(box)
    if fill is not None:
        painter.setBrush(QBrush(fill, Qt.BrushStyle.SolidPattern))
    else:
        painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
    painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine))
    painter.drawRect(rect)


def draw_corner_points(
    painter: QPainter,
    box: Box,
    color: QColor,
    size: int = 5,
) -> None:
    """绘制四个角点。"""
    painter.setPen(QPen(color, size, Qt.PenStyle.SolidLine))
    painter.drawPoints(box_corners(box))


def draw_class_label(
    painter: QPainter,
    box: Box,
    text: str,
    color: QColor = Qt.GlobalColor.green,
    font_size: int = 12,
) -> None:
    """在 Box 左上角绘制带半透明背景的类别文本。"""
    font = QFont("幼圆", font_size)
    fm = QFontMetrics(font)
    text_w = fm.horizontalAdvance(text)
    text_h = fm.height()

    # 半透明背景
    bg = QColor(255, 0, 0, 150)
    painter.setBrush(QBrush(bg, Qt.BrushStyle.SolidPattern))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRect(
        QRect(int(box.x1) - 2, int(box.y1) - text_h, text_w + 8, text_h + 2)
    )

    painter.setPen(QPen(color))
    painter.setFont(font)
    painter.drawText(QPoint(int(box.x1), int(box.y1)), text)


def draw_delete_button(
    painter: QPainter,
    box: Box,
    size: int = 15,
) -> QRect:
    """在 Box 右上角绘制垃圾桶删除按钮。

    绘制一个红色圆角矩形，内含白色 × 标记。
    返回按钮的 QRect，供 hit_test 进行命中检测。

    Args:
        painter: Qt 绘制器。
        box: 目标矩形框（屏幕坐标）。
        size: 按钮边长（像素）。

    Returns:
        按钮占据的矩形区域。
    """
    btn_rect = QRect(int(box.x2) - size, int(box.y1), size, size)

    # 半透明红色背景
    bg = QColor(200, 50, 50, 180)
    painter.setBrush(QBrush(bg, Qt.BrushStyle.SolidPattern))
    painter.setPen(QPen(QColor(255, 120, 120), 1))
    painter.drawRoundedRect(btn_rect, 3, 3)

    # 白色 × 标记
    painter.setPen(QPen(Qt.GlobalColor.white, 2))
    margin = 4
    cx, cy = btn_rect.center().x(), btn_rect.center().y()
    half = size // 2 - margin
    painter.drawLine(cx - half, cy - half, cx + half, cy + half)
    painter.drawLine(cx + half, cy - half, cx - half, cy + half)

    return btn_rect


def draw_text_with_background(
    painter: QPainter,
    point: QPoint,
    text: str,
    font_size: int = 8,
    color: QColor = Qt.GlobalColor.green,
) -> None:
    """在指定位置绘制带半透明背景的文本。"""
    font = QFont("幼圆", font_size)
    fm = QFontMetrics(font)
    text_w = fm.horizontalAdvance(text)
    text_h = fm.height()

    bg = QColor(255, 0, 0, 150)
    painter.setBrush(QBrush(bg, Qt.BrushStyle.SolidPattern))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRect(
        QRect(point.x() - 2, point.y() - text_h, text_w + 8, text_h + 2)
    )

    painter.setPen(QPen(color))
    painter.setFont(font)
    painter.drawText(point, text)
