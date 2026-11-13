"""Box-aware 几何工具和共享绘制函数。

所有函数只接受/返回 Box 或基本 Python 类型，绝不使用 tensor/array。
旧的 geometry.py（tensor + format 参数）不直接在 canvas 中使用。

包含从各 AnnotationTool._draw_task 提取的独立绘制函数，
供标注工具和缩略图绘制共用。
``openly.modules.annotation.contracts.draw_utils`` 再导出本模块，原 import 路径仍可用。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QPoint, QPointF, QRect, QRectF
from PySide6.QtGui import (
    QPainter, QPen, QBrush, QColor, QFont, QFontMetricsF, QPolygonF,
)

from openly.share.datamodel.LYBox import Box
from openly.share.datamodel.LYSegment import Segment

if TYPE_CHECKING:
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances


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
    """绘制矩形框（浮点坐标，子像素精度）。"""
    rect = QRectF(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1)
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
    """绘制四个角点（浮点坐标，子像素精度）。"""
    painter.setPen(QPen(color, size, Qt.PenStyle.SolidLine))
    pts = QPolygonF([
        QPointF(box.x1, box.y1), QPointF(box.x2, box.y1),
        QPointF(box.x1, box.y2), QPointF(box.x2, box.y2),
    ])
    painter.drawPoints(pts)


def _badge_fill_color(accent: QColor) -> QColor:
    """将种类色调到适合白字的饱和中等亮度。"""
    h, s, v, _ = accent.getHsv()
    if h < 0:  # 无色相（灰）→ 深蓝灰底
        return QColor(55, 65, 80, 235)
    # 提高饱和、压低明度，避免荧光刺眼并保证白字对比度
    return QColor.fromHsv(h, max(min(s, 255), 150), min(max(v, 110), 168), 235)


def _label_badge_font(font_size: int) -> QFont:
    """种类徽章统一字体。

    优先「等线」（Win10+ UI 字体，侧承较匀称）；缺失时回退雅黑/Segoe。
    """
    font = QFont()
    font.setFamilies(["等线", "Microsoft YaHei", "微软雅黑", "Segoe UI"])
    font.setPointSize(max(font_size, 9))
    font.setWeight(QFont.Weight.Normal)
    font.setStyleStrategy(
        QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality
    )
    return font


# 徽章内边距（左右相同）
_BADGE_PAD_X = 6.0
_BADGE_PAD_Y = 3.0
# CJK 抗锯齿左缘更“实”，肉眼会觉得偏左；绘制时整体右移一点做光学补偿
_BADGE_OPTICAL_DX = 2.0


def _label_badge_size(text: str, font_size: int) -> tuple[float, float]:
    """返回徽章 (宽, 高)；仅用于定位估算（无 painter 时）。"""
    fm = QFontMetricsF(_label_badge_font(font_size))
    ink = fm.tightBoundingRect(text)
    if ink.width() <= 0:
        ink = fm.boundingRect(text)
    w = max(float(ink.width()), 1.0) + _BADGE_PAD_X * 2
    h = float(max(fm.height() + _BADGE_PAD_Y * 2, font_size + 8))
    return w, h


def _draw_label_badge(
    painter: QPainter,
    top_left: QPointF,
    text: str,
    accent: QColor,
    font_size: int,
) -> QRectF:
    """绘制纯色胶囊徽章（软阴影 + 微调种类色 + 白字），返回徽章矩形。"""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    font = _label_badge_font(font_size)
    painter.setFont(font)
    # 必须用 painter 的 device 度量，否则与实际绘制的墨迹不一致
    fm = QFontMetricsF(painter.fontMetrics())
    ink = fm.tightBoundingRect(text)
    if ink.width() <= 0:
        ink = fm.boundingRect(text)

    ink_w = max(float(ink.width()), 1.0)
    badge_w = ink_w + _BADGE_PAD_X * 2
    badge_h = float(max(fm.height() + _BADGE_PAD_Y * 2, font_size + 8))
    radius = min(5.0, badge_h / 2.0)
    badge = QRectF(top_left.x(), top_left.y(), badge_w, badge_h)
    fill = _badge_fill_color(QColor(accent))

    # 软阴影（略偏下）
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(0, 0, 0, 60))
    painter.drawRoundedRect(badge.translated(0.5, 1.5), radius, radius)

    # 主体填充
    painter.setBrush(fill)
    painter.drawRoundedRect(badge, radius, radius)

    # 顶部高光边（增加一点厚度感）
    highlight = QColor(255, 255, 255, 45)
    painter.setPen(QPen(highlight, 1.0))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(badge.adjusted(0.5, 0.5, -0.5, -0.5), radius - 0.5, radius - 0.5)

    # 按墨迹包围盒居中，再加光学右移补偿（不用 AlignCenter/advance）
    painter.setPen(QColor(255, 255, 255))
    text_x = (
        badge.x() + _BADGE_PAD_X - float(ink.x()) + _BADGE_OPTICAL_DX
    )
    text_y = badge.y() + (badge_h - float(ink.height())) / 2.0 - float(ink.y())
    painter.drawText(QPointF(text_x, text_y), text)
    painter.restore()
    return badge


def draw_class_label(
    painter: QPainter,
    box: Box,
    text: str,
    color: QColor = Qt.GlobalColor.green,
    font_size: int = 12,
) -> None:
    """在 Box 左上角绘制纯色胶囊种类徽章（浮点坐标）。

    种类色填充 + 软阴影 + 白字；优先贴在框顶外侧，
    越出画布顶部时改画在框内。
    """
    if not text:
        return

    _, badge_h = _label_badge_size(text, font_size)
    y = box.y1 - badge_h
    if y < 0:
        y = box.y1
    _draw_label_badge(painter, QPointF(box.x1, y), text, QColor(color), font_size)


def draw_delete_button(
    painter: QPainter,
    box: Box,
    size: int = 15,
) -> QRect:
    """在 Box 右上角绘制垃圾桶删除按钮。

    绘制一个红色圆角矩形，内含白色 × 标记。
    返回按钮的 QRect（整数），供 hit_test 进行命中检测。

    Args:
        painter: Qt 绘制器。
        box: 目标矩形框（屏幕坐标）。
        size: 按钮边长（像素）。

    Returns:
        按钮占据的矩形区域（整数坐标，用于命中检测）。
    """
    x, y = box.x2, box.y1
    btn_rect_f = QRectF(x, y, size, size)

    # 半透明红色背景
    bg = QColor(200, 50, 50, 180)
    painter.setBrush(QBrush(bg, Qt.BrushStyle.SolidPattern))
    painter.setPen(QPen(QColor(255, 120, 120), 1))
    painter.drawRoundedRect(btn_rect_f, 3, 3)

    # 白色 × 标记
    painter.setPen(QPen(Qt.GlobalColor.white, 2))
    margin = 4
    cx, cy = btn_rect_f.center().x(), btn_rect_f.center().y()
    half = size // 2 - margin
    painter.drawLine(QPointF(cx - half, cy - half), QPointF(cx + half, cy + half))
    painter.drawLine(QPointF(cx + half, cy - half), QPointF(cx - half, cy + half))

    return QRect(round(x), round(y), size, size)


def draw_convert_button_rect(painter: QPainter, rect: QRect, hovered: bool = False) -> None:
    """按给定矩形绘制「转为真实标签」按钮（绿色圆角 + 白色 → 箭头）。

    供分类任务等无法从包围盒推导位置、需要自定义落点的场景使用。

    Args:
        painter: Qt 绘制器。
        rect: 按钮占据的矩形（整数坐标）。
        hovered: True 表示鼠标悬停，背景更亮以提示可点击。
    """
    btn_rect_f = QRectF(rect)

    # 半透明绿色背景（悬停时提亮）
    bg = QColor(70, 200, 120, 235) if hovered else QColor(40, 150, 90, 200)
    painter.setBrush(QBrush(bg, Qt.BrushStyle.SolidPattern))
    painter.setPen(QPen(QColor(150, 235, 180) if not hovered else QColor(220, 255, 235), 1))
    painter.drawRoundedRect(btn_rect_f, 3, 3)

    # 白色 → 箭头标记
    painter.setPen(QPen(Qt.GlobalColor.white, 2))
    margin = 4.0
    cy = btn_rect_f.center().y()
    left = btn_rect_f.x() + margin
    right = btn_rect_f.right() - margin
    half = max((right - left) / 2.0, 1.0)
    painter.drawLine(QPointF(left, cy), QPointF(right, cy))
    painter.drawLine(QPointF(right, cy), QPointF(right - half, cy - half))
    painter.drawLine(QPointF(right, cy), QPointF(right - half, cy + half))


def draw_text_with_background(
    painter: QPainter,
    point: QPointF | QPoint,
    text: str,
    font_size: int = 8,
    color: QColor = Qt.GlobalColor.green,
    anchor: str = "bottom_left",
) -> None:
    """在指定位置绘制纯色胶囊种类徽章（浮点坐标）。

    样式与 ``draw_class_label`` 一致。

    Args:
        point: 徽章对齐的锚点（像素坐标）。
        anchor: 徽章相对锚点的对齐方式。``"bottom_left"`` 时徽章左下角
            贴合锚点（徽章画在锚点上方）；``"top_left"`` 时徽章左上角
            贴合锚点（徽章画在锚点下方）。
    """
    if not text:
        return

    _, badge_h = _label_badge_size(text, font_size)
    px, py = float(point.x()), float(point.y())
    top = py if anchor == "top_left" else py - badge_h
    _draw_label_badge(
        painter, QPointF(px, top), text, QColor(color), font_size,
    )


def draw_pred_label(
    painter: QPainter,
    point: QPointF | QPoint,
    text: str,
    font_size: int = 12,
) -> None:
    """绘制预测种类徽章。

    灰底白字胶囊。徽章左上角贴在锚点；锚点放在图形右下角时，
    徽章落在右下角外侧。

    Args:
        painter: Qt 绘制器。
        point: 图形右下角（像素坐标）。
        text: 种类文案，可含置信度。
        font_size: 字号。
    """
    # 无色相走灰底，与分割预测标签一致
    draw_text_with_background(
        painter, point, text, font_size,
        QColor(Qt.GlobalColor.white),
        anchor="top_left",
    )


# ═══════════════════════════════════════════════════════
# 独立标注绘制函数（提取自各 AnnotationTool._draw_task）
# ═══════════════════════════════════════════════════════
# 供 tool 和 ImageListDelegate 共用。
# 所有函数假设 instances 的坐标为屏幕/画布像素坐标（非归一化）。
# 调用方负责在调用前完成坐标变换。


def draw_bboxes(
    painter: QPainter,
    instances: "AnnotationInstances",
    colors: list,
    pred: bool = False,
    line_width: int = 3,
    corner_size: int = 5,
    show_labels: bool = True,
    font_size: int = 12,
) -> None:
    """绘制所有边界框 —— 提取自 DetectTool._draw_task。

    Args:
        painter: Qt 绘制器。
        instances: 标注实例（屏幕/画布像素坐标）。
        colors: 每个类别的 RGB 颜色列表 ``[[R,G,B], ...]``。
        pred: True 表示预测模式（全部使用红色）。
        line_width: 矩形边框线宽（缩略图建议 1px）。
        corner_size: 四角点大小，0 表示不绘制（缩略图建议 0）。
        show_labels: 是否绘制类别标签（缩略图建议 False）。
        font_size: 标签字体大小。
    """
    if instances.bboxes is None:
        return
    red = QColor(Qt.GlobalColor.red)
    red.setAlpha(150)
    for i in range(len(instances.bboxes)):
        box = instances.bboxes[i]
        c = box.cls if box.cls >= 0 else 0
        color = QColor(colors[c][0], colors[c][1], colors[c][2])
        pen_color = red if pred else color
        draw_box(painter, box, pen_color, width=line_width)
        if corner_size > 0:
            draw_corner_points(
                painter, box,
                Qt.GlobalColor.green if not pred else red,
                size=corner_size,
            )
        if show_labels:
            name = instances.class_name(box.cls)
            if not pred:
                draw_class_label(
                    painter, box, name, color=color, font_size=font_size,
                )
            else:
                label = f"{name} {box.conf:3.2f}" if box.conf > 0 else name
                draw_pred_label(
                    painter, QPointF(box.x2, box.y2), label, font_size,
                )


def draw_segments(
    painter: QPainter,
    instances: "AnnotationInstances",
    colors: list,
    pred: bool = False,
    line_width: int = 1,
    show_labels: bool = True,
    font_size: int = 12,
) -> None:
    """绘制所有分割多边形 —— 提取自 SegmentTool._draw_polygons。

    绘制内容：填充多边形 + 绿色/红色边线 + 可选类别标签。
    使用 QPolygonF 保留子像素精度。

    Args:
        painter: Qt 绘制器。
        instances: 标注实例（屏幕/画布像素坐标）。
        colors: 每个类别的 RGB 颜色列表 ``[[R,G,B], ...]``。
        pred: True 表示预测模式（全部使用红色）。
        line_width: 多边形边线宽。
        show_labels: 是否绘制类别标签和面积（缩略图建议 False）。
        font_size: 标签字体大小。
    """
    if instances.segments is None:
        return
    red = QColor(Qt.GlobalColor.red)
    red.setAlpha(150)
    n = len(instances.segments)
    brush = QBrush(Qt.BrushStyle.SolidPattern)
    for i in range(n):
        seg = instances.segments[i]
        c = seg.cls if seg.cls >= 0 else 0
        pts = seg.points
        color = QColor(colors[int(c)][0], colors[int(c)][1], colors[int(c)][2])
        color.setAlpha(100)
        brush.setColor(color if not pred else red)
        painter.setBrush(brush)
        qpoly = QPolygonF([QPointF(p[0], p[1]) for p in pts])
        if len(pts) < 3:
            painter.setPen(QPen(
                Qt.GlobalColor.green if not pred else red,
                line_width, Qt.PenStyle.SolidLine,
            ))
            painter.drawPoints(qpoly)
            continue
        painter.setPen(QPen(
            Qt.GlobalColor.green if not pred else red,
            line_width, Qt.PenStyle.SolidLine,
        ))
        painter.drawPolygon(qpoly, Qt.FillRule.WindingFill)
        if show_labels:
            from openly.ui.widgets.geometry import get_segment_diagnol_point
            lu, rd = get_segment_diagnol_point(pts)
            mes = instances.class_name(seg.cls)
            if pred and seg.conf > 0:
                mes += f" {seg.conf:3.2f}"
            if pred:
                draw_pred_label(painter, QPointF(rd[0], rd[1]), mes, font_size)
            else:
                draw_text_with_background(
                    painter, QPointF(lu[0], lu[1]), mes, font_size,
                    color, anchor="bottom_left",
                )


def draw_keypoints(
    painter: QPainter,
    instances: "AnnotationInstances",
    colors: list,
    pred: bool = False,
    point_size: int = 10,
    show_labels: bool = True,
    font_size: int = 15,
) -> None:
    """绘制所有关键点 —— 提取自 KeypointTool._draw_task。

    每个关键点按其类别着色，同一类别的连续实例使用不同饱和度区分。
    ndim=3 时标签包含可见性标记。
    使用 QPointF 保留子像素精度。

    Args:
        painter: Qt 绘制器。
        instances: 标注实例（屏幕/画布像素坐标）。
        colors: 每个类别的 RGB 颜色列表 ``[[R,G,B], ...]``。
        pred: True 表示预测模式（全部使用红色）。
        point_size: 关键点绘制大小（缩略图建议 2）。
        show_labels: 是否绘制索引标签（缩略图建议 False）。
        font_size: 标签字体大小。
    """
    if instances.keypoints is None:
        return
    n = len(instances.keypoints)
    red = QColor(Qt.GlobalColor.red)
    red.setAlpha(150)
    # 每个类别的饱和度计数，用于同类别连续实例的颜色区分
    s = [1] * (max((instances.keypoints[i].cls for i in range(n)), default=0) + 1) if n else [1]

    for i in range(n):
        kp = instances.keypoints[i]
        c = kp.cls if kp.cls >= 0 else 0
        pts = kp.points
        qpoints = QPolygonF()
        if show_labels:
            painter.setFont(QFont("宋体", font_size))
        for pi in range(pts.shape[0]):
            px, py = pts[pi, 0], pts[pi, 1]
            if show_labels:
                vis = int(pts[pi, 2]) if pts.shape[1] >= 3 else 1
                ndim = instances.keypoints.ndim or 2
                text = f"{pi}:{vis}" if ndim == 3 else f"{pi}"
                painter.drawText(QPointF(px - 8, py - 5), text)
            qpoints.append(QPointF(px, py))
        # 同类别连续实例使用渐增的饱和度以区分
        color = QColor(colors[c][0], colors[c][1], colors[c][2])
        color.setHsv(
            color.hue(),
            min(color.saturation() * s[c] // 4 + 40, 250),
            color.value(), 255,
        )
        s[c] += 1
        painter.setPen(QPen(
            color if not pred else red,
            point_size, Qt.PenStyle.SolidLine,
        ))
        painter.drawPoints(qpoints)


def draw_obbs(
    painter: QPainter,
    instances: "AnnotationInstances",
    colors: list,
    pred: bool = False,
    line_width: int = 2,
    show_controls: bool = True,
    point_size: int = 10,
) -> None:
    """绘制所有定向框 —— 提取自 ObbTool._draw_task。

    绘制顺序：
    1. 填充多边形
    2. 可选控制点（四角 + 中心 + 旋转点）
    使用 QPolygonF 保留子像素精度。

    Args:
        painter: Qt 绘制器。
        instances: 标注实例（屏幕/画布像素坐标）。
        colors: 每个类别的 RGB 颜色列表 ``[[R,G,B], ...]``。
        pred: True 表示预测模式（全部使用红色）。
        line_width: 多边形边线宽（缩略图建议 1）。
        show_controls: 是否绘制控制点（四角 + 中心 + 旋转点，缩略图建议 False）。
        point_size: 控制点大小。
    """
    if instances.obbs is None:
        return
    red = QColor(Qt.GlobalColor.red)
    red.setAlpha(150)
    for i in range(len(instances.obbs)):
        obb = instances.obbs[i]
        c = obb.cls if obb.cls >= 0 else 0
        pts = obb.points
        poly = QPolygonF([QPointF(pts[j, 0], pts[j, 1]) for j in range(4)])
        if len(poly) == 4:
            color = QColor(colors[int(c)][0], colors[int(c)][1], colors[int(c)][2])
            painter.setPen(QPen(
                Qt.GlobalColor.green if not pred else red,
                line_width, Qt.PenStyle.SolidLine,
            ))
            painter.setBrush(QBrush(
                color if not pred else red,
                Qt.BrushStyle.SolidPattern,
            ))
            painter.drawPolygon(poly, Qt.FillRule.WindingFill)
            if show_controls:
                # 中心点和旋转点
                ctr_x = (pts[0, 0] + pts[2, 0]) / 2
                ctr_y = (pts[0, 1] + pts[2, 1]) / 2
                rot_x = (pts[2, 0] + pts[3, 0]) / 2
                rot_y = (pts[2, 1] + pts[3, 1]) / 2
                poly.append(QPointF(ctr_x, ctr_y))
                poly.append(QPointF(rot_x, rot_y))
                painter.setPen(QPen(
                    Qt.GlobalColor.green if not pred else red,
                    point_size, Qt.PenStyle.SolidLine,
                ))
                painter.drawPoints(poly)


def draw_classify(
    painter: QPainter,
    instances: "AnnotationInstances",
    pred: bool = False,
    x: int = 0,
    y: int = 0,
    font_size: int = 12,
) -> None:
    """绘制分类标签 —— 提取自 ClassifyTool._draw_task。

    在指定位置绘制分类文本 "cls_id:class_name"，
    预测模式时附加置信度，并下移一行以免与真实标签重叠。

    Args:
        painter: Qt 绘制器。
        instances: 标注实例（坐标任意，分类不依赖坐标）。
        pred: True 表示预测模式（灰底种类徽章，绘制在下一行）。
        x: 文本绘制 x 坐标。
        y: 真实标签的文本基线 y；预测模式会再下移一行。
        font_size: 字体大小（缩略图建议 8）。
    """
    cls_val = instances.classify.cls
    if cls_val < 0:
        return
    name = instances.class_name(cls_val)
    text = f"{cls_val}:{name}"
    if pred and instances.classify.conf > 0:
        text += f" {instances.classify.conf:3.2f}"
    # 预测徽章放在真实标签下一行，样式与检测/分割预测一致
    if pred:
        draw_pred_label(
            painter, QPointF(x, y + font_size + 4), text, font_size,
        )
        return
    painter.setPen(QPen(QColor(Qt.GlobalColor.green), 2, Qt.PenStyle.SolidLine))
    painter.setFont(QFont("宋体", font_size))
    painter.drawText(QPointF(x, y), text)
