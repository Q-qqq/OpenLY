"""导出器用的几何转换辅助。"""

from __future__ import annotations

import numpy as np

from openly.share.datamodel.AnnotationInstances import AnnotationInstances


def ensure_normalized(instances: AnnotationInstances, height: int, width: int) -> None:
    """确保标注为归一化坐标。"""
    if instances.ori_shape is None and height > 0 and width > 0:
        instances.ori_shape = (height, width)
    if not instances.normalized and height > 0 and width > 0:
        instances.normalize(width, height)


def iter_detect_boxes(
    instances: AnnotationInstances,
) -> list[tuple[int, float, float, float, float]]:
    """返回归一化 xywh 框列表 ``(cls, cx, cy, w, h)``。"""
    if instances.bboxes is None or len(instances.bboxes) == 0:
        return []
    result: list[tuple[int, float, float, float, float]] = []
    h, w = instances.ori_shape or (1, 1)
    for box in instances.bboxes.boxes:
        if instances.normalized:
            x1, y1, x2, y2 = box.x1, box.y1, box.x2, box.y2
        else:
            x1, y1 = box.x1 / w, box.y1 / h
            x2, y2 = box.x2 / w, box.y2 / h
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        result.append((int(box.cls), cx, cy, abs(x2 - x1), abs(y2 - y1)))
    return result


def iter_segment_polygons(
    instances: AnnotationInstances,
) -> list[tuple[int, list[float]]]:
    """返回归一化多边形 ``(cls, [x1,y1,x2,y2,...])``。"""
    result: list[tuple[int, list[float]]] = []
    if instances.segments is None or len(instances.segments) == 0:
        return result
    h, w = 0, 0
    if not instances.normalized:
        if instances.ori_shape is None:
            return result
        h, w = instances.ori_shape
    for seg in instances.segments.segments:
        pts = np.asarray(seg.points, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 3:
            continue
        if instances.normalized:
            flat = pts.reshape(-1).tolist()
        else:
            flat = []
            for x, y in pts:
                flat.append(float(x) / w)
                flat.append(float(y) / h)
        if len(flat) >= 6:
            result.append((int(seg.cls), flat))
    return result


def box_to_abs_xyxy(
    cx: float, cy: float, bw: float, bh: float, width: int, height: int,
) -> tuple[float, float, float, float]:
    """归一化 xywh → 绝对 xyxy。"""
    x1 = (cx - bw / 2) * width
    y1 = (cy - bh / 2) * height
    x2 = (cx + bw / 2) * width
    y2 = (cy + bh / 2) * height
    return x1, y1, x2, y2
