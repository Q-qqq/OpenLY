"""在线切片几何与标签裁剪工具。

从 ``openly.data.slicing`` 迁入训练模块所需的纯内存 API，
不再写盘、不依赖 ``openly.data``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from openly.modules.training.models.yolo.ultralytics.utils.instance import Instances

# SAHI 默认：裁剪后面积 / 原面积 < 此阈值则丢弃碎片
_MIN_AREA_RATIO = 0.1


def get_sahi_slices(
    ori_w: int,
    ori_h: int,
    slice_w: int,
    slice_h: int,
    overlap_w_r: float,
    overlap_h_r: float,
) -> list[tuple[int, int, int, int]]:
    """计算 SAHI 切片在原始图像上的坐标。

    Args:
        ori_w: 原始图像宽度。
        ori_h: 原始图像高度。
        slice_w: 切片宽度。
        slice_h: 切片高度。
        overlap_w_r: 水平重叠比例，须满足 ``0 <= r < 1``。
        overlap_h_r: 垂直重叠比例，须满足 ``0 <= r < 1``。

    Returns:
        ``(xmin, ymin, xmax, ymax)`` 元组列表。

    Raises:
        ValueError: 重叠比例不在 ``[0, 1)``，会导致窗口无法前进。
    """
    if not (0.0 <= float(overlap_w_r) < 1.0):
        raise ValueError(f"overlap_w_r 必须满足 0 <= r < 1，当前={overlap_w_r}")
    if not (0.0 <= float(overlap_h_r) < 1.0):
        raise ValueError(f"overlap_h_r 必须满足 0 <= r < 1，当前={overlap_h_r}")
    if slice_w <= 0 or slice_h <= 0:
        raise ValueError(f"slice_w/slice_h 必须 > 0，当前={slice_w}x{slice_h}")

    overlap_x = int(slice_w * overlap_w_r)
    overlap_y = int(slice_h * overlap_h_r)
    # 保险：即使浮点误差也保证步进至少 1 像素
    step_x = max(1, slice_w - overlap_x)
    step_y = max(1, slice_h - overlap_y)

    y_min = y_max = 0
    slices: list[tuple[int, int, int, int]] = []
    while y_max < ori_h:
        y_max = y_min + slice_h
        x_min = x_max = 0
        while x_max < ori_w:
            x_max = x_min + slice_w
            if y_max > ori_h or x_max > ori_w:
                xmax = min(ori_w, x_max)
                ymax = min(ori_h, y_max)
                xmin = max(0, xmax - slice_w)
                ymin = max(0, ymax - slice_h)
                slices.append((xmin, ymin, xmax, ymax))
            else:
                slices.append((x_min, y_min, x_max, y_max))
            x_min = x_min + step_x
            if x_min >= ori_w:
                break
        y_min = y_min + step_y
        if y_min >= ori_h:
            break
    return slices


def slice_image(im: np.ndarray, slices: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """对图像进行切片，返回裁剪后的图像列表。

    Args:
        im: numpy 数组形式的图像（HWC）。
        slices: ``(xmin, ymin, xmax, ymax)`` 元组列表。

    Returns:
        裁剪后的图像 numpy 数组列表。
    """
    return [im[s[1]:s[3], s[0]:s[2]] for s in slices]


def _ensure_shapely() -> None:
    """按需安装/导入 shapely（与 ultralytics DOTA 切分一致）。"""
    from ultralytics.utils.checks import check_requirements

    check_requirements("shapely>=2.0.0")


def intersect_polygon_with_box(
    poly_xy: np.ndarray,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> list[np.ndarray]:
    """多边形与轴对齐矩形求交（真几何裁剪，非逐顶点 clip）。

    Args:
        poly_xy: 多边形顶点 ``(N, 2)``，绝对像素坐标。
        xmin: 矩形左边界。
        ymin: 矩形上边界。
        xmax: 矩形右边界。
        ymax: 矩形下边界。

    Returns:
        交多边形列表，每个为 ``(M, 2) float32``；无交时为空列表。
    """
    _ensure_shapely()
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
    from shapely.validation import make_valid

    pts = np.asarray(poly_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return []
    try:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = make_valid(poly)
        inter = poly.intersection(box(float(xmin), float(ymin), float(xmax), float(ymax)))
    except Exception:
        return []

    out: list[np.ndarray] = []

    def _collect(geom: Any) -> None:
        if geom is None or geom.is_empty:
            return
        if isinstance(geom, Polygon):
            if geom.exterior is None:
                return
            coords = np.asarray(geom.exterior.coords, dtype=np.float32)
            if len(coords) >= 4:  # 闭合环至少 4 点（含重复闭合点）
                ring = coords[:-1] if np.allclose(coords[0], coords[-1]) else coords
                if len(ring) >= 3:
                    out.append(ring.astype(np.float32))
            return
        if isinstance(geom, MultiPolygon | GeometryCollection):
            for g in geom.geoms:
                _collect(g)

    _collect(inter)
    return out


def clip_instances_to_box(
    instances: Instances,
    xmin: int,
    xmax: int,
    ymin: int,
    ymax: int,
) -> None:
    """将实例裁剪到指定矩形（原图像素系，原地修改）。

    bbox / keypoints 用边界 clip；segments 用多边形∩矩形真交，
    并按交结果重算 bbox。交为空或退化为点/线时，对应实例 bbox 置零以便后续过滤。

    Args:
        instances: 绝对坐标、xyxy 格式的 Instances。
        xmin: 左边界。
        xmax: 右边界。
        ymin: 上边界。
        ymax: 下边界。
    """
    instances.convert_bbox(format="xyxy")
    has_seg = instances.segments is not None and len(instances.segments) == len(instances.bboxes)
    if has_seg:
        new_bboxes = instances.bboxes.copy()
        new_segs = instances.segments.copy()
        for i in range(len(instances.bboxes)):
            parts = intersect_polygon_with_box(instances.segments[i], xmin, ymin, xmax, ymax)
            if not parts:
                new_bboxes[i] = 0
                new_segs[i] = 0
                continue
            # 多片交时取面积最大的一片写入固定长度 segments 槽位
            best = max(parts, key=lambda p: float(cv2_contour_area(p)))
            # 重采样到原 segments 点数，保持 Instances 数组形状
            n_pts = new_segs.shape[1]
            new_segs[i] = _resample_poly(best, n_pts)
            new_bboxes[i] = np.array(
                [best[:, 0].min(), best[:, 1].min(), best[:, 0].max(), best[:, 1].max()],
                dtype=new_bboxes.dtype,
            )
        instances.update(new_bboxes, new_segs)
    else:
        instances.bboxes[:, [0, 2]] = instances.bboxes[:, [0, 2]].clip(xmin, xmax)
        instances.bboxes[:, [1, 3]] = instances.bboxes[:, [1, 3]].clip(ymin, ymax)

    if instances.keypoints is not None:
        instances.keypoints[..., 0] = instances.keypoints[..., 0].clip(xmin, xmax)
        instances.keypoints[..., 1] = instances.keypoints[..., 1].clip(ymin, ymax)


def cv2_contour_area(poly: np.ndarray) -> float:
    """多边形面积（依赖 OpenCV）。

    Args:
        poly: ``(N, 2)`` 顶点。

    Returns:
        面积绝对值。
    """
    import cv2

    return float(abs(cv2.contourArea(poly.astype(np.float32))))


def _resample_poly(poly: np.ndarray, n: int) -> np.ndarray:
    """将多边形重采样为固定点数。

    Args:
        poly: ``(M, 2)``。
        n: 目标点数。

    Returns:
        ``(n, 2) float32``。
    """
    from openly.modules.training.models.yolo.ultralytics.utils.ops import resample_segments

    return resample_segments([np.asarray(poly, dtype=np.float32)], n=n)[0]


def compare_ori_clip_instances(
    instances_ori: Instances,
    instances_clip: Instances,
    ori_w: int,
    ori_h: int,
    min_area_ratio: float = _MIN_AREA_RATIO,
) -> tuple[Instances, list[int]]:
    """比较原图实例和切片实例，筛除过小的碎片。

    与 SAHI ``min_area_ratio`` 一致：裁剪面积 / 原面积 < 阈值则丢弃。

    Args:
        instances_ori: 原图的 Instances。
        instances_clip: 切片的 Instances。
        ori_w: 原图宽度。
        ori_h: 原图高度。
        min_area_ratio: 最小保留面积比。

    Returns:
        ``(filtered_instances, good_indices)`` 元组。
    """
    from openly.modules.training.models.yolo.ultralytics.utils.instance import Instances

    good: list[int] = []
    kept: list[Instances] = []
    for i in range(len(instances_clip)):
        instance_ori = instances_ori[i] if i < len(instances_ori) else instances_ori[-1]
        instance_clip = instances_clip[i]
        w_clip = float((instance_clip.bboxes[:, 2] - instance_clip.bboxes[:, 0]).max())
        h_clip = float((instance_clip.bboxes[:, 3] - instance_clip.bboxes[:, 1]).max())
        if w_clip < 1 or h_clip < 1:
            continue
        ori_area = float(instance_ori.bbox_areas[0]) + 1e-6
        clip_area = float(instance_clip.bbox_areas[0])
        if clip_area / ori_area < min_area_ratio:
            continue
        # 分割：再按 mask 面积比过滤一次
        if (
            instance_clip.segments is not None
            and len(instance_clip.segments)
            and hasattr(instance_clip, "segments_area")
        ):
            seg_clip = float(instance_clip.segments_area(ori_w, ori_h)[0])
            seg_ori = float(instance_ori.segments_area(ori_w, ori_h)[0]) + 1e-6
            if seg_clip / seg_ori < min_area_ratio:
                continue
        good.append(i)
        kept.append(instance_clip)
    if kept:
        return Instances.concatenate(kept), good
    return Instances(
        bboxes=np.zeros((0, 4), dtype=np.float32),
        segments=np.zeros((0, 0, 2), dtype=np.float32),
        keypoints=None,
        bbox_format="xyxy",
        normalized=False,
    ), good


def clip_label_to_slice(label: dict[str, Any], slc: tuple[int, int, int, int]) -> dict[str, Any]:
    """将一张图的 YOLO 标签裁剪到切片坐标系（纯内存）。

    有 segments 时用多边形∩切片真交并重算 bbox；仅 bbox 时用边界 clip。

    Args:
        label: 含 ``shape`` / ``cls`` / ``bboxes`` / ``segments`` 的原图标签
            （归一化 xywh）。
        slc: ``(xmin, ymin, xmax, ymax)`` 切片窗口。

    Returns:
        切片标签字典：``shape`` 为切片高宽，坐标已归一化到切片尺寸；
        无有效目标时 ``cls`` / ``bboxes`` 为空。
    """
    from openly.modules.training.models.yolo.ultralytics.utils.instance import Instances
    from openly.modules.training.models.yolo.ultralytics.utils.ops import xyxy2xywh

    ori_h, ori_w = int(label["shape"][0]), int(label["shape"][1])
    xmin, ymin, xmax, ymax = slc
    slice_w, slice_h = xmax - xmin, ymax - ymin

    cls = np.asarray(label["cls"], dtype=np.float32)
    bboxes = np.asarray(label["bboxes"], dtype=np.float32)
    if bboxes.ndim == 1:
        bboxes = bboxes.reshape(0, 4)
    if cls.ndim == 1:
        cls = cls.reshape(-1, 1) if cls.size else np.zeros((0, 1), dtype=np.float32)

    segments = label.get("segments") or []
    has_segments = len(segments) == len(bboxes) and len(bboxes) > 0

    out: dict[str, Any] = {
        "im_file": label["im_file"],
        "shape": (slice_h, slice_w),
        "cls": np.zeros((0, 1), dtype=np.float32),
        "bboxes": np.zeros((0, 4), dtype=np.float32),
        "segments": [],
        "keypoints": label.get("keypoints"),
        "normalized": True,
        "bbox_format": "xywh",
    }

    if len(bboxes) == 0:
        return out

    # ── 有分割：逐实例多边形真交（可一对多展开）────────────────
    if has_segments:
        new_cls: list[np.ndarray] = []
        new_bboxes: list[np.ndarray] = []
        new_segs: list[np.ndarray] = []
        for i in range(len(bboxes)):
            seg = np.asarray(segments[i], dtype=np.float64)
            if seg.ndim != 2 or len(seg) < 3:
                continue
            # 标签 segments 与 bboxes 同为归一化坐标
            seg_abs = seg.copy()
            seg_abs[:, 0] *= ori_w
            seg_abs[:, 1] *= ori_h
            ori_area = float(cv2_contour_area(seg_abs.astype(np.float32))) + 1e-6
            parts = intersect_polygon_with_box(seg_abs, xmin, ymin, xmax, ymax)
            for part in parts:
                area = float(cv2_contour_area(part))
                if area / ori_area < _MIN_AREA_RATIO:
                    continue
                x1, y1 = float(part[:, 0].min()), float(part[:, 1].min())
                x2, y2 = float(part[:, 0].max()), float(part[:, 1].max())
                if (x2 - x1) < 1 or (y2 - y1) < 1:
                    continue
                # 平移到切片坐标并归一化
                part_n = part.copy()
                part_n[:, 0] = (part_n[:, 0] - xmin) / slice_w
                part_n[:, 1] = (part_n[:, 1] - ymin) / slice_h
                box_xyxy = np.array(
                    [
                        (x1 - xmin) / slice_w,
                        (y1 - ymin) / slice_h,
                        (x2 - xmin) / slice_w,
                        (y2 - ymin) / slice_h,
                    ],
                    dtype=np.float32,
                )
                new_cls.append(cls[i].reshape(1))
                new_bboxes.append(xyxy2xywh(box_xyxy.reshape(1, 4))[0])
                new_segs.append(part_n.astype(np.float32))

        if new_cls:
            out["cls"] = np.concatenate(new_cls, 0).astype(np.float32).reshape(-1, 1)
            out["bboxes"] = np.stack(new_bboxes, 0).astype(np.float32)
            out["segments"] = new_segs
        return out

    # ── 仅检测框：边界 clip ───────────────────────────────────
    import copy

    instances = Instances(
        bboxes.copy(),
        None,
        None,
        bbox_format="xywh",
        normalized=True,
    )
    instances_ori = copy.deepcopy(instances)
    instances_ori.denormalize(ori_w, ori_h)
    instances_ori.convert_bbox(format="xyxy")

    instances.denormalize(ori_w, ori_h)
    instances.convert_bbox(format="xyxy")
    clip_instances_to_box(instances, xmin, xmax, ymin, ymax)

    if len(instances) == 0:
        return out

    instances, good = compare_ori_clip_instances(instances_ori, instances, ori_w, ori_h)
    if not good:
        return out

    cls = cls[good]
    instances.add_padding(-xmin, -ymin)
    instances.normalize(slice_w, slice_h)
    instances.convert_bbox(format="xywh")

    out["cls"] = cls.astype(np.float32).reshape(-1, 1)
    out["bboxes"] = np.asarray(instances.bboxes, dtype=np.float32)
    return out
