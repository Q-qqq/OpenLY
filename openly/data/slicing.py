"""SAHI 图像切片工具模块。

纯 Python/NumPy/OpenCV 实现，无 Qt 依赖。
将大图像切割为较小的图块，用于目标检测推理与标签切分。

从 ``APP/Data/sahi.py`` 完整迁移。
"""

from __future__ import annotations

import copy
import glob
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path
from random import sample
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from openly.share.datamodel import AnnotationInstances
from ultralytics_old.data.utils import IMG_FORMATS, cv2_readimg
from ultralytics_old.engine.results import Results
from ultralytics_old.utils import NUM_THREADS, PROGRESS_BAR

from openly.data.formats.labels import read_label_file, write_label_file as write_label_file_fmt
from openly.share.file_io import read_yaml, write_yaml

if TYPE_CHECKING:
    from ultralytics_old.utils.instance import Instances


# ═══════════════════════════════════════════════════════════
# 切片坐标计算
# ═══════════════════════════════════════════════════════════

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
        overlap_w_r: 水平重叠比例（0.0 ~ 1.0）。
        overlap_h_r: 垂直重叠比例（0.0 ~ 1.0）。

    Returns:
        ``(xmin, ymin, xmax, ymax)`` 元组列表。
    """
    overlap_x = int(slice_w * overlap_w_r)
    overlap_y = int(slice_h * overlap_h_r)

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
            x_min = x_max - overlap_x
        y_min = y_max - overlap_y
    return slices


def slice_image(im, slices: list[tuple[int, int, int, int]]) -> list:
    """对图像进行切片，返回裁剪后的图像列表。

    Args:
        im: numpy 数组形式的图像（HWC）。
        slices: ``(xmin, ymin, xmax, ymax)`` 元组列表。

    Returns:
        裁剪后的图像 numpy 数组列表。
    """
    slice_imgs = []
    for s in slices:
        slice_img = im[s[1] : s[3], s[0] : s[2]]
        slice_imgs.append(slice_img)
    return slice_imgs


def delete_extra_files(ori_dir: Path, files: list[Path]) -> None:
    """删除目录中所有不在给定列表中的文件。

    Args:
        ori_dir: 目标目录。
        files: 要保留的文件路径列表。
    """
    all_files = glob.glob(str(ori_dir / "*"), recursive=True)
    all_files = [Path(f) for f in all_files]
    for f in all_files:
        if f not in files:
            f.unlink()


# ═══════════════════════════════════════════════════════════
# SAHI 预测 → 原图坐标映射
# ═══════════════════════════════════════════════════════════

def predicts2OriPredicts(
    predicts: list[Results],
    slices: list[tuple[int, int, int, int]],
    ori_w: int,
    ori_h: int,
) -> Results:
    """将切片预测结果转换回原图坐标。

    处理 bbox 偏移和 segment→mask→合并流程。

    Args:
        predicts: 每个切片的 ultralytics Results 列表。
        slices: 每个切片的 ``(xmin, ymin, xmax, ymax)`` 坐标。
        ori_w: 原始图像宽度。
        ori_h: 原始图像高度。

    Returns:
        合并后的 ``Results`` 对象（坐标已映射到原图）。
    """
    boxes = []
    segments = []
    for predict, slc in zip(predicts, slices):
        if predict.boxes:
            _boxes = (
                torch.zeros_like(predict.boxes.data)
                if isinstance(predict.boxes.data, torch.Tensor)
                else np.zeros_like(predict.boxes.data)
            )
            _boxes[:, [0, 2]] = predict.boxes.data[:, [0, 2]] + slc[0]
            _boxes[:, [1, 3]] = predict.boxes.data[:, [1, 3]] + slc[1]
            boxes.append(_boxes)
        if predict.masks:
            segs = predict.masks.xy
            for i in range(len(segs)):
                segs[i][:, 0] = segs[i][:, 0] + slc[0]
                segs[i][:, 1] = segs[i][:, 1] + slc[1]
                segments.append(segs[i])

    if len(boxes):
        boxes = (
            torch.cat(boxes, dim=0)
            if isinstance(boxes[0], torch.Tensor)
            else np.concatenate(boxes, axis=0)
        )
    masks = None
    if len(segments):
        masks, boxes = segments2masks(
            segments,
            classes=boxes[:, -1].astype(int) if isinstance(boxes, np.ndarray) else boxes[:, -1].int(),
            conf=boxes[:, -2] if isinstance(boxes, np.ndarray) else boxes[:, -2],
            mask_w=ori_w,
            mask_h=ori_h,
        )

    return Results(None, None, None, boxes=boxes, masks=masks if masks else None)


# ═══════════════════════════════════════════════════════════
# 分割 → Mask / NMS / 重叠合并
# ═══════════════════════════════════════════════════════════

def segments2masks(
    segments: list[np.ndarray],
    classes: np.ndarray | torch.Tensor,
    conf: np.ndarray | torch.Tensor,
    mask_w: int,
    mask_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """将多边形分割标签转换为掩膜标签，去除同类重叠。

    Args:
        segments: 多边形列表，每个为 (N, 2) 的 numpy 数组。
        classes: 每个多边形的类别索引。
        conf: 每个多边形的置信度。
        mask_w: 掩膜宽度。
        mask_h: 掩膜高度。

    Returns:
        ``(masks, boxes)`` 元组 —— masks 为 (N, H, W) 二值掩膜，
        boxes 为 (N, 6) 数组 ``[x1, y1, x2, y2, conf, cls]``。
    """
    classes = np.asarray(classes)
    conf = np.asarray(conf)
    max_c = int(max(classes))
    masks = []
    boxes = []
    for c in range(max_c + 1):
        class_mask = classes == c
        if not class_mask.any():
            continue
        segs = [segments[i] for i in np.where(class_mask)[0]]
        c_conf = conf[class_mask]
        segs, filt_conf, filt_cls = segmentsNMS(
            np.array(segs, dtype=object), c_conf, c, mask_w, mask_h
        )
        for seg, cf, cl in zip(segs, filt_conf, filt_cls):
            if len(seg) < 3:
                continue
            m = np.zeros((mask_h, mask_w), dtype=np.uint8)
            cv2.fillPoly(m, [seg.astype(np.int32)], 1)
            masks.append(m)
            boxes.append(
                np.array(
                    [min(seg[:, 0]), min(seg[:, 1]), max(seg[:, 0]), max(seg[:, 1]), cf, cl],
                    dtype=np.float32,
                )
            )
    masks = np.array(masks) if masks else np.array([])
    boxes = np.array(boxes) if boxes else np.array([])
    return masks, boxes


def segmentsNMS(
    segments: np.ndarray,
    conf: np.ndarray,
    cls: int,
    mask_w: int,
    mask_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对分割标签按置信度排序进行 NMS，合并重叠段。

    Args:
        segments: 多边形数组。
        conf: 置信度数组。
        cls: 类别编号。
        mask_w: 掩膜宽度。
        mask_h: 掩膜高度。

    Returns:
        ``(segments, conf, classes)`` 元组。
    """
    order = conf.argsort()
    seg_list = list(segments)
    conf_list = list(conf)
    overlap_idx: list[int] = []
    while len(order) > 0:
        idx = order[-1]
        order = order[:-1]
        if len(order) == 0:
            break

        ious = []
        for i in order:
            try:
                iou = cv2.contourArea(
                    cv2.intersectConvexConvex(
                        seg_list[idx].astype(np.float32),
                        seg_list[i].astype(np.float32),
                    )[1]
                ) / (
                    cv2.contourArea(seg_list[idx].astype(np.float32))
                    + cv2.contourArea(seg_list[i].astype(np.float32))
                )
            except Exception:
                iou = 0.0
            ious.append(iou)
        ious = np.array(ious)
        overlap_order = order[ious > 0]
        if len(overlap_order) > 0:
            new_seg = overlapSegments(
                np.array([seg_list[i] for i in overlap_order]), mask_w, mask_h
            )
            new_conf = conf_list[overlap_order].mean()
            overlap_idx.extend(overlap_order.tolist())
            seg_list.append(new_seg)
            conf_list.append(new_conf)
        order = order[ious == 0]

    # Delete overlapped segments
    if overlap_idx:
        for idx in sorted(set(overlap_idx), reverse=True):
            if idx < len(seg_list):
                del seg_list[idx]
                del conf_list[idx]
    segs = np.array(seg_list, dtype=object)
    confs = np.array(conf_list)
    classes = np.ones_like(confs) * cls
    return segs, confs, classes


def overlapSegments(
    segments: np.ndarray,
    mask_w: int,
    mask_h: int,
) -> np.ndarray:
    """将多个重叠的分割多边形合并为一个外轮廓。

    Args:
        segments: 多边形数组。
        mask_w: 掩膜宽度。
        mask_h: 掩膜高度。

    Returns:
        合并后的外轮廓多边形 (N, 1, 2)。
    """
    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    for seg in segments:
        if len(seg) >= 3:
            cv2.fillPoly(mask, [seg.astype(np.int32)], 1)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return contours[0] if contours else np.array([[0, 0]])


# ═══════════════════════════════════════════════════════════
# 标签解析工具
# ═══════════════════════════════════════════════════════════


def img2label_path(img_path: str) -> str:
    """将图像路径转换为对应的 YOLO 标签文件路径。

    将路径中的 ``/images/`` 替换为 ``/labels/``，
    扩展名替换为 ``.txt``。

    Args:
        img_path: 图像文件路径。

    Returns:
        标签文件路径。
    """
    import os

    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return sb.join(img_path.rsplit(sa, 1)).rsplit(".", 1)[0] + ".txt"


def parse_yolo_label(label_path: str, img_path: str) -> "AnnotationInstances":
    """从 YOLO 格式标签文件解析 AnnotationInstances。

    自动检测标签格式（detect / segment / keypoints / obb）。
    坐标均为归一化值。

    Args:
        label_path: YOLO .txt 标签文件路径。
        img_path: 对应的图像文件路径（用于设置 im_file）。

    Returns:
        解析后的 AnnotationInstances 对象。
    """
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances
    from openly.share.datamodel.LYBox import Box, Bboxes
    from openly.share.datamodel.LYSegment import Segment, Segments
    from openly.share.datamodel.LYKeyPoint import KeyPoint, KeyPoints
    from openly.share.datamodel.LYOBB import OBB, OBBS

    if not Path(label_path).exists():
        return AnnotationInstances(normalized=True, im_file=img_path)

    lb = read_label_file(label_path)
    if not lb:
        return AnnotationInstances(normalized=True, im_file=img_path)

    n_cols = len(lb[0])  # 从第一行推断标签格式

    # ── OBB：cls cx cy w h angle（6 列）──────────────
    if n_cols == 6:
        obbs = []
        import math

        for row in lb:
            cls_id = int(row[0])
            cx, cy, w, h, angle = row[1:6]
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            offsets = np.array(
                [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]],
                dtype=np.float32,
            )
            rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
            corners = offsets @ rotation.T + np.array([cx, cy], dtype=np.float32)
            obbs.append(OBB(corners, cls=cls_id, conf=0.0))
        return AnnotationInstances(
            obbs=OBBS(obbs) if obbs else None,
            normalized=True,
            im_file=img_path,
        )

    # ── Detect：cls cx cy w h（5 列）─────────────────
    elif n_cols == 5:
        boxes = []
        for row in lb:
            cls_id = int(row[0])
            cx, cy, w, h = row[1:5]
            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            boxes.append(Box(x1, y1, x2, y2, cls=cls_id, conf=0.0))
        return AnnotationInstances(
            bboxes=Bboxes(boxes) if boxes else None,
            normalized=True,
            im_file=img_path,
        )

    # ── Keypoints：cls cx cy w h kx1 ky1 kv1 ...（5+3K 列）──
    elif n_cols > 5 and (n_cols - 5) % 3 == 0:
        boxes = []
        keypoints_list = []
        for row in lb:
            cls_id = int(row[0])
            cx, cy, w, h = row[1:5]
            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            boxes.append(Box(x1, y1, x2, y2, cls=cls_id, conf=0.0))
            kp_data = row[5:].reshape(-1, 3)
            keypoints_list.append(KeyPoint(kp_data, cls=cls_id, conf=0.0))
        return AnnotationInstances(
            bboxes=Bboxes(boxes) if boxes else None,
            keypoints=KeyPoints(keypoints_list) if keypoints_list else None,
            normalized=True,
            im_file=img_path,
        )

    # ── Segment：cls x1 y1 x2 y2 ...（变长偶数坐标）──
    elif n_cols > 5 and n_cols % 2 == 1:
        boxes_list = []
        segments_list = []
        for row in lb:
            c = int(row[0])
            coords = row[1:]
            points = coords.reshape(-1, 2)
            x_min, y_min = points.min(axis=0)
            x_max, y_max = points.max(axis=0)
            boxes_list.append(Box(x_min, y_min, x_max, y_max, cls=c, conf=0.0))
            segments_list.append(Segment(points, cls=c, conf=0.0))
        return AnnotationInstances(
            bboxes=Bboxes(boxes_list) if boxes_list else None,
            segments=Segments(segments_list) if segments_list else None,
            normalized=True,
            im_file=img_path,
        )

    # ── Fallback：尝试按 detect 解析 ─────────────────
    else:
        boxes = []
        for row in lb:
            cls_id = int(row[0])
            cx, cy, w, h = row[1:5]
            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            boxes.append(Box(x1, y1, x2, y2, cls=cls_id, conf=0.0))
        return AnnotationInstances(
            bboxes=Bboxes(boxes) if boxes else None,
            normalized=True,
            im_file=img_path,
        )


# ═══════════════════════════════════════════════════════════
# 实例比较 & 标签切片
# ═══════════════════════════════════════════════════════════

def compare_ori_clip_instances(
    instances_ori: Instances,
    instances_clip: Instances,
    ori_w: int,
    ori_h: int,
) -> tuple[Instances, list[int]]:
    """比较原图实例和切片实例，筛除过小的碎片。

    切片实例面积小于原实例 1/20 且 (宽<10 或 高<10) 的视为无效。

    Args:
        instances_ori: 原图的 Instances。
        instances_clip: 切片的 Instances。
        ori_w: 原图宽度。
        ori_h: 原图高度。

    Returns:
        ``(filtered_instances, good_indices)`` 元组。
    """
    good = []
    kept = []
    for i in range(len(instances_clip)):
        instance_ori = instances_ori[i] if i < len(instances_ori) else instances_ori[-1]
        instance_clip = instances_clip[i]
        w_clip = instance_clip.bboxes[:, 2] - instance_clip.bboxes[:, 0]
        h_clip = instance_clip.bboxes[:, 3] - instance_clip.bboxes[:, 1]
        area_ratio = instance_clip.bbox_areas[0] < instance_ori.bbox_areas[0] / 20
        too_small = (w_clip < 10).any() or (h_clip < 10).any()
        if area_ratio and too_small:
            continue
        if (
            instance_clip.segments is not None
            and hasattr(instance_clip, 'segments_area')
            and instance_clip.segments_area(ori_w, ori_h)[0]
            < instance_ori.segments_area(ori_w, ori_h)[0] / 20
            and too_small
        ):
            continue
        good.append(i)
        kept.append(instance_clip)
    if kept:
        return Instances.concatenate(kept), good
    # Return empty instances with same structure
    return instances_clip.__class__(
        bboxes=instances_clip._bboxes[:0] if len(instances_clip._bboxes) else None,
        segments=instances_clip._segments[:0] if len(instances_clip._segments) else None,
        keypoints=instances_clip.keypoints[:0] if instances_clip.keypoints is not None else None,
    ), good


def slice_apply_label(
    instances: Instances,
    im_file: str,
    ori_w: int,
    ori_h: int,
    classes: np.ndarray | torch.Tensor,
    slices: list[tuple[int, int, int, int]],
    slice_imgs_dir: Path,
    slice_labels_dir: Path,
    overlap_w_r: float,
    overlap_h_r: float,
) -> tuple[list[Path], list[Path], list[Path], list[Path], dict[str, np.ndarray]]:
    """对单张图像的标签进行切片，保存切片图像和标签。

    Args:
        instances: 归一化坐标的 Instances。
        im_file: 原图文件路径。
        ori_w: 原图宽度。
        ori_h: 原图高度。
        classes: 类别索引数组。
        slices: 切片坐标列表。
        slice_imgs_dir: 切片图像保存目录。
        slice_labels_dir: 切片标签保存目录。
        overlap_w_r: 水平重叠比例。
        overlap_h_r: 垂直重叠比例。

    Returns:
        ``(slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs)`` 元组。
    """
    if not isinstance(classes, torch.Tensor):
        classes = torch.tensor(classes)

    instances.denormalize(ori_w, ori_h)
    if len(instances._bboxes):
        instances.convert_bbox("xyxy")

    bg_img_ps = []
    bg_label_ps = []
    slice_img_ps = []
    slice_label_ps = []
    bg_imgs = {}
    im = cv2_readimg(im_file)
    im_name = Path(im_file).name

    for i, slc in enumerate(slices):
        instance = copy.deepcopy(instances)
        _classes = copy.deepcopy(classes)
        slice_w = slc[2] - slc[0]
        slice_h = slc[3] - slc[1]
        if len(instance):
            instance.clipMinMax(slc[0], slc[2], slc[1], slc[3])
            instance, good = compare_ori_clip_instances(instances, instance, ori_w, ori_h)
            slice_label_path = Path(slice_labels_dir) / f"{im_name.rsplit('.', 1)[0]}_{i}.txt"
            slice_img_path = Path(slice_imgs_dir) / f"{im_name.rsplit('.', 1)[0]}_{i}.{im_name.rsplit('.', 1)[-1]}"
            if good:
                _classes = _classes[good]
                instance.add_padding(-slc[0], -slc[1])
                instance.normalize(slice_w, slice_h)
                instance.save(slice_label_path, _classes, slice_w, slice_h)
                slice_label_ps.append(slice_label_path)
                slice_im = im[slc[1]:slc[3], slc[0]:slc[2]]
                cv2.imwrite(str(slice_img_path), slice_im)
                slice_img_ps.append(slice_img_path)
            else:
                bg_img_ps.append(slice_img_path)
                bg_label_ps.append(slice_label_path)
                bg_imgs[str(slice_img_path)] = im[slc[1]:slc[3], slc[0]:slc[2]]

    return slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs


def oneImageSlice(args: tuple) -> tuple:
    """多进程 worker：对单张图像执行标签切片。

    直接从文件系统读取图像和标签，不依赖 DatasetModel。

    Args:
        args: ``(img_path, slice_imgs_dir, slice_labels_dir,
               slice_w, slice_h, overlap_w_r, overlap_h_r)`` 元组。

    Returns:
        ``(img_path, slices, slice_img_ps, slice_label_ps,
          bg_img_ps, bg_label_ps, bg_imgs)`` 元组。
    """
    (
        img_path,
        slice_imgs_dir,
        slice_labels_dir,
        slice_w,
        slice_h,
        overlap_w_r,
        overlap_h_r,
    ) = args

    # ── 读取图像获取尺寸 ──
    im = cv2_readimg(img_path)
    im_h, im_w = im.shape[:2]

    # ── 解析标签文件 ──
    label_path = img2label_path(img_path)
    label = parse_yolo_label(label_path, img_path)
    label.ori_shape = (im_h, im_w)

    slices = get_sahi_slices(im_w, im_h, slice_w, slice_h, overlap_w_r, overlap_h_r)

    result = slice_apply_label(
        copy.deepcopy(label),
        label.im_file,
        im_w,
        im_h,
        label.get_cls_list(),
        slices,
        slice_imgs_dir,
        slice_labels_dir,
        overlap_w_r,
        overlap_h_r,
    )
    return (img_path, slices) + result


def ParseToDataset(
    dataset_dir: str,
    slice_w: int,
    slice_h: int,
    overlap_w_r: float,
    overlap_h_r: float,
    slice_dir: Path,
    bg_scale: float,
    train_val: str,
) -> None:
    """对数据集的 train/val 子集执行切片操作。

    直接从文件系统解析图像和标签，使用 ThreadPool 并行处理。

    Args:
        dataset_dir: 数据集根目录路径。
        slice_w: 切片宽度。
        slice_h: 切片高度。
        overlap_w_r: 水平重叠比例。
        overlap_h_r: 垂直重叠比例。
        slice_dir: 切片数据输出目录。
        bg_scale: 背景图像比例（相对于有效切片数）。
        train_val: ``"train"`` 或 ``"val"``。

    Raises:
        ProcessLookupError: 用户中断。
    """
    from openly.data.formats.labels import write_label_file

    slice_imgs_dir = Path(slice_dir) / train_val / "images"
    slice_labels_dir = Path(slice_dir) / train_val / "labels"
    slice_imgs_dir.mkdir(parents=True, exist_ok=True)
    slice_labels_dir.mkdir(parents=True, exist_ok=True)

    # ── 从文件系统收集图像路径 ──
    imgs_dir = Path(dataset_dir) / train_val / "images"
    img_paths: list[str] = []
    for ext in IMG_FORMATS:
        img_paths.extend(glob.glob(str(imgs_dir / f"*.{ext}")))
    img_paths = sorted(img_paths)

    PROGRESS_BAR.start(f"切图:{train_val}", "Start...", range=[0, len(img_paths)], permit_stop=True)

    slice_img_ps = []
    slice_label_ps = []
    bg_img_ps = []
    bg_label_ps = []
    bg_imgs = {}

    with ThreadPool(NUM_THREADS) as pool:
        results = pool.imap(
            func=oneImageSlice,
            iterable=zip(
                img_paths,
                repeat(slice_imgs_dir),
                repeat(slice_labels_dir),
                repeat(slice_w),
                repeat(slice_h),
                repeat(overlap_w_r),
                repeat(overlap_h_r),
            ),
        )
        for i, result in enumerate(results):
            img_path, slices = result[0], result[1]
            slice_img_p, slice_label_p = result[2], result[3]
            bg_img_p, bg_label_p = result[4], result[5]
            bg_img = result[6]
            slice_img_ps += slice_img_p
            slice_label_ps += slice_label_p
            bg_img_ps += bg_img_p
            bg_label_ps += bg_label_p
            bg_imgs.update(bg_img)

            PROGRESS_BAR.setValue(i + 1, f"{img_path}:切图数量{len(slices)}")
            if PROGRESS_BAR.isStop():
                PROGRESS_BAR.stop()
                PROGRESS_BAR.close()
                raise ProcessLookupError("Interrupt: 中断切图操作")

    # 保存无标签背景图像
    bg_num = int(bg_scale * len(slice_img_ps))
    bg_num = min(bg_num, len(bg_img_ps))
    PROGRESS_BAR.start(f"无标签背景:{train_val}", "save...", [0, bg_num], True)
    for j, img_p in enumerate(sample(bg_img_ps, bg_num)):
        idx = bg_img_ps.index(img_p)
        label_p = bg_label_ps[idx]
        im = bg_imgs[str(img_p)]
        cv2.imwrite(str(img_p), im)
        write_label_file(label_p, [])
        slice_img_ps.append(img_p)
        slice_label_ps.append(label_p)
        PROGRESS_BAR.setValue(j + 1, f"背景图：{img_p}")
        if PROGRESS_BAR.isStop():
            PROGRESS_BAR.stop()
            PROGRESS_BAR.close()
            raise ProcessLookupError("Interrupt: 中断切图操作")

    # 删除多余数据
    PROGRESS_BAR.start(f"删除多余样本:{train_val}", "delete...", [0, 0], True)
    delete_extra_files(slice_imgs_dir, slice_img_ps)
    delete_extra_files(slice_labels_dir, slice_label_ps)

    # 生成数据集总路径
    p = Path(slice_dir) / f"{train_val}.txt"
    imgs_dir = [
        str(img_dir).replace(str(Path(slice_dir)), ".").replace("\\", "/")
        for img_dir in slice_img_ps
    ]
    with open(p, "w") as f:
        f.writelines(img_dir + "\n" for img_dir in imgs_dir)
    PROGRESS_BAR.close()


def createSliceDataset(
    dataset_dir: str,
    slice_w: int,
    slice_h: int,
    overlap_w_r: float,
    overlap_h_r: float,
    slice_dir: Path,
    bg_scale: float,
) -> None:
    """创建切片数据集（train + val），生成 dataset.yaml。

    直接从文件系统解析数据集目录，不依赖 DatasetModel。

    Args:
        dataset_dir: 数据集根目录路径（包含 dataset.yaml）。
        slice_w: 切片宽度。
        slice_h: 切片高度。
        overlap_w_r: 水平重叠比例。
        overlap_h_r: 垂直重叠比例。
        slice_dir: 切片数据输出目录。
        bg_scale: 背景图像比例。
    """
    # ── 从 dataset.yaml 读取类别名称 ──
    yaml_path = Path(dataset_dir) / "dataset.yaml"
    if yaml_path.exists():
        data = read_yaml(yaml_path)
        names = data.get("names", {})
    else:
        names = {}

    ParseToDataset(dataset_dir, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, bg_scale, "train")
    ParseToDataset(dataset_dir, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, 1, "val")

    # 生成切片数据集参数
    dataset_cfg = {
        "names": names,
        "path": "./",
        "train": "train.txt",
        "val": "val.txt",
        "slice_w": slice_w,
        "slice_h": slice_h,
        "overlap_w_r": overlap_w_r,
        "overlap_h_r": overlap_h_r,
        "bg_scale": bg_scale,
    }
    write_yaml(Path(slice_dir) / "dataset.yaml", dataset_cfg)
    PROGRESS_BAR.close()
