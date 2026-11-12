"""SAHI 风格切片预测结果合并。

detect / segment 统一走 **逐类 Greedy-NMM + IOS**：
重叠半框并成外接框、置信度取 max，避免 NMS 拆碎跨界目标，
也避免 ``cls * 7680`` 在大图上跨类误抑制。
"""

from __future__ import annotations

import copy

import cv2
import numpy as np
import torch

# SAHI predict 默认：GREEDYNMM + IOS + 0.5
_DEFAULT_MATCH_METRIC = "IOS"
_DEFAULT_MATCH_THRESHOLD = 0.5
# 与 SegmentationValidator 默认 mask 分辨率一致：imgsz / 4
_PROTO_DOWN = 4


def proto_mask_hw(ori_h: int, ori_w: int) -> tuple[int, int]:
    """原图对应的 proto 栅格高宽（``imgsz // 4``）。"""
    return max(1, int(ori_h) // _PROTO_DOWN), max(1, int(ori_w) // _PROTO_DOWN)


def paste_proto_mask(
    dst: np.ndarray,
    mask: np.ndarray | None,
    slice_box: tuple | None,
    ori_h: int,
    ori_w: int,
) -> None:
    """把切片 proto mask 贴到原图 proto 栅格（就地 OR）。

    Args:
        dst: ``(H/4, W/4)`` 画布。
        mask: 切片 proto 二值 mask。
        slice_box: 切片在原图的 ``(x1, y1, x2, y2)``。
        ori_h: 原图高。
        ori_w: 原图宽。
    """
    if mask is None:
        return
    mask = np.asarray(mask)
    if mask.size == 0:
        return
    if mask.ndim == 3:
        mask = mask[0]
    mh, mw = dst.shape
    if slice_box is None:
        if mask.shape != dst.shape:
            mask = cv2.resize(mask.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST)
        np.maximum(dst, mask, out=dst)
        return
    x1, y1, x2, y2 = (int(v) for v in slice_box)
    gx1, gy1 = x1 // _PROTO_DOWN, y1 // _PROTO_DOWN
    gx2 = min(mw, max(gx1 + 1, x2 // _PROTO_DOWN))
    gy2 = min(mh, max(gy1 + 1, y2 // _PROTO_DOWN))
    gw, gh = gx2 - gx1, gy2 - gy1
    if gw <= 0 or gh <= 0:
        return
    resized = cv2.resize(mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST)
    np.maximum(dst[gy1:gy2, gx1:gx2], resized, out=dst[gy1:gy2, gx1:gx2])


def _as_tensor(x: torch.Tensor | np.ndarray | None) -> torch.Tensor | None:
    """将输入转为 CPU float tensor。"""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.asarray(x))
    return x.detach().cpu() if x.is_cuda else x


def _box_area_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """xyxy 框面积。"""
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def _pairwise_iou_ios(
    boxes: torch.Tensor,
    metric: str = "IOS",
) -> torch.Tensor:
    """计算 N×N IoU 或 IoS 矩阵。

    Args:
        boxes: ``(N, 4)`` xyxy。
        metric: ``IOU`` 或 ``IOS``（交 / 较小框面积）。

    Returns:
        ``(N, N)`` 相似度矩阵。
    """
    n = boxes.shape[0]
    if n == 0:
        return torch.zeros((0, 0), dtype=boxes.dtype)
    area = _box_area_xyxy(boxes)
    lt = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    rb = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    if metric.upper() == "IOS":
        smaller = torch.minimum(area[:, None], area[None, :])
        return inter / (smaller + 1e-9)
    union = area[:, None] + area[None, :] - inter
    return inter / (union + 1e-9)


def greedy_nmm(
    boxes_xyxy: torch.Tensor,
    scores: torch.Tensor,
    match_threshold: float = _DEFAULT_MATCH_THRESHOLD,
    match_metric: str = _DEFAULT_MATCH_METRIC,
) -> dict[int, list[int]]:
    """Greedy Non-Maximum Merging（对齐 SAHI）。

    按置信度从高到低选 keeper，将与之匹配的低分框并入，而不是丢弃。

    Args:
        boxes_xyxy: ``(N, 4)``。
        scores: ``(N,)``。
        match_threshold: 匹配阈值。
        match_metric: ``IOU`` / ``IOS``。

    Returns:
        ``{keep_idx: [merged_idx, ...]}``；merged 列表不含 keep 自身。
    """
    n = int(boxes_xyxy.shape[0])
    if n == 0:
        return {}
    if n == 1:
        return {0: []}

    sim = _pairwise_iou_ios(boxes_xyxy, match_metric)
    order = scores.argsort(descending=True).tolist()
    merge_to = [-1] * n
    keep_to_merge: dict[int, list[int]] = {}

    for idx in order:
        if merge_to[idx] >= 0:
            continue
        merge_to[idx] = idx
        keep_to_merge[idx] = []
        for other in order:
            if other == idx or merge_to[other] >= 0:
                continue
            if float(sim[idx, other]) >= match_threshold:
                merge_to[other] = idx
                keep_to_merge[idx].append(other)
    return keep_to_merge


def _union_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """多框外接矩形 → ``(4,)`` xyxy。"""
    return torch.stack(
        [
            boxes[:, 0].min(),
            boxes[:, 1].min(),
            boxes[:, 2].max(),
            boxes[:, 3].max(),
        ]
    )


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """xywh → xyxy。"""
    out = boxes.clone()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def _xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """xyxy → xywh。"""
    out = boxes.clone()
    out[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2
    out[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def _poly_union_to_segment(segs: list[np.ndarray]) -> np.ndarray | None:
    """多段多边形 shapely 并集，取面积最大外环（不栅格化全图）。

    Args:
        segs: 原图像素坐标多边形列表。

    Returns:
        ``(M, 2)`` 轮廓，或 ``None``。
    """
    from ultralytics.utils.checks import check_requirements

    check_requirements("shapely>=2.0.0")
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
    from shapely.ops import unary_union
    from shapely.validation import make_valid

    polys: list[Polygon] = []
    for seg in segs:
        arr = np.asarray(seg, dtype=np.float64)
        if arr.ndim != 2 or len(arr) < 3:
            continue
        try:
            p = Polygon(arr)
            if not p.is_valid:
                p = make_valid(p)
            if isinstance(p, Polygon) and not p.is_empty:
                polys.append(p)
            elif isinstance(p, MultiPolygon | GeometryCollection):
                for g in p.geoms:
                    if isinstance(g, Polygon) and not g.is_empty:
                        polys.append(g)
        except Exception:
            continue
    if not polys:
        return None
    try:
        merged = unary_union(polys)
    except Exception:
        return None
    if merged.is_empty:
        return None
    if isinstance(merged, Polygon):
        cand = [merged]
    elif isinstance(merged, MultiPolygon):
        cand = list(merged.geoms)
    elif isinstance(merged, GeometryCollection):
        cand = [g for g in merged.geoms if isinstance(g, Polygon)]
    else:
        return None
    if not cand:
        return None
    best = max(cand, key=lambda g: g.area)
    if best.exterior is None:
        return None
    coords = np.asarray(best.exterior.coords, dtype=np.float32)
    if len(coords) >= 4 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    return coords if len(coords) >= 3 else None


def filter_by_conf(
    result: SliceResults,
    conf_thres: float,
) -> SliceResults:
    """按置信度阈值过滤合并结果。

    Args:
        result: 合并后的结果。
        conf_thres: 最终对外使用的 conf 阈值。

    Returns:
        过滤后的 ``SliceResults``。
    """
    if result.conf is None or result.bboxes is None or len(result.bboxes) == 0:
        return result
    conf = _as_tensor(result.conf).reshape(-1)
    keep = conf >= float(conf_thres)
    if bool(keep.all()):
        return result
    if not bool(keep.any()):
        return SliceResults(None, None, None, None)
    boxes = _as_tensor(result.bboxes)[keep]
    conf_k = conf[keep]
    cls = _as_tensor(result.cls)[keep] if result.cls is not None else None
    segs = None
    if result._segments is not None:
        segs = [s for s, k in zip(result._segments, keep.tolist()) if k]
    proto_masks = None
    if result._proto_masks is not None:
        proto_masks = [m for m, k in zip(result._proto_masks, keep.tolist()) if k]
    return SliceResults(boxes, segs, conf_k, cls, proto_masks=proto_masks)


class SliceResults:
    """SAHI 切片预测结果容器。

    存储每个切片的 bbox/segment/conf/cls，并通过访问器偏移到原图坐标。
    detect / segment 合并均走 ``merge``（Greedy-NMM）；``box_concate`` /
    ``concate`` 为兼容别名。
    """

    __slots__ = ("_bboxes", "_segments", "conf", "cls", "slice_box", "_proto_masks")

    def __init__(
        self,
        bboxes: torch.Tensor | np.ndarray | None = None,
        segments: torch.Tensor | np.ndarray | list | None = None,
        conf: torch.Tensor | np.ndarray | None = None,
        cls: torch.Tensor | np.ndarray | None = None,
        slice_box: torch.Tensor | np.ndarray | tuple | None = None,
        proto_masks: list[np.ndarray] | None = None,
    ) -> None:
        """初始化切片结果。

        Args:
            bboxes: 预测框 xywh (N, 4)，切片坐标系。
            segments: 分割多边形 xy (N, *, 2)，切片坐标系。
            conf: 置信度 (N,)。
            cls: 类别 (N,)。
            slice_box: 切片在原图的位置 (x1, y1, x2, y2)。
            proto_masks: 切片 proto 分辨率二值 mask 列表，与框一一对应。
        """
        self._bboxes = bboxes
        self._segments = segments
        self.conf = conf
        self.cls = cls
        self.slice_box = slice_box
        self._proto_masks = proto_masks

    # ── 坐标偏移访问器 ──

    @property
    def bboxes(self) -> torch.Tensor | np.ndarray | None:
        """返回偏移到原图坐标的 bbox（深拷贝）。"""
        boxes = copy.deepcopy(self._bboxes)
        if boxes is not None and self.slice_box is not None:
            sb = self.slice_box
            boxes[:, 0] = boxes[:, 0] + sb[0]
            boxes[:, 1] = boxes[:, 1] + sb[1]
        return boxes

    @property
    def segments(self) -> list | torch.Tensor | np.ndarray | None:
        """返回偏移到原图坐标的分割多边形（深拷贝）。"""
        segs = copy.deepcopy(self._segments)
        if segs is not None and self.slice_box is not None:
            sb = self.slice_box
            for seg in segs:
                seg[..., 0] = seg[..., 0] + sb[0]
                seg[..., 1] = seg[..., 1] + sb[1]
        return segs

    def nbboxes(self, w: int, h: int) -> torch.Tensor | np.ndarray | None:
        """返回归一化到 [0,1] 的偏移 bbox。

        Args:
            w: 图像宽度。
            h: 图像高度。
        """
        boxes = self.bboxes
        if boxes is not None:
            boxes[:, 0] = boxes[:, 0] / w
            boxes[:, 1] = boxes[:, 1] / h
            boxes[:, 2] = boxes[:, 2] / w
            boxes[:, 3] = boxes[:, 3] / h
        return boxes

    def nsegments(self, w: int, h: int) -> list | torch.Tensor | np.ndarray | None:
        """返回归一化到 [0,1] 的偏移分割多边形。

        Args:
            w: 图像宽度。
            h: 图像高度。
        """
        segs = self.segments
        if segs is not None:
            for seg in segs:
                seg[..., 0] = seg[..., 0] / w
                seg[..., 1] = seg[..., 1] / h
        return segs

    # ── 合并策略 ──

    @staticmethod
    def merge(
        slice_results: list[SliceResults],
        w: int | None = None,
        h: int | None = None,
        match_threshold: float = _DEFAULT_MATCH_THRESHOLD,
        match_metric: str = _DEFAULT_MATCH_METRIC,
    ) -> SliceResults:
        """逐类 Greedy-NMM 合并切片预测（detect / segment 统一入口）。

        - 框：检测框外接并集；置信度：组内 max（保留模型原始 conf）。
        - 有 mask 时：组内多边形并集后提轮廓，框仍用检测框并集。
          proto 轮廓在小目标上会缩成几像素，若用它重算 bbox，IoU 会从 0.9 掉到 0.5 以下。

        Args:
            slice_results: 各切片结果。
            w: 原图宽（分割并集需要；纯检测可省略）。
            h: 原图高。
            match_threshold: NMM 匹配阈值。
            match_metric: ``IOS``（推荐）或 ``IOU``。

        Returns:
            合并后的 ``SliceResults``（``slice_box=None``，坐标已在原图系）。
        """
        boxes_l: list[torch.Tensor] = []
        conf_l: list[torch.Tensor] = []
        cls_l: list[torch.Tensor] = []
        segs_flat: list[np.ndarray | None] = []
        proto_flat: list[np.ndarray | None] = []
        slice_boxes_flat: list[tuple | None] = []
        has_any_seg = False
        has_any_proto = False

        for result in slice_results:
            b = result.bboxes
            c = result.conf
            k = result.cls
            if b is None or c is None or k is None or len(b) == 0:
                continue
            b_t = _as_tensor(b).float()
            c_t = _as_tensor(c).float().reshape(-1)
            k_t = _as_tensor(k).float().reshape(-1)
            n = len(b_t)
            boxes_l.append(b_t)
            conf_l.append(c_t)
            cls_l.append(k_t)
            segs = result.segments
            if segs is not None and len(segs) == n:
                has_any_seg = True
                for s in segs:
                    segs_flat.append(np.asarray(s, dtype=np.float32))
            else:
                segs_flat.extend([None] * n)
            pm = result._proto_masks
            if pm is not None and len(pm) == n:
                has_any_proto = True
                proto_flat.extend(pm)
            else:
                proto_flat.extend([None] * n)
            sb = result.slice_box
            if sb is not None and not isinstance(sb, tuple):
                sb = tuple(int(v) for v in sb)
            slice_boxes_flat.extend([sb] * n)

        if not boxes_l:
            return SliceResults(None, None, None, None)

        boxes_xywh = torch.cat(boxes_l, 0)
        conf_all = torch.cat(conf_l, 0)
        cls_all = torch.cat(cls_l, 0)
        boxes_xyxy = _xywh_to_xyxy(boxes_xywh)
        proto_hw = proto_mask_hw(h, w) if has_any_proto and h and w else None

        out_boxes: list[torch.Tensor] = []
        out_conf: list[torch.Tensor] = []
        out_cls: list[torch.Tensor] = []
        out_segs: list[np.ndarray] = []
        out_proto: list[np.ndarray] = []

        for c_id in torch.unique(cls_all):
            mask = cls_all == c_id
            idxs = torch.where(mask)[0]
            sub_boxes = boxes_xyxy[idxs]
            sub_scores = conf_all[idxs]
            keep_map = greedy_nmm(sub_boxes, sub_scores, match_threshold, match_metric)

            for keep_local, merge_locals in keep_map.items():
                group_local = [keep_local, *merge_locals]
                group_global = [int(idxs[j]) for j in group_local]
                group_boxes = boxes_xyxy[group_global]
                group_scores = conf_all[group_global]

                # 框保持检测框并集。proto 轮廓外接框会把 10px 级目标缩掉，不能拿来替换框。
                merged_xyxy = _union_xyxy(group_boxes)
                merged_conf = group_scores.max()
                merged_seg: np.ndarray | None = None

                if has_any_seg:
                    group_segs = [segs_flat[g] for g in group_global if segs_flat[g] is not None]
                    if group_segs:
                        # shapely 多边形并集，避免 8K 全图栅格化
                        merged_seg = _poly_union_to_segment(group_segs)

                out_boxes.append(merged_xyxy)
                out_conf.append(merged_conf.reshape(()))
                out_cls.append(c_id.reshape(()))
                if has_any_seg:
                    out_segs.append(merged_seg if merged_seg is not None else np.zeros((0, 2), dtype=np.float32))
                if proto_hw is not None:
                    canvas = np.zeros(proto_hw, dtype=np.uint8)
                    for gidx in group_global:
                        paste_proto_mask(
                            canvas, proto_flat[gidx], slice_boxes_flat[gidx], int(h), int(w),
                        )
                    out_proto.append(canvas)

        if not out_boxes:
            return SliceResults(None, None, None, None)

        new_xyxy = torch.stack(out_boxes, 0)
        new_xywh = _xyxy_to_xywh(new_xyxy)
        new_conf = torch.stack(out_conf, 0)
        new_cls = torch.stack(out_cls, 0)
        new_segs = out_segs if has_any_seg else None
        new_proto = out_proto if proto_hw is not None else None
        return SliceResults(new_xywh, new_segs, new_conf, new_cls, proto_masks=new_proto)

    @staticmethod
    def concate(
        slice_results: list[SliceResults],
        w: int,
        h: int,
        match_threshold: float = _DEFAULT_MATCH_THRESHOLD,
        match_metric: str = _DEFAULT_MATCH_METRIC,
    ) -> SliceResults:
        """分割合并（兼容旧名）→ 统一 ``merge``。

        Args:
            slice_results: SliceResults 列表。
            w: 原图宽度。
            h: 原图高度。
            match_threshold: NMM 阈值。
            match_metric: ``IOS`` / ``IOU``。

        Returns:
            合并后的 SliceResults。
        """
        return SliceResults.merge(
            slice_results, w=w, h=h,
            match_threshold=match_threshold, match_metric=match_metric,
        )

    @staticmethod
    def box_concate(
        slice_results: list[SliceResults],
        match_threshold: float = _DEFAULT_MATCH_THRESHOLD,
        match_metric: str = _DEFAULT_MATCH_METRIC,
    ) -> SliceResults:
        """检测合并（兼容旧名）→ 统一 Greedy-NMM，不再使用 NMS / cls*7680。

        Args:
            slice_results: SliceResults 列表。
            match_threshold: NMM 阈值。
            match_metric: ``IOS`` / ``IOU``。

        Returns:
            合并后的 SliceResults（无 segments）。
        """
        return SliceResults.merge(
            slice_results,
            match_threshold=match_threshold,
            match_metric=match_metric,
        )

    def __repr__(self) -> str:
        n_bboxes = len(self._bboxes) if self._bboxes is not None else 0
        n_segs = len(self._segments) if self._segments is not None else 0
        return f"SliceResults(bboxes={n_bboxes}, segments={n_segs})"
