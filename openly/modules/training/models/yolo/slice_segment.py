"""分割 / YOLOE 任务在线切片 Trainer / Validator / Predictor。"""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ultralytics.data.utils import polygons2masks
from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment import SegmentationPredictor, SegmentationTrainer
from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer, YOLOESegTrainer
from ultralytics.utils import LOGGER, RANK, colorstr, ops
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.metrics import SegmentMetrics, mask_iou
from ultralytics.utils.torch_utils import unwrap_model

from openly.modules.training.models.slice_results import (
    SliceResults,
    filter_by_conf,
    proto_mask_hw,
)
from openly.modules.training.models.slice_utils import get_sahi_slices
from openly.modules.training.models.yolo.slice_detect import (
    SliceDetectValidator,
    _infer_slices_batched,
    _nmm_args,
    _apply_predict_cfg,
    _reject_native_tile,
    _slice_args,
    _slice_conf,
    _slice_enabled,
    build_slice_dataset,
    sort_pred_by_conf,
)


# 切片验证时每切片最多还原的 proto mask 数（与 ultralytics 默认 process_mask 一致）
_SLICE_VAL_MAX_MASKS = 50


def _to_shapely_polygon(seg: np.ndarray):
    """像素多边形 → shapely Polygon（无效则 None）。"""
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    arr = np.asarray(seg, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 3:
        return None
    try:
        p = Polygon(arr)
        if not p.is_valid:
            p = make_valid(p)
        if p.is_empty:
            return None
        if p.geom_type == "Polygon":
            return p
        if p.geom_type == "MultiPolygon":
            return max(p.geoms, key=lambda g: g.area)
    except Exception:
        return None
    return None


def _proto_masks_to_segments(
    masks: torch.Tensor,
    imgsz: tuple[int, int] | list[int],
    ori_shape: tuple[int, int],
    ratio_pad: Any,
) -> list[np.ndarray]:
    """从二值 mask 提取轮廓，映射到切片像素坐标。

    小目标（数像素级）必须在切片分辨率提轮廓：proto（``imgsz/4``）上
    一个 9px 点只剩约 2 个像素，``approxPolyDP`` 会把多边形压没。

    Args:
        masks: ``(N, mh, mw)`` 二值 mask，可为 proto 或已升采样到 ``imgsz``。
        imgsz: letterbox 后的 ``(h, w)``。
        ori_shape: 切片原图 ``(h, w)``。
        ratio_pad: letterbox 的 ratio/pad。

    Returns:
        切片坐标系多边形列表。
    """
    if masks is None or len(masks) == 0:
        return []
    m = masks.detach().cpu().numpy().astype(np.uint8, copy=False)
    mh, mw = int(m.shape[1]), int(m.shape[2])
    ih, iw = int(imgsz[0]), int(imgsz[1])
    sx, sy = iw / max(mw, 1), ih / max(mh, 1)
    empty = np.zeros((0, 2), dtype=np.float32)
    segs: list[np.ndarray] = []
    for mi in range(m.shape[0]):
        conts, _ = cv2.findContours(m[mi], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not conts:
            segs.append(empty)
            continue
        best = max(conts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        best[:, 0] *= sx
        best[:, 1] *= sy
        coords = ops.scale_coords(
            (ih, iw), torch.from_numpy(best), ori_shape, ratio_pad=ratio_pad,
        ).numpy().astype(np.float32)
        # epsilon 按切片像素计；在 proto 坐标上用 1.5 相当于原图 6px，会毁掉小目标
        if len(coords) >= 3:
            approx = cv2.approxPolyDP(coords, epsilon=1.0, closed=True)
            if approx is not None and len(approx) >= 3:
                coords = approx.reshape(-1, 2).astype(np.float32)
        segs.append(coords)
    return segs


def polygon_iou_matrix(
    gt_segs: list[np.ndarray],
    pred_segs: list[np.ndarray],
) -> torch.Tensor:
    """多边形 IoU 矩阵（shapely，避免 8K 全图栅格）。

    布局与 ``mask_iou`` / ``match_predictions`` 一致：行=GT，列=预测。

    Args:
        gt_segs: GT 多边形列表（长度须等于 GT 实例数）。
        pred_segs: 预测多边形列表（长度须等于预测实例数）。

    Returns:
        ``(M, N)`` IoU tensor，M=GT 数，N=预测数。
    """
    check_requirements("shapely>=2.0.0")
    m, n = len(gt_segs), len(pred_segs)
    out = torch.zeros((m, n), dtype=torch.float32)
    if m == 0 or n == 0:
        return out
    gts = [_to_shapely_polygon(s) for s in gt_segs]
    preds = [_to_shapely_polygon(s) for s in pred_segs]
    for i, g in enumerate(gts):
        if g is None:
            continue
        for j, p in enumerate(preds):
            if p is None:
                continue
            try:
                inter = g.intersection(p).area
                union = g.union(p).area
                out[i, j] = float(inter / (union + 1e-9))
            except Exception:
                continue
    return out


def _align_segs(segs: list[np.ndarray], n: int) -> list[np.ndarray]:
    """将多边形列表对齐到实例数（不足补空，多余截断）。"""
    empty = np.zeros((0, 2), dtype=np.float32)
    if len(segs) < n:
        segs = list(segs) + [empty] * (n - len(segs))
    return segs[:n]


def _gt_proto_masks(gt_segs: list[np.ndarray], ori_h: int, ori_w: int) -> torch.Tensor:
    """把原图 GT 多边形栅格化到 proto 分辨率（``imgsz // 4``）。

    对齐 ``SegmentationValidator._prepare_batch``：GT 与预测在同一
    ``H/4 × W/4`` 栅格上做 ``mask_iou``。
    """
    mh, mw = proto_mask_hw(ori_h, ori_w)
    if not gt_segs:
        return torch.zeros((0, mh, mw), dtype=torch.float32)
    masks: list[np.ndarray] = []
    for seg in gt_segs:
        arr = np.asarray(seg, dtype=np.float32)
        if arr.ndim != 2 or len(arr) < 3:
            masks.append(np.zeros((mh, mw), dtype=np.uint8))
            continue
        m = polygons2masks((ori_h, ori_w), [arr], color=1, downsample_ratio=4)
        masks.append(np.asarray(m[0], dtype=np.uint8))
    stacked = np.stack(masks, axis=0).astype(np.float32)
    if stacked.shape[1:] != (mh, mw):
        stacked = np.stack(
            [cv2.resize(x, (mw, mh), interpolation=cv2.INTER_NEAREST) for x in stacked],
            axis=0,
        )
    return torch.from_numpy(stacked)


class SliceSegmentValidator(SliceDetectValidator):
    """分割验证器：原图 NMM 合并后同时计 box / mask（多边形 IoU）mAP。"""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """初始化 SegmentMetrics，并标记 task=segment。

        Args:
            dataloader: 验证 DataLoader。
            save_dir: 结果目录。
            args: 参数。
            _callbacks: 回调。
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        self.args.task = "segment"
        self.metrics = SegmentMetrics()
        self.process = ops.process_mask

    def init_metrics(self, model: torch.nn.Module) -> None:
        """初始化指标；mask 处理函数与 SegmentationValidator 对齐。"""
        super().init_metrics(model)
        self.metrics = SegmentMetrics()
        self.process = ops.process_mask_native if self.args.save_json or self.args.save_txt else ops.process_mask

    def postprocess(self, preds: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        """分割后处理：与 ``SegmentationValidator.postprocess`` 对齐。

        默认 ``process_mask``（proto 分辨率，``upsample=False``）；
        ``save_json`` / ``save_txt`` 时改用 ``process_mask_native``。
        每切片最多保留 ``_SLICE_VAL_MAX_MASKS`` 个实例。
        """
        proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
        preds_box = DetectionValidator.postprocess(self, preds[0])
        imgsz = [4 * x for x in proto.shape[2:]]
        max_masks = min(
            _SLICE_VAL_MAX_MASKS,
            int(getattr(self.args, "max_det", _SLICE_VAL_MAX_MASKS) or _SLICE_VAL_MAX_MASKS),
        )
        for i, pred in enumerate(preds_box):
            coefficient = pred.pop("extra")
            n = int(pred["bboxes"].shape[0]) if pred.get("bboxes") is not None else 0
            if n > max_masks:
                pred["bboxes"] = pred["bboxes"][:max_masks]
                pred["conf"] = pred["conf"][:max_masks]
                pred["cls"] = pred["cls"][:max_masks]
                coefficient = coefficient[:max_masks]
            pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
        return preds_box

    def _process_batch(
        self, preds: dict[str, torch.Tensor], batch: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        """框 + mask 计分，与 ``SegmentationValidator._process_batch`` 一致。"""
        tp = DetectionValidator._process_batch(self, preds, batch)
        gt_cls = batch["cls"]
        if gt_cls.shape[0] == 0 or preds["cls"].shape[0] == 0:
            tp_m = np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)
        else:
            iou = mask_iou(batch["masks"].flatten(1), preds["masks"].flatten(1).float())
            tp_m = self.match_predictions(preds["cls"], gt_cls, iou).cpu().numpy()
        tp.update({"tp_m": tp_m})
        return tp

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        """缓冲切片框 + 多边形，凑齐后按原图合并计分。"""
        for si, pred in enumerate(preds):
            pbatch = self._prepare_batch(si, batch)
            # 框：letterbox → 切片像素
            boxes = pred.get("bboxes")
            if boxes is not None and len(boxes):
                boxes = ops.scale_boxes(
                    pbatch["imgsz"], boxes.clone(), pbatch["ori_shape"], pbatch["ratio_pad"],
                )
                xywh = ops.xyxy2xywh(boxes)
            else:
                xywh = torch.zeros((0, 4), device=self.device)

            conf = pred.get("conf")
            cls = pred.get("cls")
            if conf is None:
                conf = torch.zeros(0, device=self.device)
            if cls is None:
                cls = torch.zeros(0, device=self.device)

            # proto mask：计分用栅格；轮廓仅供可视化
            segments = None
            proto_masks = None
            masks = pred.get("masks")
            if masks is not None and len(masks) and len(xywh):
                proto_masks = [
                    m.detach().cpu().numpy().astype(np.uint8, copy=True) for m in masks
                ]
                segments = _proto_masks_to_segments(
                    masks, pbatch["imgsz"], pbatch["ori_shape"], pbatch["ratio_pad"],
                )

            ori_file = batch.get("ori_im_file", batch["im_file"])[si]
            if not isinstance(ori_file, str):
                ori_file = str(ori_file)
            slice_box = batch.get("slice_box", [(0, 0, 0, 0)])[si]
            if isinstance(slice_box, torch.Tensor):
                slice_box = tuple(int(v) for v in slice_box.tolist())
            else:
                slice_box = tuple(int(v) for v in slice_box)

            buf = self._ori_buffers.setdefault(
                ori_file,
                {"slice_results": [], "ori_shape": batch.get("ori_im_shape", pbatch["ori_shape"])[si]},
            )
            buf["slice_results"].append(
                SliceResults(
                    xywh.detach().cpu(),
                    segments,
                    conf.detach().cpu(),
                    cls.detach().cpu(),
                    slice_box,
                    proto_masks=proto_masks,
                )
            )
            if RANK == -1:
                dataset = self.dataloader.dataset
                expected = getattr(dataset, "slice_counts", {}).get(ori_file)
                if expected is not None and len(buf["slice_results"]) >= expected:
                    self._flush_ori_image(ori_file)

    def _flush_ori_image(self, ori_file: str) -> None:
        """合并原图预测，更新 box + mask 指标。"""
        buf = self._ori_buffers.pop(ori_file, None)
        if buf is None:
            return

        ori_shape = buf["ori_shape"]
        if isinstance(ori_shape, torch.Tensor):
            ori_h, ori_w = int(ori_shape[0]), int(ori_shape[1])
        else:
            ori_h, ori_w = int(ori_shape[0]), int(ori_shape[1])

        merged = SliceResults.concate(
            buf["slice_results"],
            ori_w,
            ori_h,
            match_threshold=self._match_threshold,
            match_metric=self._match_metric,
        )
        merged = filter_by_conf(merged, self._merge_conf)

        mh, mw = proto_mask_hw(ori_h, ori_w)
        if merged.bboxes is not None and len(merged.bboxes):
            pred_xyxy = ops.xywh2xyxy(merged.bboxes.clone())
            conf = merged.conf
            cls = merged.cls
            pred_segs = list(merged._segments or [])
            proto_list = list(merged._proto_masks or [])
            n_pred = int(pred_xyxy.shape[0])
            if len(pred_segs) < n_pred:
                pred_segs = pred_segs + [np.zeros((0, 2), dtype=np.float32)] * (n_pred - len(pred_segs))
            if len(proto_list) < n_pred:
                proto_list = proto_list + [None] * (n_pred - len(proto_list))
            pred_xyxy, conf, cls, extra = sort_pred_by_conf(
                pred_xyxy, conf, cls, extra=list(zip(pred_segs, proto_list)),
            )
            pred_segs = [e[0] for e in extra] if extra else []
            proto_list = [e[1] for e in extra] if extra else []
            if proto_list and proto_list[0] is not None:
                pred_masks = torch.from_numpy(np.stack(proto_list, 0)).float()
                if tuple(pred_masks.shape[-2:]) != (mh, mw):
                    pred_masks = torch.nn.functional.interpolate(
                        pred_masks.unsqueeze(1), size=(mh, mw), mode="nearest",
                    ).squeeze(1)
            else:
                pred_masks = torch.zeros((len(pred_xyxy), mh, mw), dtype=torch.float32)
        else:
            pred_xyxy = torch.zeros((0, 4))
            conf = torch.zeros(0)
            cls = torch.zeros(0)
            pred_segs = []
            pred_masks = torch.zeros((0, mh, mw), dtype=torch.float32)

        dataset = self.dataloader.dataset
        ori_labels = getattr(dataset, "ori_labels_by_file", {})
        gt = ori_labels.get(ori_file)
        gt_segs: list[np.ndarray] = []
        if gt is not None and len(gt.get("cls", [])):
            gt_cls = torch.as_tensor(gt["cls"]).reshape(-1).float()
            gt_xywh = torch.as_tensor(gt["bboxes"]).float()
            if gt_xywh.ndim == 1:
                gt_xywh = gt_xywh.reshape(0, 4)
            gt_xyxy = ops.xywh2xyxy(gt_xywh)
            gt_xyxy[:, [0, 2]] *= ori_w
            gt_xyxy[:, [1, 3]] *= ori_h
            raw_segs = gt.get("segments") or []
            empty = np.zeros((0, 2), dtype=np.float32)
            for seg in raw_segs:
                arr = np.asarray(seg, dtype=np.float32)
                if arr.ndim != 2 or len(arr) == 0:
                    gt_segs.append(empty)  # 占位，保持与 gt_cls 一一对应
                    continue
                # 标签 segments 为归一化坐标
                if arr.max() <= 1.5:
                    arr = arr.copy()
                    arr[:, 0] *= ori_w
                    arr[:, 1] *= ori_h
                gt_segs.append(arr)
        else:
            gt_cls = torch.zeros(0)
            gt_xyxy = torch.zeros((0, 4))

        n_gt = int(gt_cls.shape[0])
        gt_masks = _gt_proto_masks(_align_segs(gt_segs, n_gt), ori_h, ori_w)

        predn = {
            "bboxes": pred_xyxy.to(self.device),
            "conf": conf.to(self.device) if conf is not None else torch.zeros(0, device=self.device),
            "cls": cls.to(self.device) if cls is not None else torch.zeros(0, device=self.device),
            "masks": pred_masks.to(self.device),
        }
        pbatch = {
            "cls": gt_cls.to(self.device),
            "bboxes": gt_xyxy.to(self.device),
            "masks": gt_masks.to(self.device),
            "ori_shape": (ori_h, ori_w),
            "imgsz": (ori_h, ori_w),
            "ratio_pad": ((1.0, 1.0), (0.0, 0.0)),
            "im_file": ori_file,
        }
        if self.args.single_cls:
            predn["cls"] *= 0

        # box：DetectionValidator.box_iou；mask：SegmentationValidator.mask_iou
        stats = self._process_batch(predn, pbatch)

        self.seen += 1
        no_pred = predn["cls"].shape[0] == 0
        self.metrics.update_stats(
            {
                **stats,
                "target_cls": pbatch["cls"].cpu().numpy(),
                "target_img": np.unique(pbatch["cls"].cpu().numpy()),
                "conf": np.zeros(0) if no_pred else predn["conf"].cpu().numpy(),
                "pred_cls": np.zeros(0) if no_pred else predn["cls"].cpu().numpy(),
                "im_name": Path(ori_file).name,
            }
        )
        if self.args.plots:
            self.confusion_matrix.process_batch(predn, pbatch, conf=self._merge_conf)
        self._maybe_plot_ori(
            ori_file, ori_h, ori_w, predn, pbatch,
            pred_segs=pred_segs, gt_segs=gt_segs,
        )

    def get_desc(self) -> str:
        """返回含 Mask 列的表头。"""
        return ("%22s" + "%11s" * 10) % (
            "Class",
            "Images",
            "Instances",
            "Box(P",
            "R",
            "mAP50",
            "mAP50-95)",
            "Mask(P",
            "R",
            "mAP50",
            "mAP50-95)",
        )

    def gather_stats(self) -> None:
        """汇总各 GPU 的 box / seg 指标。"""
        super().gather_stats()
        self._gather_image_metrics(self.metrics.seg)


class SliceSegmentTrainer(SegmentationTrainer):
    """分割训练器：在线切片数据集 + 原图合并验证。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建在线切片分割数据集。"""
        gs = max(int(unwrap_model(self.model).stride.max() if self.model is not None else 0), 32)
        return build_slice_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=gs,
        )

    def get_validator(self) -> SliceSegmentValidator:
        """返回分割切片验证器。"""
        return SliceSegmentValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )


class SliceSegmentPredictor(SegmentationPredictor):
    """分割预测器：切片组 batch 推理后 Greedy-NMM + 多边形并集合并。"""

    def stream_inference(self, source=None, model=None, *args, cfg=None, **kwargs):
        """流式切片分割推理。``cfg`` 只更新本次参数，不进入模型。"""
        if not _slice_enabled(self.args):
            yield from super().stream_inference(source, model, *args, cfg=cfg, **kwargs)
            return

        _apply_predict_cfg(self, cfg)
        _reject_native_tile(self.args)
        slice_w, slice_h, overlap_w_r, overlap_h_r, _ = _slice_args(self.args)
        match_metric, match_threshold = _nmm_args(self.args)
        final_conf = float(getattr(self.args, "conf", 0.25) or 0.25)
        self.args.conf = min(_slice_conf(self.args), final_conf)

        if self.model is None:
            self.setup_model(model)

        with self._lock:
            self.setup_source(source if source is not None else self.args.source)
            if self.args.save or self.args.save_txt:
                (self.save_dir / "labels" if self.args.save_txt else self.save_dir).mkdir(
                    parents=True, exist_ok=True,
                )
            # write_results 用 _bases/_sources 给同名源分配不冲突的输出名
            self.seen, self.speed, self.pixels, self.windows, self.batch, self._bases = (
                0, None, None, [], None, set(),
            )
            self._sources = {}
            profilers = (
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
            )
            px = 0
            self.run_callbacks("on_predict_start")
            try:
                for self.batch in self.dataset:
                    self.run_callbacks("on_predict_batch_start")
                    paths, im0s, s = self.batch
                    results: list[Results] = []
                    last_im = None
                    for path, im0 in zip(paths, im0s):
                        ori_h, ori_w = im0.shape[:2]
                        slices = get_sahi_slices(
                            ori_w, ori_h, slice_w, slice_h, overlap_w_r, overlap_h_r,
                        )
                        with profilers[0]:
                            crops = [im0[slc[1]:slc[3], slc[0]:slc[2]] for slc in slices]
                        slice_results, last_im = _infer_slices_batched(
                            self, crops, slices, profilers, *args,
                            with_segments=True, **kwargs,
                        )
                        with profilers[2]:
                            merged = SliceResults.concate(
                                slice_results, ori_w, ori_h,
                                match_threshold=match_threshold,
                                match_metric=match_metric,
                            )
                            merged = filter_by_conf(merged, final_conf)
                            if merged.bboxes is not None and len(merged.bboxes):
                                xyxy = ops.xywh2xyxy(merged.bboxes)
                                data = torch.cat(
                                    [
                                        xyxy,
                                        merged.conf.reshape(-1, 1),
                                        merged.cls.reshape(-1, 1),
                                    ],
                                    dim=1,
                                )
                            else:
                                data = torch.zeros((0, 6))
                            masks_t = None
                            segs = merged._segments
                            if segs is not None and len(segs):
                                # 预算约 512MB：超出则只保留框，避免 8K×N mask OOM
                                nbytes = len(segs) * ori_h * ori_w
                                if nbytes <= 512 * 1024 * 1024:
                                    mask_list = []
                                    for seg in segs:
                                        m = np.zeros((ori_h, ori_w), dtype=np.uint8)
                                        arr = np.asarray(seg)
                                        if len(arr) >= 3:
                                            cv2.fillPoly(m, [arr.astype(np.int32)], 1)
                                        mask_list.append(m)
                                    masks_t = torch.from_numpy(np.stack(mask_list, axis=0))
                                else:
                                    LOGGER.warning(
                                        f"分割 mask 过大已跳过栅格化 "
                                        f"n={len(segs)} shape={ori_h}x{ori_w}，仅保留框"
                                    )
                            results.append(
                                Results(
                                    im0,
                                    path=path,
                                    names=self.model.names,
                                    boxes=data,
                                    masks=masks_t,
                                )
                            )

                    self.results = results
                    self.run_callbacks("on_predict_postprocess_end")
                    n = len(im0s)
                    for i in range(n):
                        self.seen += 1
                        if last_im is not None:
                            px += last_im.shape[2] * last_im.shape[3]
                        self.results[i].speed = {
                            "preprocess": profilers[0].dt * 1e3 / max(n, 1),
                            "inference": profilers[1].dt * 1e3 / max(n, 1),
                            "postprocess": profilers[2].dt * 1e3 / max(n, 1),
                        }
                        if (
                            self.args.verbose
                            or self.args.save
                            or self.args.save_txt
                            or self.args.save_crop
                            or self.args.show
                        ):
                            im_write = last_im if last_im is not None else self.preprocess([im0s[i]])
                            s[i] += self.write_results(i, Path(paths[i]), im_write, s)
                    if self.args.verbose:
                        LOGGER.info("\n".join(s))
                    self.run_callbacks("on_predict_batch_end")
                    yield from results
            finally:
                self.args.conf = final_conf
                if seen := self.seen:
                    t = tuple(x.t / seen * 1e3 for x in profilers)
                    self.speed = dict(zip(("preprocess", "inference", "postprocess"), t))
                    self.pixels = round(px / seen) if seen else None
                    if self.args.verbose:
                        LOGGER.info(
                            f"Speed: %.1fms preprocess, %.1fms inference, %.1fms postprocess per image"
                            % t
                        )
                if self.args.save or self.args.save_txt or self.args.save_crop:
                    nl = len(list(self.save_dir.glob("labels/*.txt")))
                    extra = (
                        f"\n{nl} label{'s' * (nl > 1)} saved to {self.save_dir / 'labels'}"
                        if self.args.save_txt else ""
                    )
                    LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}{extra}")
                self.run_callbacks("on_predict_end")


class SliceYOLOESegTrainer(YOLOESegTrainer):
    """YOLOE 分割训练器：保留 PE/多模态逻辑，数据集改为在线切片。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建 YOLOE 在线切片数据集。"""
        gs = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        return build_slice_dataset(
            self.args,
            img_path,
            batch,
            self.data,
            mode=mode,
            rect=False,
            stride=gs,
            multi_modal=mode == "train",
        )

    def get_validator(self) -> SliceSegmentValidator:
        """返回分割切片验证器。"""
        return SliceSegmentValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )


class SliceYOLOEPESegTrainer(YOLOEPESegTrainer):
    """YOLOE 微调训练器：类名已融入分类头，数据集改为在线切片。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建不带文本提示的 YOLOE 在线切片数据集。"""
        gs = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        # 类名已在 get_model 里融入分类卷积，切片样本不再附带文本
        return build_slice_dataset(
            self.args,
            img_path,
            batch,
            self.data,
            mode=mode,
            rect=False,
            stride=gs,
            multi_modal=False,
        )

    def get_validator(self) -> SliceSegmentValidator:
        """返回分割切片验证器。"""
        return SliceSegmentValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )
