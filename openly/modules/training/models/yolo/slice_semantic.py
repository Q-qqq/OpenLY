"""语义分割在线切片 Dataset / Trainer / Validator / Predictor。

与 detect/segment 不同：无框 NMM，按切片裁剪 PNG 掩膜训练，
推理后把 class map 拼回原图再计 mIoU。
"""

from __future__ import annotations

import random
from collections import OrderedDict
from copy import copy, deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from ultralytics.data.dataset import SemanticDataset
from ultralytics.engine.results import Results
from ultralytics.models.yolo.semantic import (
    SemanticSegmentationPredictor,
    SemanticSegmentationTrainer,
    SemanticSegmentationValidator,
)
from ultralytics.utils import LOGGER, RANK, colorstr, ops
from ultralytics.utils.patches import imread
from ultralytics.utils.torch_utils import unwrap_model

from openly.modules.training.models.slice_utils import get_sahi_slices
from openly.modules.training.models.yolo.slice_detect import (
    _apply_predict_cfg,
    _clamp_overlap,
    _reject_native_tile,
    _slice_args,
    _slice_enabled,
)


def merge_semantic_class_maps(
    slice_maps: list[np.ndarray],
    slice_boxes: list[tuple[int, int, int, int]],
    ori_h: int,
    ori_w: int,
) -> np.ndarray:
    """将切片 class map 拼回原图。

    规则：未写入处优先填入；重叠时前景覆盖背景；ignore(255) 不覆盖已有前景。

    Args:
        slice_maps: 各切片 ``(h, w)`` 类别图。
        slice_boxes: 对应原图窗口。
        ori_h: 原图高。
        ori_w: 原图宽。

    Returns:
        ``(ori_h, ori_w)`` uint8 类别图。
    """
    canvas = np.full((ori_h, ori_w), 255, dtype=np.uint8)  # 255 = 尚未写入
    for pred, slc in zip(slice_maps, slice_boxes):
        x1, y1, x2, y2 = (int(v) for v in slc)
        pred = np.asarray(pred)
        if pred.shape[:2] != (y2 - y1, x2 - x1):
            pred = cv2.resize(pred, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        region = canvas[y1:y2, x1:x2]
        unset = region == 255
        region[unset] = pred[unset]
        # 前景覆盖背景；ignore 不抢前景
        bg = region == 0
        fg = (pred != 0) & (pred != 255)
        region[bg & fg] = pred[bg & fg]
    canvas[canvas == 255] = 0
    return canvas


class SliceSemanticDataset(SemanticDataset):
    """语义在线切片数据集：展开窗口，读原图/掩膜后裁切。"""

    def __init__(self, *args: Any, data: dict, **kwargs: Any):
        """初始化并读取切片超参；强制关闭图像 cache。

        Args:
            data: 数据集配置。
            *args: 传给 ``SemanticDataset``。
            **kwargs: 含 ``hyp``。
        """
        from ultralytics.utils import DEFAULT_CFG

        hyp = kwargs.get("hyp", DEFAULT_CFG)
        (
            self.slice_w,
            self.slice_h,
            self.slice_overlap_w_r,
            self.slice_overlap_h_r,
            self.bg_scale,
        ) = _slice_args(hyp)
        self.slice_seed = int(getattr(hyp, "seed", 0) or 0)
        self.ori_labels_by_file: dict[str, dict[str, Any]] = {}
        self.slice_counts: dict[str, int] = {}
        self._ori_im_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ori_mask_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ori_cache_max = 2
        kwargs["cache"] = False
        # 切窗在 get_labels 里完成；原生 tile 会按切片 shape 再切一次
        _reject_native_tile(kwargs)
        kwargs["tile"] = False
        super().__init__(*args, data=data, **kwargs)

    def build_transforms(self, hyp):
        """切片训练关闭 mosaic/mixup/cutmix。"""
        if self.augment:
            hyp.mosaic = 0.0
            hyp.mixup = 0.0
            hyp.cutmix = 0.0
        return super().build_transforms(hyp)

    def get_labels(self) -> list[dict[str, Any]]:
        """加载原图语义标签并展开为切片样本。

        Returns:
            切片标签列表。
        """
        labels = super().get_labels()
        self.ori_labels_by_file = {lb["im_file"]: deepcopy(lb) for lb in labels}
        expanded: list[dict[str, Any]] = []
        bg_pool: list[dict[str, Any]] = []
        # 验证去掉全部背景切片；训练按 bg_scale 抽样
        keep_bg = bool(self.augment)

        for lb in labels:
            ori_h, ori_w = int(lb["shape"][0]), int(lb["shape"][1])
            slices = get_sahi_slices(
                ori_w, ori_h,
                self.slice_w, self.slice_h,
                self.slice_overlap_w_r, self.slice_overlap_h_r,
            )

            # 按掩膜裁剪判断前景（验证也要剔除纯背景，故始终尝试加载）
            full_mask = None
            try:
                from ultralytics.data.utils import read_mask

                full_mask = read_mask(lb["mask_file"], lb.get("mode", "L"))
                if self.label_mapping:
                    full_mask = self.convert_label(full_mask, inverse=False)
                full_mask = full_mask.astype(np.uint8, copy=False)
                if full_mask.shape[:2] != (ori_h, ori_w):
                    full_mask = cv2.resize(full_mask, (ori_w, ori_h), interpolation=cv2.INTER_NEAREST)
            except Exception:
                LOGGER.exception(f"语义切片加载掩膜失败 file={lb['im_file']}")
                full_mask = None

            n_kept = 0
            for slc in slices:
                sample = {
                    **lb,
                    "im_file": lb["im_file"],
                    "ori_im_file": lb["im_file"],
                    "ori_im_shape": (ori_h, ori_w),
                    "slice_box": tuple(int(v) for v in slc),
                    "shape": (slc[3] - slc[1], slc[2] - slc[0]),
                }
                if full_mask is not None:
                    x1, y1, x2, y2 = sample["slice_box"]
                    crop = full_mask[y1:y2, x1:x2]
                    has_fg = bool(np.any((crop > 0) & (crop < 255)))
                else:
                    has_fg = True  # 掩膜失败时保守保留，避免丢光样本
                if has_fg:
                    expanded.append(sample)
                    n_kept += 1
                else:
                    bg_pool.append(sample)
            self.slice_counts[lb["im_file"]] = n_kept

        if keep_bg and self.bg_scale > 0 and bg_pool:
            rng = random.Random(self.slice_seed)
            n_bg = min(len(bg_pool), int(self.bg_scale * max(len(expanded), 1)))
            if n_bg > 0:
                chosen = rng.sample(bg_pool, n_bg)
                expanded.extend(chosen)
                for sample in chosen:
                    self.slice_counts[sample["ori_im_file"]] = (
                        self.slice_counts.get(sample["ori_im_file"], 0) + 1
                    )

        if not expanded:
            LOGGER.warning("语义在线切片后样本为空，回退为全部背景切片")
            expanded = bg_pool
            for sample in expanded:
                self.slice_counts[sample["ori_im_file"]] = (
                    self.slice_counts.get(sample["ori_im_file"], 0) + 1
                )

        expanded.sort(key=lambda s: (s["ori_im_file"], s["slice_box"]))
        self.im_files = [lb["im_file"] for lb in expanded]
        self.mask_files = [lb["mask_file"] for lb in expanded]
        LOGGER.info(
            f"{getattr(self, 'prefix', '')}语义在线切片展开 "
            f"images={len(labels)} slices={len(expanded)} "
            f"slice={self.slice_w}x{self.slice_h}"
            + ("" if keep_bg else " (val 已剔除空切片)")
        )
        return expanded

    def _load_ori_image(self, im_file: str) -> np.ndarray:
        """小 LRU 读取原图。"""
        cached = self._ori_im_cache.get(im_file)
        if cached is not None:
            self._ori_im_cache.move_to_end(im_file)
            return cached
        im = imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image Not Found {im_file}")
        self._ori_im_cache[im_file] = im
        while len(self._ori_im_cache) > self._ori_cache_max:
            self._ori_im_cache.popitem(last=False)
        return im

    def _load_ori_mask(self, index: int, im_file: str, shape: tuple[int, int]) -> np.ndarray:
        """小 LRU 读取原图掩膜（按路径，不按切片索引）。"""
        cached = self._ori_mask_cache.get(im_file)
        if cached is not None:
            self._ori_mask_cache.move_to_end(im_file)
            return cached
        # _read_mask 读整张掩膜。load_mask 在原生 tile 下会再按窗口裁切。
        mask = self._read_mask(index, image_shape=shape)
        ori_h, ori_w = shape
        if mask.shape[:2] != (ori_h, ori_w):
            mask = cv2.resize(mask, (ori_w, ori_h), interpolation=cv2.INTER_NEAREST)
        if self.include_class is not None:
            mask = mask.copy()
            mask[~np.isin(mask, self.include_class)] = 255
        self._ori_mask_cache[im_file] = mask
        while len(self._ori_mask_cache) > self._ori_cache_max:
            self._ori_mask_cache.popitem(last=False)
        return mask

    def get_image_and_label(self, index: int, full: bool = False) -> dict[str, Any]:
        """裁切原图与语义掩膜，或在 ``full`` 时返回未裁切的原图。

        签名与 ``SemanticDataset.get_image_and_label`` 对齐。

        Args:
            index: 切片样本索引。
            full: 为 True 时返回原图和整张掩膜。

        Returns:
            含 ``img`` / ``semantic_mask`` / 切片元数据的字典。
        """
        label = deepcopy(self.labels[index])
        slc = label["slice_box"]
        ori_h, ori_w = label["ori_im_shape"]
        label.pop("shape", None)

        im = self._load_ori_image(label["im_file"])
        mask = self._load_ori_mask(index, label["im_file"], (ori_h, ori_w))
        if full:
            if im.ndim == 2:
                im = im[..., None]
            label["img"] = im
            label["semantic_mask"] = mask
            label["ori_shape"] = im.shape[:2]
            label["resized_shape"] = label["ori_shape"]
            label["ratio_pad"] = ((1.0, 1.0), (0.0, 0.0))
            return self.update_labels_info(label)

        crop = im[slc[1]:slc[3], slc[0]:slc[2]].copy()
        if crop.ndim == 2:
            crop = crop[..., None]
        mask_crop = mask[slc[1]:slc[3], slc[0]:slc[2]].copy()

        label["img"] = crop
        label["semantic_mask"] = mask_crop
        label["ori_shape"] = (crop.shape[0], crop.shape[1])
        label["resized_shape"] = label["ori_shape"]
        # LetterBox 入口只要 (gain_h, gain_w)；padding 由 apply_instances 再补成嵌套格式
        label["ratio_pad"] = (
            label["resized_shape"][0] / label["ori_shape"][0],
            label["resized_shape"][1] / label["ori_shape"][1],
        )
        if getattr(self, "rect", False):
            label["rect_shape"] = self.batch_shapes[self.batch[index]]
        return self.update_labels_info(label)


def build_slice_semantic_dataset(
    args: Any,
    img_path: str,
    batch: int | None,
    data: dict[str, Any],
    mode: str = "train",
    rect: bool = False,
    stride: int = 32,
) -> SliceSemanticDataset:
    """构建语义在线切片数据集。

    Args:
        args: ultralytics 配置。
        img_path: 图像路径。
        batch: batch 大小。
        data: data dict（须含 ``masks_dir``）。
        mode: ``train`` / ``val``。
        rect: 矩形推理。
        stride: 模型步长。

    Returns:
        ``SliceSemanticDataset``。
    """
    from ultralytics.data.utils import get_split_fraction

    fraction = get_split_fraction(args.fraction, "train" if mode == "train" else getattr(args, "split", "val"))
    # 切片尺寸已固定，禁用 rect，避免打乱同图切片导致原图/掩膜缓存失效
    return SliceSemanticDataset(
        img_path=img_path,
        imgsz=args.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=args,
        rect=False,
        cache=False,
        single_cls=args.single_cls or False,
        stride=stride,
        pad=0.0,
        prefix=colorstr(f"{mode}: "),
        task="semantic",
        classes=args.classes,
        data=data,
        fraction=fraction,
        tile=False,
    )


class SliceSemanticTrainer(SemanticSegmentationTrainer):
    """语义训练器：在线切片数据集 + 原图拼接验证。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建语义切片数据集。"""
        gs = max(int(unwrap_model(self.model).stride.max() if self.model is not None else 0), 32)
        return build_slice_semantic_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=gs,
        )

    def get_validator(self) -> SliceSemanticValidator:
        """返回原图拼接计分的语义验证器。"""
        return SliceSemanticValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )


class SliceSemanticValidator(SemanticSegmentationValidator):
    """语义验证器：切片预测拼回原图后计 mIoU。"""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None) -> None:
        """初始化原图缓冲。"""
        super().__init__(dataloader, save_dir, args, _callbacks)
        _reject_native_tile(self.args)
        self._ori_buffers: dict[str, dict[str, Any]] = {}

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        """独立 ``model.val()`` 时构建切片数据集。"""
        return build_slice_semantic_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=self.stride,
        )

    def init_metrics(self, model: torch.nn.Module) -> None:
        """清空缓冲并初始化指标。"""
        super().init_metrics(model)
        self._ori_buffers = {}

    def update_metrics(self, preds: torch.Tensor, batch: dict[str, Any]) -> None:
        """缓冲切片 class map，凑齐后拼回原图计分。"""
        # preds: [B, H, W] 已与 letterbox/语义目标尺寸对齐；缩回切片 ori_shape
        for si in range(preds.shape[0]):
            pred = preds[si]
            ori_shape = batch["ori_shape"][si]
            if isinstance(ori_shape, torch.Tensor):
                oh, ow = int(ori_shape[0]), int(ori_shape[1])
            else:
                oh, ow = int(ori_shape[0]), int(ori_shape[1])
            ratio_pad = batch["ratio_pad"][si]
            # letterbox 尺寸 → 切片像素
            pred_slice = ops.scale_masks(
                pred[None, None].float(), (oh, ow), ratio_pad=ratio_pad, mode="nearest",
            )[0, 0].byte().cpu().numpy()

            ori_file = batch.get("ori_im_file", batch["im_file"])[si]
            if not isinstance(ori_file, str):
                ori_file = str(ori_file)
            slice_box = batch.get("slice_box", [(0, 0, oh, ow)])[si]
            if isinstance(slice_box, torch.Tensor):
                slice_box = tuple(int(v) for v in slice_box.tolist())
            else:
                slice_box = tuple(int(v) for v in slice_box)

            ori_im_shape = batch.get("ori_im_shape", batch["ori_shape"])[si]
            buf = self._ori_buffers.setdefault(
                ori_file,
                {"preds": [], "boxes": [], "ori_shape": ori_im_shape},
            )
            buf["preds"].append(pred_slice)
            buf["boxes"].append(slice_box)

            if RANK == -1:
                dataset = self.dataloader.dataset
                expected = getattr(dataset, "slice_counts", {}).get(ori_file)
                if expected is not None and len(buf["preds"]) >= expected:
                    self._flush_ori_image(ori_file)

    def _flush_ori_image(self, ori_file: str) -> None:
        """拼接一张原图的全部切片预测并更新 SemanticMetrics。"""
        buf = self._ori_buffers.pop(ori_file, None)
        if buf is None:
            return
        ori_shape = buf["ori_shape"]
        if isinstance(ori_shape, torch.Tensor):
            ori_h, ori_w = int(ori_shape[0]), int(ori_shape[1])
        else:
            ori_h, ori_w = int(ori_shape[0]), int(ori_shape[1])

        merged = merge_semantic_class_maps(buf["preds"], buf["boxes"], ori_h, ori_w)

        # GT：原图完整掩膜
        dataset = self.dataloader.dataset
        ori_labels = getattr(dataset, "ori_labels_by_file", {})
        gt_lb = ori_labels.get(ori_file)
        if gt_lb is not None and hasattr(dataset, "load_mask"):
            # 在 ori labels 列表中定位索引困难；直接读 mask_file
            try:
                from ultralytics.data.utils import read_mask

                gt = read_mask(gt_lb["mask_file"], gt_lb.get("mode", "L"))
                if getattr(dataset, "label_mapping", None):
                    gt = dataset.convert_label(gt, inverse=False)
                gt = gt.astype(np.uint8, copy=False)
                if gt.shape[:2] != (ori_h, ori_w):
                    gt = cv2.resize(gt, (ori_w, ori_h), interpolation=cv2.INTER_NEAREST)
                if getattr(dataset, "include_class", None) is not None:
                    gt = gt.copy()
                    gt[~np.isin(gt, dataset.include_class)] = 255
            except Exception:
                LOGGER.exception(f"语义切片验证加载 GT 失败 file={ori_file}")
                gt = np.zeros((ori_h, ori_w), dtype=np.uint8)
        else:
            gt = np.zeros((ori_h, ori_w), dtype=np.uint8)

        pred_t = torch.from_numpy(merged).to(self.device)[None]
        gt_t = torch.from_numpy(gt).to(self.device)[None]
        if self.args.save_json:
            self.save_pred_masks(pred_t, {
                "im_file": [ori_file],
                "ori_shape": [(ori_h, ori_w)],
                "ratio_pad": [((1.0, 1.0), (0.0, 0.0))],
            })
        self.metrics.update_stats(pred_t, gt_t)
        self.seen += 1

    def _gather_ori_buffers(self) -> None:
        """DDP：汇集各 rank 缓冲到 rank0。"""
        import torch.distributed as dist

        local = self._ori_buffers
        if RANK == 0:
            gathered: list[dict | None] = [None] * dist.get_world_size()
            dist.gather_object(local, gathered, dst=0)
            merged: dict[str, dict[str, Any]] = {}
            for part in gathered:
                if not part:
                    continue
                for k, v in part.items():
                    if k not in merged:
                        merged[k] = {
                            "preds": list(v["preds"]),
                            "boxes": list(v["boxes"]),
                            "ori_shape": v["ori_shape"],
                        }
                    else:
                        merged[k]["preds"].extend(v["preds"])
                        merged[k]["boxes"].extend(v["boxes"])
            self._ori_buffers = merged
        elif RANK > 0:
            dist.gather_object(local, None, dst=0)
            self._ori_buffers = {}

    def finalize_metrics(self) -> None:
        """刷缓冲并收尾。"""
        if RANK != -1:
            self._gather_ori_buffers()
        for ori_file in list(self._ori_buffers):
            self._flush_ori_image(ori_file)
        super().finalize_metrics()


class SliceSemanticPredictor(SemanticSegmentationPredictor):
    """语义预测器：切片推理后拼回原图 class map。"""

    def stream_inference(self, source=None, model=None, *args, cfg=None, **kwargs):
        """流式切片语义推理。``cfg`` 只更新本次参数，不进入模型。"""
        if not _slice_enabled(self.args):
            yield from super().stream_inference(source, model, *args, cfg=cfg, **kwargs)
            return

        _apply_predict_cfg(self, cfg)
        _reject_native_tile(self.args)
        slice_w, slice_h, overlap_w_r, overlap_h_r, _ = _slice_args(self.args)
        overlap_w_r = _clamp_overlap(overlap_w_r)
        overlap_h_r = _clamp_overlap(overlap_h_r)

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

                        # 复用组 batch 推理；语义 Results 带 semantic_mask
                        batch_size = max(1, int(getattr(self.args, "batch", 1) or 1))
                        slice_maps: list[np.ndarray] = []
                        for i in range(0, len(crops), batch_size):
                            batch_crops = crops[i : i + batch_size]
                            batch_slc = slices[i : i + batch_size]
                            with profilers[0]:
                                im = self.preprocess(batch_crops)
                            if not self.done_warmup:
                                self.model.warmup(im=im)
                                self.done_warmup = True
                            with profilers[1]:
                                preds = self.inference(im, *args, **kwargs)
                            with profilers[2]:
                                pred_list = self.postprocess(preds, im, batch_crops)
                            last_im = im
                            for r0 in pred_list:
                                sm = r0.semantic_mask
                                arr = sm.data if hasattr(sm, "data") else sm
                                if hasattr(arr, "cpu"):
                                    arr = arr.cpu().numpy()
                                slice_maps.append(np.asarray(arr))

                        with profilers[2]:
                            merged = merge_semantic_class_maps(slice_maps, slices, ori_h, ori_w)
                            mask_t = torch.from_numpy(merged)
                            results.append(
                                Results(
                                    im0,
                                    path=path,
                                    names=self.model.names,
                                    semantic_mask=mask_t,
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
