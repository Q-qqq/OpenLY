"""检测任务在线切片 Dataset / Trainer / Validator / Predictor。"""

from __future__ import annotations

import random
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import torch

from ultralytics.data.dataset import YOLODataset, YOLOMultiModalDataset
from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect import (
    DetectionPredictor,
    DetectionTrainer,
    DetectionValidator,
)
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK, ops
from ultralytics.utils.patches import imread
from ultralytics.utils.plotting import plot_images
from ultralytics.utils.torch_utils import unwrap_model

from openly.modules.training.models.slice_results import SliceResults, filter_by_conf
from openly.modules.training.models.slice_utils import clip_label_to_slice, get_sahi_slices


def _clamp_overlap(r: float) -> float:
    """将重叠比例钳到 ``[0, 0.99]``，避免步进为 0。"""
    return min(max(float(r), 0.0), 0.99)


# ultralytics 不接受这些键；调用前从参数字典取出，切片逻辑从这里读回
_SLICE_ARGS: ContextVar[dict[str, Any] | None] = ContextVar("openly_slice_args", default=None)


@contextmanager
def slice_args_scope(values: dict[str, Any] | None) -> Iterator[None]:
    """在当前线程临时提供已从 ultralytics 参数中取出的切片配置。

    Args:
        values: ``slice`` / ``slice_w`` 等键。空字典表示本次没有切片配置。
    """
    token = _SLICE_ARGS.set(values or None)
    try:
        yield
    finally:
        _SLICE_ARGS.reset(token)


def _slice_get(args: Any, key: str, default: Any) -> Any:
    """优先读本次取出的切片配置，否则回退到 ultralytics args。"""
    extra = _SLICE_ARGS.get()
    if extra is not None and key in extra:
        return extra[key]
    return getattr(args, key, default)


def _slice_enabled(args: Any) -> bool:
    """切片是否开启。

    ``slice`` 不能进 ultralytics 的 ``get_cfg``，预测器要读取出后的配置。
    """
    return bool(_slice_get(args, "slice", False))


def _reject_native_tile(args: Any) -> None:
    """在线切片与 ultralytics 原生 ``tile`` 互斥。

    原生切窗会让验证器走 ``merge_tiles``，并要求 batch 里有 ``tile`` /
    ``source_index``；自定义切片使用 ``slice_box``，两套同时开会二次裁切。

    Args:
        args: 配置命名空间，或传给数据集 ``__init__`` 的 ``kwargs`` 字典。
    """
    if isinstance(args, dict):
        tile = args.get("tile", False)
        if not tile:
            return
        LOGGER.warning(f"在线切片已启用，忽略 ultralytics 原生 tile={tile}")
        args["tile"] = False
        return
    tile = getattr(args, "tile", False)
    if not tile:
        return
    LOGGER.warning(f"在线切片已启用，忽略 ultralytics 原生 tile={tile}")
    args.tile = False


def _apply_predict_cfg(predictor: Any, cfg: Any) -> None:
    """把本次预测配置写到预测器上。

    与 ``BasePredictor.stream_inference`` 相同。``cfg`` 只更新 ``args``，
    不能再传给模型 ``forward``。

    Args:
        predictor: 切片预测器。
        cfg: 本次调用的配置。为空则不改。
    """
    if cfg is None:
        return
    from ultralytics.cfg import get_save_dir

    keys = ("project", "name", "save_dir", "exist_ok")
    if any(getattr(cfg, k, None) != getattr(predictor.args, k, None) for k in keys):
        predictor.save_dir = get_save_dir(cfg)
    predictor.args = cfg
    if getattr(predictor.args, "iou", None) is None and hasattr(predictor, "default_iou"):
        predictor.args.iou = predictor.default_iou


def _slice_args(args: Any) -> tuple[int, int, float, float, float]:
    """从切片配置或 ultralytics args 读取切片参数。

    Args:
        args: 训练/验证/预测配置命名空间。

    Returns:
        ``(slice_w, slice_h, overlap_w_r, overlap_h_r, bg_scale)``。
    """
    imgsz = int(getattr(args, "imgsz", 640) or 640)
    if isinstance(getattr(args, "imgsz", 640), (list, tuple)):
        imgsz = max(int(v) for v in args.imgsz)
    slice_w = int(_slice_get(args, "slice_w", None) or max(256, imgsz))
    slice_h = int(_slice_get(args, "slice_h", None) or max(256, imgsz))
    overlap_w_r = _clamp_overlap(_slice_get(args, "slice_overlap_w_r", 0.25) or 0.25)
    overlap_h_r = _clamp_overlap(_slice_get(args, "slice_overlap_h_r", 0.25) or 0.25)
    bg_scale = float(_slice_get(args, "bg_scale", 0.5) or 0.0)
    return slice_w, slice_h, overlap_w_r, overlap_h_r, bg_scale


def _nmm_args(args: Any) -> tuple[str, float]:
    """读取 NMM 合并超参。

    Args:
        args: 配置命名空间。

    Returns:
        ``(match_metric, match_threshold)``。
    """
    metric = str(_slice_get(args, "slice_match_metric", "IOS") or "IOS").upper()
    if metric not in {"IOS", "IOU"}:
        metric = "IOS"
    thr = float(_slice_get(args, "slice_match_threshold", 0.5) or 0.5)
    return metric, thr


def _slice_conf(args: Any) -> float:
    """切片阶段低 conf（合并前），避免跨界半框被提前滤掉。"""
    return float(_slice_get(args, "slice_conf", 0.01) or 0.01)


def sort_pred_by_conf(
    xyxy: torch.Tensor,
    conf: torch.Tensor,
    cls: torch.Tensor,
    extra: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list | None]:
    """按置信度降序排列，与 ultralytics NMS 输出及 ``match_predictions`` 假设一致。

    Args:
        xyxy: 预测框。
        conf: 置信度。
        cls: 类别。
        extra: 与预测一一对应的附加列表（mask / 多边形）。

    Returns:
        排序后的 ``(xyxy, conf, cls, extra)``。
    """
    if xyxy is None or len(xyxy) == 0:
        return xyxy, conf, cls, extra
    if not isinstance(xyxy, torch.Tensor):
        xyxy = torch.as_tensor(xyxy)
    if not isinstance(conf, torch.Tensor):
        conf = torch.as_tensor(conf)
    if not isinstance(cls, torch.Tensor):
        cls = torch.as_tensor(cls)
    conf = conf.reshape(-1)
    cls = cls.reshape(-1)
    order = torch.argsort(conf, descending=True)
    extra_s = [extra[int(i)] for i in order.tolist()] if extra is not None else None
    return xyxy[order], conf[order], cls[order], extra_s


# 与 ultralytics BaseValidator 一致：只画前 3 张；大图先缩到 1920 再叠加
_VAL_PLOT_MAX_IMAGES = 3
_VAL_PLOT_MAX_SIZE = 1920


def _load_ori_plot_image(ori_file: str, max_size: int = _VAL_PLOT_MAX_SIZE) -> np.ndarray:
    """读取原图并缩放到可视化尺寸。

    Args:
        ori_file: 原图路径。
        max_size: 长边上限。

    Returns:
        ``(1, 3, H, W)`` RGB float32，像素范围 0–255。
    """
    im = imread(ori_file)
    if im is None:
        raise FileNotFoundError(f"Image Not Found {ori_file}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.shape[2] > 3:
        im = im[:, :, :3]
    h, w = im.shape[:2]
    scale = float(max_size) / max(h, w, 1)
    if scale < 1.0:
        im = cv2.resize(
            im,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]).astype(np.float32)


def _xyxy_to_nxywh(xyxy: torch.Tensor | None, w: int, h: int) -> torch.Tensor:
    """原图像素 xyxy → 归一化 xywh，便于 ``plot_images`` 适配缩放后的画布。

    Args:
        xyxy: ``(N, 4)`` 像素框，可为空。
        w: 原图宽。
        h: 原图高。

    Returns:
        ``(N, 4)`` 归一化 xywh。
    """
    if xyxy is None or len(xyxy) == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    xywh = ops.xyxy2xywh(xyxy.detach().cpu().float().reshape(-1, 4).clone())
    xywh[:, [0, 2]] /= max(int(w), 1)
    xywh[:, [1, 3]] /= max(int(h), 1)
    return xywh


def _segs_to_plot_masks(
    segs: list[np.ndarray] | None,
    plot_h: int,
    plot_w: int,
    ori_h: int,
    ori_w: int,
    n: int,
) -> np.ndarray | None:
    """将原图像素多边形栅格化为可视化分辨率的二值 mask。

    Args:
        segs: 多边形列表（原图像素 xy）。
        plot_h: 可视化高度。
        plot_w: 可视化宽度。
        ori_h: 原图高。
        ori_w: 原图宽。
        n: 需要与 ``cls`` 对齐的实例数。

    Returns:
        ``(N, plot_h, plot_w)`` uint8，无可画 mask 时返回 ``None``。
    """
    if not segs or n <= 0:
        return None
    sx = plot_w / max(int(ori_w), 1)
    sy = plot_h / max(int(ori_h), 1)
    masks = np.zeros((n, plot_h, plot_w), dtype=np.uint8)
    for i, seg in enumerate(segs[:n]):
        arr = np.asarray(seg, dtype=np.float32)
        if arr.ndim != 2 or len(arr) < 3:
            continue
        pts = arr.copy()
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        cv2.fillPoly(masks[i], [np.round(pts).astype(np.int32)], 1)
    return masks


class SliceDatasetMixin:
    """把原图标签展开为在线切片虚拟样本。"""

    def _init_slice_params(self, args: Any) -> None:
        """初始化切片超参。

        Args:
            args: 含 slice_* / bg_scale / seed 的配置。
        """
        (
            self.slice_w,
            self.slice_h,
            self.slice_overlap_w_r,
            self.slice_overlap_h_r,
            self.bg_scale,
        ) = _slice_args(args)
        self.slice_seed = int(getattr(args, "seed", 0) or 0)
        self.ori_labels_by_file: dict[str, dict[str, Any]] = {}
        self.slice_counts: dict[str, int] = {}
        # 小 LRU：同原图连续切片命中；限制槽数避免 8K 大图占满内存
        self._ori_im_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._ori_im_cache_max = 2

    def _expand_slice_labels(self, labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """将原图标签列表展开为切片样本。

        Args:
            labels: ``YOLODataset.get_labels`` 返回的原图标签。

        Returns:
            展开后的切片标签列表。
        """
        self.ori_labels_by_file = {lb["im_file"]: deepcopy(lb) for lb in labels}
        expanded: list[dict[str, Any]] = []
        bg_pool: list[dict[str, Any]] = []
        # 验证去掉全部空切片，只保留有标签切片；训练按 bg_scale 抽样背景
        keep_bg = bool(self.augment)

        for lb in labels:
            ori_h, ori_w = int(lb["shape"][0]), int(lb["shape"][1])
            slices = get_sahi_slices(
                ori_w, ori_h,
                self.slice_w, self.slice_h,
                self.slice_overlap_w_r, self.slice_overlap_h_r,
            )
            n_kept = 0
            for slc in slices:
                clipped = clip_label_to_slice(lb, slc)
                sample = {
                    **clipped,
                    "im_file": lb["im_file"],
                    "ori_im_file": lb["im_file"],
                    "ori_im_shape": (ori_h, ori_w),
                    "slice_box": tuple(int(v) for v in slc),
                    "keypoints": lb.get("keypoints"),
                    "normalized": True,
                    "bbox_format": "xywh",
                }
                if len(sample["cls"]):
                    expanded.append(sample)
                    n_kept += 1
                else:
                    bg_pool.append(sample)
            # 验证 flush 只等实际进入 dataloader 的切片数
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
            # 兜底：至少保留背景切片，避免空数据集
            LOGGER.warning("在线切片后样本为空，回退为全部背景切片")
            expanded = bg_pool
            for sample in expanded:
                self.slice_counts[sample["ori_im_file"]] = (
                    self.slice_counts.get(sample["ori_im_file"], 0) + 1
                )

        # 按原图聚合，保证验证无 shuffle 时原图缓存命中
        expanded.sort(key=lambda s: (s["ori_im_file"], s["slice_box"]))

        LOGGER.info(
            f"{getattr(self, 'prefix', '')}在线切片展开 "
            f"images={len(labels)} slices={len(expanded)} "
            f"slice={self.slice_w}x{self.slice_h}"
            + ("" if keep_bg else " (val 已剔除空切片)")
        )
        return expanded

    def get_labels(self) -> list[dict[str, Any]]:
        """加载原图标签并展开为切片样本。

        Returns:
            切片标签列表。
        """
        labels = super().get_labels()  # type: ignore[misc]
        expanded = self._expand_slice_labels(labels)
        # 与展开后的 labels 对齐，供 rect 排序 / npy 路径使用
        self.im_files = [lb["im_file"] for lb in expanded]  # type: ignore[attr-defined]
        return expanded

    def _load_ori_image(self, im_file: str) -> np.ndarray:
        """读取原图（小 LRU：同图连续切片命中，batch 边界可保留上一张）。

        多 worker + shuffle 下大图缓存命中率极低，固定 64 槽会在
        8192×5464 上轻易占满数 GB；2 槽在同图连续 + batch 接缝时足够。

        Args:
            im_file: 图像路径。

        Returns:
            BGR 图像。
        """
        cached = self._ori_im_cache.get(im_file)
        if cached is not None:
            self._ori_im_cache.move_to_end(im_file)
            return cached
        im = imread(im_file)
        if im is None:
            raise FileNotFoundError(f"Image Not Found {im_file}")
        self._ori_im_cache[im_file] = im
        while len(self._ori_im_cache) > self._ori_im_cache_max:
            self._ori_im_cache.popitem(last=False)
        return im

    def get_image_and_label(self, index: int, full: bool = False) -> dict[str, Any]:
        """读取原图并裁切窗口，或在 ``full`` 时返回未裁切原图。

        签名与 ``BaseDataset.get_image_and_label`` 对齐，避免父类传入 ``full`` 时 TypeError。

        Args:
            index: 切片样本索引。
            full: 为 True 时返回原图整图标签，不按 ``slice_box`` 裁切。

        Returns:
            含图像与切片元数据的标签字典。
        """
        label = deepcopy(self.labels[index])  # type: ignore[attr-defined]
        im_file = label["im_file"]
        im = self._load_ori_image(im_file)
        if full:
            ori = deepcopy(self.ori_labels_by_file.get(im_file, label))
            ori.pop("shape", None)
            if im.ndim == 2:
                im = im[..., None]
            ori["img"] = im
            ori["ori_shape"] = im.shape[:2]
            ori["resized_shape"] = ori["ori_shape"]
            ori["ratio_pad"] = ((1.0, 1.0), (0.0, 0.0))
            return self.update_labels_info(ori)  # type: ignore[misc]

        slc = label["slice_box"]
        label.pop("shape", None)
        crop = im[slc[1]:slc[3], slc[0]:slc[2]].copy()
        if crop.ndim == 2:
            crop = crop[..., None]
        label["img"] = crop
        label["ori_shape"] = (crop.shape[0], crop.shape[1])
        label["resized_shape"] = label["ori_shape"]
        label["ratio_pad"] = (
            label["resized_shape"][0] / label["ori_shape"][0],
            label["resized_shape"][1] / label["ori_shape"][1],
        )
        if getattr(self, "rect", False):
            label["rect_shape"] = self.batch_shapes[self.batch[index]]  # type: ignore[attr-defined]
        return self.update_labels_info(label)  # type: ignore[misc]


class SliceYOLODataset(SliceDatasetMixin, YOLODataset):
    """检测/分割在线切片数据集。"""

    def __init__(self, *args: Any, data: dict, task: str = "detect", **kwargs: Any):
        """初始化切片数据集。

        Args:
            data: 数据集配置字典。
            task: 任务类型。
            *args: 传给 ``YOLODataset`` 的位置参数。
            **kwargs: 关键字参数；``hyp`` 中读取切片参数。强制关闭图像 cache。
        """
        hyp = kwargs.get("hyp", DEFAULT_CFG)
        self._init_slice_params(hyp)
        # 展开后索引与原图一对多，禁用按索引缓存整图
        kwargs["cache"] = False
        # 切窗在 get_labels 里完成；原生 tile 会按切片 shape 再切一次
        _reject_native_tile(kwargs)
        kwargs["tile"] = False
        super().__init__(*args, data=data, task=task, **kwargs)

    def build_transforms(self, hyp):
        """切片训练强制关闭 mosaic/mixup/cutmix，避免残片拼成假完整目标。"""
        if self.augment:
            hyp.mosaic = 0.0
            hyp.mixup = 0.0
            hyp.cutmix = 0.0
        return super().build_transforms(hyp)


class SliceYOLOMultiModalDataset(SliceDatasetMixin, YOLOMultiModalDataset):
    """YOLOE 训练用的多模态在线切片数据集。"""

    def __init__(self, *args: Any, data: dict, task: str = "detect", **kwargs: Any):
        """初始化多模态切片数据集。

        Args:
            data: 数据集配置字典。
            task: 任务类型。
            *args: 位置参数。
            **kwargs: 关键字参数。
        """
        hyp = kwargs.get("hyp", DEFAULT_CFG)
        self._init_slice_params(hyp)
        kwargs["cache"] = False
        _reject_native_tile(kwargs)
        kwargs["tile"] = False
        super().__init__(*args, data=data, task=task, **kwargs)

    def build_transforms(self, hyp):
        """切片训练强制关闭 mosaic/mixup/cutmix。"""
        if self.augment:
            hyp.mosaic = 0.0
            hyp.mixup = 0.0
            hyp.cutmix = 0.0
        return super().build_transforms(hyp)


def build_slice_dataset(
    args: Any,
    img_path: str,
    batch: int | None,
    data: dict[str, Any],
    mode: str = "train",
    rect: bool = False,
    stride: int = 32,
    multi_modal: bool = False,
) -> SliceYOLODataset:
    """构建在线切片数据集。

    Args:
        args: ultralytics 配置。
        img_path: 图像路径。
        batch: batch 大小。
        data: data dict。
        mode: ``train`` / ``val``。
        rect: 是否矩形推理。
        stride: 模型步长。
        multi_modal: 是否 YOLOE 多模态。

    Returns:
        切片数据集实例。
    """
    from ultralytics.data.utils import get_split_fraction
    from ultralytics.utils import colorstr

    dataset_cls: type = SliceYOLOMultiModalDataset if multi_modal else SliceYOLODataset
    fraction = get_split_fraction(args.fraction, "train" if mode == "train" else getattr(args, "split", "val"))
    # 切片尺寸已固定，rect 无收益；且 ar 相同时 argsort 会打乱同图切片顺序，导致原图缓存失效
    return dataset_cls(
        img_path=img_path,
        imgsz=args.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=args,
        rect=False,
        cache=False,
        single_cls=args.single_cls or False,
        stride=stride,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=args.task,
        classes=args.classes,
        data=data,
        fraction=fraction,
        tile=False,
    )


class SliceDetectTrainer(DetectionTrainer):
    """检测训练器：训练集与训练内验证均使用在线切片数据集。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建在线切片检测数据集。

        Args:
            img_path: 图像路径。
            mode: ``train`` / ``val``。
            batch: batch 大小。

        Returns:
            ``SliceYOLODataset``。
        """
        gs = max(int(unwrap_model(self.model).stride.max() if self.model is not None else 0), 32)
        return build_slice_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=gs,
        )

    def get_validator(self) -> SliceDetectValidator:
        """返回原图合并计分的切片验证器。

        Returns:
            ``SliceDetectValidator``。
        """
        return SliceDetectValidator(
            self.test_loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )


class SliceDetectValidator(DetectionValidator):
    """检测验证器：切片推理后合并回原图再计分。"""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks: dict | None = None) -> None:
        """初始化并准备原图缓冲。

        切片后处理使用 ``slice_conf``（默认更低），合并后再按原始 ``conf`` 过滤。

        Args:
            dataloader: 验证 DataLoader。
            save_dir: 结果目录。
            args: 参数。
            _callbacks: 回调。
        """
        super().__init__(dataloader, save_dir, args, _callbacks)
        _reject_native_tile(self.args)
        self._ori_buffers: dict[str, dict[str, Any]] = {}
        # 训练内验证 conf 常为 0.001（算完整 PR）；切片 NMS 用 slice_conf，合并后再按 _merge_conf 过滤
        self._merge_conf = float(getattr(self.args, "conf", 0.001) or 0.001)
        self.args.conf = _slice_conf(self.args)
        self._match_metric, self._match_threshold = _nmm_args(self.args)
        self._plot_ori_count = 0

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        """独立 ``model.val()`` 时构建在线切片数据集。

        Args:
            img_path: 图像路径。
            mode: 模式。
            batch: batch 大小。

        Returns:
            ``SliceYOLODataset``。
        """
        return build_slice_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=self.stride,
        )

    def init_metrics(self, model: torch.nn.Module) -> None:
        """初始化指标并清空原图缓冲。

        Args:
            model: 待验证模型。
        """
        super().init_metrics(model)
        self._ori_buffers = {}
        self._plot_ori_count = 0

    def plot_val_samples(self, batch: dict[str, Any], ni: int) -> None:
        """跳过逐切片画图；合并后的原图可视化在 ``_maybe_plot_ori``。"""
        return

    def plot_predictions(
        self, batch: dict[str, Any], preds: list[dict[str, torch.Tensor]], ni: int,
    ) -> None:
        """跳过逐切片预测可视化；合并后的原图可视化在 ``_maybe_plot_ori``。"""
        return

    def _maybe_plot_ori(
        self,
        ori_file: str,
        ori_h: int,
        ori_w: int,
        predn: dict[str, torch.Tensor],
        pbatch: dict[str, Any],
        pred_segs: list[np.ndarray] | None = None,
        gt_segs: list[np.ndarray] | None = None,
    ) -> None:
        """把合并后的原图 GT / 预测写成 ``val_batch{ni}_labels/pred.jpg``。

        切片 batch 上的框叠在裁切图上没有对照意义，因此改为 flush 原图后再画；
        大图先缩到 ``_VAL_PLOT_MAX_SIZE``，避免 8K 全分辨率叠加。

        Args:
            ori_file: 原图路径。
            ori_h: 原图高。
            ori_w: 原图宽。
            predn: 合并后的预测（原图像素 xyxy）。
            pbatch: 原图 GT（原图像素 xyxy）。
            pred_segs: 分割预测多边形（原图像素），检测任务为 ``None``。
            gt_segs: 分割 GT 多边形（原图像素），检测任务为 ``None``。
        """
        if not self.args.plots or RANK not in {-1, 0}:
            return
        if self._plot_ori_count >= _VAL_PLOT_MAX_IMAGES:
            return
        try:
            img = _load_ori_plot_image(ori_file)
        except Exception:
            LOGGER.exception(f"读取验证可视化原图失败 path={ori_file}")
            return
        ni = self._plot_ori_count
        self._plot_ori_count += 1
        plot_h, plot_w = int(img.shape[2]), int(img.shape[3])

        gt_cls = pbatch["cls"].detach().cpu().reshape(-1)
        gt_labels: dict[str, Any] = {
            "img": img,
            "cls": gt_cls,
            "bboxes": _xyxy_to_nxywh(pbatch["bboxes"], ori_w, ori_h),
            "batch_idx": torch.zeros(gt_cls.shape[0], dtype=torch.long),
        }
        gt_masks = _segs_to_plot_masks(gt_segs, plot_h, plot_w, ori_h, ori_w, int(gt_cls.shape[0]))
        if gt_masks is not None:
            gt_labels["masks"] = gt_masks

        max_det = int(getattr(self.args, "max_det", 300) or 300)
        pred_cls = predn["cls"].detach().cpu().reshape(-1)[:max_det]
        pred_conf = predn["conf"].detach().cpu().reshape(-1)[:max_det]
        pred_boxes = predn["bboxes"]
        if pred_boxes is not None and len(pred_boxes) > max_det:
            pred_boxes = pred_boxes[:max_det]
        pred_labels: dict[str, Any] = {
            "img": img,
            "cls": pred_cls,
            "conf": pred_conf,
            "bboxes": _xyxy_to_nxywh(pred_boxes, ori_w, ori_h),
            "batch_idx": torch.zeros(pred_cls.shape[0], dtype=torch.long),
        }
        pred_masks = _segs_to_plot_masks(
            pred_segs, plot_h, plot_w, ori_h, ori_w, int(pred_cls.shape[0]),
        )
        if pred_masks is not None:
            pred_labels["masks"] = pred_masks

        try:
            plot_images(
                labels=gt_labels,
                paths=[ori_file],
                fname=self.save_dir / f"val_batch{ni}_labels.jpg",
                names=self.names,
                on_plot=self.on_plot,
            )
            plot_images(
                labels=pred_labels,
                paths=[ori_file],
                fname=self.save_dir / f"val_batch{ni}_pred.jpg",
                names=self.names,
                on_plot=self.on_plot,
            )
        except Exception:
            LOGGER.exception(f"保存验证可视化失败 path={ori_file} ni={ni}")

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        """缓冲切片预测，不立刻按切片计分。

        Args:
            preds: 模型预测列表。
            batch: 批次数据（含 ``ori_im_file`` / ``slice_box``）。
        """
        for si, pred in enumerate(preds):
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred)
            # 预测框：letterbox 像素 → 切片像素 → 原图像素
            boxes = predn["bboxes"]
            if boxes is not None and len(boxes):
                boxes = ops.scale_boxes(
                    pbatch["imgsz"], boxes.clone(), pbatch["ori_shape"], pbatch["ratio_pad"],
                )
            else:
                boxes = torch.zeros((0, 4), device=self.device)

            ori_file = batch.get("ori_im_file", batch["im_file"])[si]
            if not isinstance(ori_file, str):
                ori_file = str(ori_file)
            slice_box = batch.get("slice_box", [(0, 0, 0, 0)])[si]
            if isinstance(slice_box, torch.Tensor):
                slice_box = tuple(int(v) for v in slice_box.tolist())
            else:
                slice_box = tuple(int(v) for v in slice_box)

            # 保持切片坐标系；SliceResults.bboxes 访问器会按 slice_box 偏移到原图
            if len(boxes):
                xywh = ops.xyxy2xywh(boxes)
            else:
                xywh = torch.zeros((0, 4), device=self.device)

            conf = predn["conf"] if predn["conf"] is not None else torch.zeros(0, device=self.device)
            cls = predn["cls"] if predn["cls"] is not None else torch.zeros(0, device=self.device)

            buf = self._ori_buffers.setdefault(
                ori_file,
                {"slice_results": [], "ori_shape": batch.get("ori_im_shape", pbatch["ori_shape"])[si]},
            )
            buf["slice_results"].append(
                SliceResults(
                    xywh.detach().cpu(),
                    None,
                    conf.detach().cpu(),
                    cls.detach().cpu(),
                    slice_box,
                )
            )

            # DDP 下各 rank 凑不齐同一原图的全部切片，禁止中途 flush
            if RANK == -1:
                dataset = self.dataloader.dataset
                expected = getattr(dataset, "slice_counts", {}).get(ori_file)
                if expected is not None and len(buf["slice_results"]) >= expected:
                    self._flush_ori_image(ori_file)

    def _flush_ori_image(self, ori_file: str) -> None:
        """合并一张原图的全部切片预测并更新指标。

        Args:
            ori_file: 原图路径。
        """
        buf = self._ori_buffers.pop(ori_file, None)
        if buf is None:
            return

        merged = SliceResults.box_concate(
            buf["slice_results"],
            match_threshold=self._match_threshold,
            match_metric=self._match_metric,
        )
        merged = filter_by_conf(merged, self._merge_conf)
        ori_shape = buf["ori_shape"]
        if isinstance(ori_shape, torch.Tensor):
            ori_h, ori_w = int(ori_shape[0]), int(ori_shape[1])
        else:
            ori_h, ori_w = int(ori_shape[0]), int(ori_shape[1])

        if merged.bboxes is not None and len(merged.bboxes):
            pred_xyxy = ops.xywh2xyxy(merged.bboxes.clone())
            conf = merged.conf
            cls = merged.cls
            pred_xyxy, conf, cls, _ = sort_pred_by_conf(pred_xyxy, conf, cls)
        else:
            pred_xyxy = torch.zeros((0, 4))
            conf = torch.zeros(0)
            cls = torch.zeros(0)

        # 原图完整 GT（归一化 xywh → 原图像素 xyxy）
        dataset = self.dataloader.dataset
        ori_labels = getattr(dataset, "ori_labels_by_file", {})
        gt = ori_labels.get(ori_file)
        if gt is not None and len(gt.get("cls", [])):
            gt_cls = torch.as_tensor(gt["cls"]).reshape(-1).float()
            gt_xywh = torch.as_tensor(gt["bboxes"]).float()
            if gt_xywh.ndim == 1:
                gt_xywh = gt_xywh.reshape(0, 4)
            gt_xyxy = ops.xywh2xyxy(gt_xywh)
            gt_xyxy[:, [0, 2]] *= ori_w
            gt_xyxy[:, [1, 3]] *= ori_h
        else:
            gt_cls = torch.zeros(0)
            gt_xyxy = torch.zeros((0, 4))

        predn = {
            "bboxes": pred_xyxy.to(self.device),
            "conf": conf.to(self.device) if conf is not None else torch.zeros(0, device=self.device),
            "cls": cls.to(self.device) if cls is not None else torch.zeros(0, device=self.device),
        }
        pbatch = {
            "cls": gt_cls.to(self.device),
            "bboxes": gt_xyxy.to(self.device),
            "ori_shape": (ori_h, ori_w),
            "imgsz": (ori_h, ori_w),
            "ratio_pad": ((1.0, 1.0), (0.0, 0.0)),
            "im_file": ori_file,
        }
        if self.args.single_cls:
            predn["cls"] *= 0

        self.seen += 1
        no_pred = predn["cls"].shape[0] == 0
        self.metrics.update_stats(
            {
                **self._process_batch(predn, pbatch),
                "target_cls": pbatch["cls"].cpu().numpy(),
                "target_img": np.unique(pbatch["cls"].cpu().numpy()),
                "conf": np.zeros(0) if no_pred else predn["conf"].cpu().numpy(),
                "pred_cls": np.zeros(0) if no_pred else predn["cls"].cpu().numpy(),
                "im_name": Path(ori_file).name,
            }
        )
        if self.args.plots:
            self.confusion_matrix.process_batch(predn, pbatch, conf=self._merge_conf)
        self._maybe_plot_ori(ori_file, ori_h, ori_w, predn, pbatch)

    def _gather_ori_buffers(self) -> None:
        """DDP：把各 rank 的切片缓冲汇到 rank0 再按原图合并。"""
        import torch.distributed as dist

        local = self._ori_buffers
        if RANK == 0:
            gathered: list[dict[str, dict[str, Any]] | None] = [None] * dist.get_world_size()
            dist.gather_object(local, gathered, dst=0)
            merged: dict[str, dict[str, Any]] = {}
            for part in gathered:
                if not part:
                    continue
                for ori_file, buf in part.items():
                    if ori_file not in merged:
                        merged[ori_file] = {
                            "slice_results": list(buf["slice_results"]),
                            "ori_shape": buf["ori_shape"],
                        }
                    else:
                        merged[ori_file]["slice_results"].extend(buf["slice_results"])
            self._ori_buffers = merged
        elif RANK > 0:
            dist.gather_object(local, None, dst=0)
            self._ori_buffers = {}

    def finalize_metrics(self) -> None:
        """DDP 先汇缓冲，再刷掉尚未收齐的原图，最后收尾指标。"""
        if RANK != -1:
            self._gather_ori_buffers()
        for ori_file in list(self._ori_buffers):
            self._flush_ori_image(ori_file)
        super().finalize_metrics()


def _infer_slices_batched(
    predictor: DetectionPredictor,
    crops: list[np.ndarray],
    slices: list[tuple[int, int, int, int]],
    profilers: tuple,
    *args: Any,
    with_segments: bool = False,
    **kwargs: Any,
) -> tuple[list[SliceResults], Any]:
    """按 ``args.batch`` 对切片组 batch 推理。

    Args:
        predictor: 检测/分割预测器。
        crops: 切片图像列表（同尺寸）。
        slices: 对应 ``slice_box``。
        profilers: ``(pre, infer, post)`` Profile 三元组。
        with_segments: 是否提取 mask 多边形。
        *args: 传给 ``inference``。
        **kwargs: 传给 ``inference``。

    Returns:
        ``(slice_results, last_im_tensor)``。
    """
    batch_size = max(1, int(getattr(predictor.args, "batch", 1) or 1))
    out: list[SliceResults] = []
    last_im = None
    for i in range(0, len(crops), batch_size):
        batch_crops = crops[i : i + batch_size]
        batch_slc = slices[i : i + batch_size]
        with profilers[0]:
            im = predictor.preprocess(batch_crops)
        if not predictor.done_warmup:
            predictor.model.warmup(im=im)
            predictor.done_warmup = True
        with profilers[1]:
            preds = predictor.inference(im, *args, **kwargs)
        with profilers[2]:
            pred_list = predictor.postprocess(preds, im, batch_crops)
        last_im = im
        for r0, slc in zip(pred_list, batch_slc):
            boxes = r0.boxes.xywh if r0.boxes is not None else None
            conf = r0.boxes.conf if r0.boxes is not None else None
            cls = r0.boxes.cls if r0.boxes is not None else None
            segs = None
            if with_segments and r0.masks is not None:
                segs = r0.masks.xy
            out.append(SliceResults(boxes, segs, conf, cls, slc))
    return out, last_im


class SliceDetectPredictor(DetectionPredictor):
    """检测预测器：对每张原图在线切片、推理并合并回原图。"""

    def stream_inference(self, source=None, model=None, *args, cfg=None, **kwargs):
        """流式推理；开启 slice 时对每张原图切片合并。

        切片阶段使用 ``slice_conf``，合并（Greedy-NMM）后再按 ``conf`` 过滤；
        切片按 ``batch`` 组 batch 推理。``cfg`` 只更新本次参数，不进入模型。

        Args:
            source: 输入源。
            model: 模型。
            *args: 附加位置参数。
            cfg: 本次预测配置。
            **kwargs: 附加关键字参数。

        Yields:
            合并到原图坐标的 ``Results``。
        """
        if not _slice_enabled(self.args):
            yield from super().stream_inference(source, model, *args, cfg=cfg, **kwargs)
            return

        from ultralytics.utils import colorstr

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
                            self, crops, slices, profilers, *args, **kwargs,
                        )
                        with profilers[2]:
                            merged = SliceResults.box_concate(
                                slice_results,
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
                            results.append(
                                Results(im0, path=path, names=self.model.names, boxes=data)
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
