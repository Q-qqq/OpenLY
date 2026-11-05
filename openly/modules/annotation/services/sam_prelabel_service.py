"""SamPrelabelService —— SAM2 框提示预标注（懒加载权重，缓存图像特征）。"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
import cv2
import numpy as np
from openly.share import LOGGER, ROOT
from openly.share.datamodel.LYSegment import Segments
from openly.modules.annotation.services.fast_select_service import FastSelectService


class SamPrelabelService:
    """用框或点提示调用 SAM2，把掩码转成快速选区轮廓。

    权重固定为项目根目录 ``weights/sam2_hiera_small.pt``（官方 Hiera Small，
    对应 ultralytics ``build_sam2_s``）。同一张图只编码一次，后续提示只跑解码器。
    正点 label=1，负点 label=0，可与框叠加，同属一个目标。
    """

    WEIGHTS: Path = ROOT / "weights" / "sam2_hiera_small.pt"

    _lock = threading.Lock()
    _predictor = None
    _cached_image_key: tuple | None = None
    _mask_key: tuple | None = None
    _mask: np.ndarray | None = None

    @classmethod
    def is_loaded(cls) -> bool:
        """模型是否已完成加载。"""
        return cls._predictor is not None

    @classmethod
    def segment(
        cls,
        img: np.ndarray,
        rect: list | None = None,
        points: list | None = None,
        labels: list | None = None,
        *,
        dilate_px: int = 0,
        max_segments: int = 1,
    ) -> Segments:
        """按框和/或点提示生成轮廓。

        Args:
            img: BGR 或灰度源图，不复制。
            rect: ``[x1, y1, x2, y2]`` 像素坐标，可空。
            points: ``[[x, y], ...]`` 像素坐标。
            labels: 与 points 对齐，1 为正点，0 为负点。
            dilate_px: 轮廓外扩（正）或内缩（负）。
            max_segments: 最多保留的轮廓数。

        Returns:
            轮廓集合。没有有效提示或掩码为空时返回空集合。

        Raises:
            FileNotFoundError: 权重文件不存在。
        """
        if not cls.WEIGHTS.is_file():
            raise FileNotFoundError(f"找不到 SAM 权重 path={cls.WEIGHTS}")

        h, w = img.shape[:2]
        bboxes = None
        if rect is not None:
            rect_opt, area = FastSelectService.rect_opt(rect, h, w)
            if area >= 4:
                bboxes = [rect_opt]

        pts = None
        lbs = None
        point_key: tuple = ()
        if points and labels:
            clipped: list[list[float]] = []
            labs: list[int] = []
            for (x, y), lab in zip(points, labels):
                clipped.append([
                    float(max(0, min(x, w - 1))),
                    float(max(0, min(y, h - 1))),
                ])
                labs.append(int(lab))
            pts = np.asarray(clipped, dtype=np.float32)[None]
            lbs = np.asarray(labs, dtype=np.int32)[None]
            point_key = tuple(
                (round(p[0], 1), round(p[1], 1), lab) for p, lab in zip(clipped, labs)
            )
        if bboxes is None and pts is None:
            return Segments()

        image_key = cls._image_key(img)
        box_key = tuple(int(v) for v in bboxes[0]) if bboxes else ()
        mask_key = (image_key, box_key, point_key)
        # 单点时 SAM 会给出多个候选，取分数最高的一个
        multimask = bboxes is None and pts is not None and pts.shape[1] == 1
        with cls._lock:
            if cls._mask_key == mask_key and cls._mask is not None:
                mask = cls._mask
            else:
                predictor = cls._ensure_predictor()
                if cls._cached_image_key != image_key or predictor.features is None:
                    predictor.set_image(cls._as_bgr_u8(img))
                    cls._cached_image_key = image_key
                    cls._mask_key = None
                    cls._mask = None
                pred_masks, pred_bboxes = predictor.inference_features(
                    predictor.features,
                    src_shape=(h, w),
                    bboxes=bboxes,
                    points=pts,
                    labels=lbs,
                    multimask_output=multimask,
                )
                mask = cls._best_mask(pred_masks, pred_bboxes)
                cls._mask_key = mask_key
                cls._mask = mask
                if mask is None:
                    return Segments()

        return FastSelectService.mask_to_segment(
            mask, dilate_px=dilate_px, max_segments=max_segments,
        )

    @classmethod
    def _ensure_predictor(cls):
        """构建并缓存 SAM2 预测器。调用方需已持有锁。"""
        if cls._predictor is not None:
            return cls._predictor

        # 开发环境靠 sys.path 找到 vendored ultralytics。
        # 打包后顶层 ultralytics 已在 PYZ 中，再插入会把导入映射到不完整的嵌套包。
        if not getattr(sys, "frozen", False):
            vendored = Path(__file__).resolve().parents[2] / "training" / "models" / "yolo"
            vendored_s = str(vendored)
            if vendored_s not in sys.path:
                sys.path.insert(0, vendored_s)

        from ultralytics.models.sam.build import build_sam2_s
        from ultralytics.models.sam.predict import SAM2Predictor

        LOGGER.info(f"开始加载 SAM 权重 path={cls.WEIGHTS}")
        model = build_sam2_s(str(cls.WEIGHTS))
        predictor = SAM2Predictor(overrides={
            "conf": 0.25,
            "task": "segment",
            "mode": "predict",
            "imgsz": 1024,
            "model": str(cls.WEIGHTS),
            "verbose": False,
        })
        predictor.setup_model(model=model, verbose=False)
        cls._predictor = predictor
        LOGGER.info(f"SAM 权重加载完成 path={cls.WEIGHTS}")
        return predictor

    @staticmethod
    def _as_bgr_u8(img: np.ndarray) -> np.ndarray:
        """SAM 编码器需要 uint8 BGR。"""
        out = img
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        if out.ndim == 2:
            return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        if out.ndim == 3 and out.shape[2] == 4:
            return cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
        return out

    @staticmethod
    def _image_key(img: np.ndarray) -> tuple:
        """用形状、数据指针和抽样像素区分图像，避免每次框选都重新编码。"""
        flat = np.ascontiguousarray(img).reshape(-1)
        mid = int(flat[len(flat) // 2])
        return (img.shape, img.dtype.str, flat.__array_interface__["data"][0], int(flat[0]), mid, int(flat[-1]))

    @classmethod
    def _best_mask(cls, pred_masks, pred_bboxes) -> np.ndarray | None:
        """多个候选掩码时取分数最高的一个。"""
        if pred_masks is None or len(pred_masks) == 0:
            return None
        idx = 0
        if len(pred_masks) > 1 and pred_bboxes is not None and len(pred_bboxes) == len(pred_masks):
            scores = pred_bboxes[:, 4]
            if hasattr(scores, "detach"):
                scores = scores.detach().cpu().numpy()
            idx = int(np.argmax(np.asarray(scores)))
        return cls._to_u8(pred_masks[idx])

    @staticmethod
    def _to_u8(mask) -> np.ndarray:
        """把 SAM 布尔掩码转为 0/255 uint8。"""
        arr = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        if arr.dtype != np.uint8:
            arr = (arr > 0).astype(np.uint8) * 255
        elif int(arr.max()) <= 1:
            arr = arr * 255
        return arr
