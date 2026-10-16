"""铅笔掩膜纯算法服务。"""

from __future__ import annotations

import copy

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class PencilService:
    """掩膜 ↔ 多边形、笔刷绘制辅助（无 Dialog 依赖）。"""

    @staticmethod
    def get_max_pencil_size(img: np.ndarray | None = None) -> int:
        """获取基于图像尺寸的最大笔触大小。"""
        if img is not None:
            h, w = img.shape[:2]
            return max(h, w)
        return 255

    @staticmethod
    def polygons_to_mask(
        instances: AnnotationInstances, colors: list, img_shape: tuple,
    ) -> np.ndarray:
        """将多边形 segments 渲染为 BGR 掩膜图像。"""
        h, w = img_shape[:2]
        mask = np.zeros((h, w, 3), dtype=np.uint8)
        if instances.segments is None:
            return mask
        try:
            for seg in instances.segments:
                cls_idx = seg.cls if seg.cls >= 0 else 0
                if cls_idx < len(colors):
                    color = copy.copy(colors[cls_idx])
                    color.reverse()  # RGB → BGR
                    cv2.fillPoly(mask, [seg.points.astype(np.int32)], color)
        except Exception:
            LOGGER.exception(f"多边形转掩膜失败 count={len(instances.segments)}")
        return mask

    @staticmethod
    def mask_to_polygons(mask: np.ndarray, colors: list) -> tuple[list, list]:
        """将 BGR 掩膜转换为多边形列表。

        Returns:
            (classes, segments) — classes 是 cls ID 列表，segments 是 (N,2) 点列表。
        """
        classes: list = []
        segments: list = []
        try:
            for cls_idx, color in enumerate(colors):
                c = copy.copy(color)
                c.reverse()  # RGB → BGR
                cls_mask = cv2.inRange(
                    mask[:, :, 0:3],
                    np.array(c, dtype=np.uint8),
                    np.array(c, dtype=np.uint8),
                )
                contours = cv2.findContours(
                    cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                )[0]
                for cnt in contours:
                    if len(cnt) > 2:
                        segments.append(cnt.squeeze(1).astype(np.float32))
                        classes.append(cls_idx)
        except Exception:
            LOGGER.exception(f"掩膜转多边形失败 shape={mask.shape}")
        return classes, segments

    @staticmethod
    def pencil_color(cls: int, colors: list, mode: str) -> list:
        """获取笔刷 BGR 颜色。add 返回类别色，erase 返回黑色。"""
        if mode == "add":
            c = copy.copy(colors[cls]) if cls < len(colors) else [0, 255, 0]
            c.reverse()
            return c
        return [0, 0, 0]

    @staticmethod
    def mask_to_pixmap(cv_mask: np.ndarray) -> tuple[np.ndarray, QPixmap]:
        """将 OpenCV 掩膜转换为带透明度的 QPixmap。"""
        if cv_mask.ndim == 2:
            cv_mask = cv2.merge([cv_mask, cv_mask, cv_mask])
        if cv_mask.shape[2] == 3:
            b, g, r = cv2.split(cv_mask)
            k = ((b == g) & (g == r)) & (b == r)
            a = np.where(k.astype(np.uint8) == 1, 0, 100).astype(np.uint8)
            cv_mask = cv2.merge([b, g, r, a])
        qimage = QImage(
            cv_mask.data,
            cv_mask.shape[1],
            cv_mask.shape[0],
            cv_mask.strides[0],
            QImage.Format.Format_ARGB32,
        )
        return cv_mask[:, :, 0:3].copy(), QPixmap.fromImage(qimage)

    @classmethod
    def paint_line(
        cls,
        mask: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        cls_id: int,
        colors: list,
        mode: str,
        line_width: int,
    ) -> QPixmap:
        """在掩膜上画一段笔触并返回更新后的 pixmap。"""
        color = cls.pencil_color(cls_id, colors, mode)
        cv2.line(
            mask,
            start.astype(np.int32),
            end.astype(np.int32),
            color,
            line_width,
        )
        _, pixmap = cls.mask_to_pixmap(mask)
        return pixmap
