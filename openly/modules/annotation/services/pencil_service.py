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

    BRUSH_SHAPES = ("circle", "square", "triangle")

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
    def mask_to_bgra(cv_mask: np.ndarray) -> np.ndarray:
        """BGR 掩膜转常驻 BGRA。灰度像素（含黑色擦除）透明，其余 alpha=100。"""
        if cv_mask.ndim == 2:
            cv_mask = cv2.merge([cv_mask, cv_mask, cv_mask])
        if cv_mask.shape[2] == 4:
            return np.ascontiguousarray(cv_mask)
        bgra = np.empty((cv_mask.shape[0], cv_mask.shape[1], 4), dtype=np.uint8)
        bgra[:, :, 0:3] = cv_mask[:, :, 0:3]
        gray = (cv_mask[:, :, 0] == cv_mask[:, :, 1]) & (
            cv_mask[:, :, 1] == cv_mask[:, :, 2]
        )
        bgra[:, :, 3] = np.where(gray, np.uint8(0), np.uint8(100))
        return bgra

    @staticmethod
    def bgra_qimage(bgra: np.ndarray) -> QImage:
        """把 BGRA 数组包成 QImage。数组必须一直存活，图像与它共享内存。"""
        return QImage(
            bgra.data,
            bgra.shape[1],
            bgra.shape[0],
            int(bgra.strides[0]),
            QImage.Format.Format_ARGB32,
        )

    @staticmethod
    def mask_to_pixmap(cv_mask: np.ndarray) -> tuple[np.ndarray, QPixmap]:
        """将 OpenCV 掩膜转换为带透明度的 QPixmap。"""
        bgra = PencilService.mask_to_bgra(cv_mask)
        return bgra[:, :, 0:3].copy(), QPixmap.fromImage(PencilService.bgra_qimage(bgra))

    @staticmethod
    def _stroke_rect(
        start: np.ndarray, end: np.ndarray, size: int, shape: str,
    ) -> tuple[int, int, int, int]:
        """笔触外接矩形（右下为开区间），多留 2px 盖住线帽和取整。"""
        if shape == "circle":
            pad = size * 0.5 + 2.0
            x0 = min(float(start[0]), float(end[0])) - pad
            y0 = min(float(start[1]), float(end[1])) - pad
            x1 = max(float(start[0]), float(end[0])) + pad
            y1 = max(float(start[1]), float(end[1])) + pad
        else:
            pts = np.vstack([
                PencilService.brush_polygon(float(start[0]), float(start[1]), size, shape),
                PencilService.brush_polygon(float(end[0]), float(end[1]), size, shape),
            ])
            x0 = float(pts[:, 0].min()) - 2.0
            y0 = float(pts[:, 1].min()) - 2.0
            x1 = float(pts[:, 0].max()) + 2.0
            y1 = float(pts[:, 1].max()) + 2.0
        return (
            int(np.floor(x0)),
            int(np.floor(y0)),
            int(np.ceil(x1)) + 1,
            int(np.ceil(y1)) + 1,
        )

    @staticmethod
    def _update_bgra_roi(
        bgra: np.ndarray, mask: np.ndarray, x0: int, y0: int, x1: int, y1: int,
    ) -> None:
        """只把笔触外接矩形写回叠加层。"""
        h, w = mask.shape[:2]
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(w, x1)
        y1 = min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return
        roi = mask[y0:y1, x0:x1]
        dst = bgra[y0:y1, x0:x1]
        dst[:, :, 0:3] = roi[:, :, 0:3]
        gray = (roi[:, :, 0] == roi[:, :, 1]) & (roi[:, :, 1] == roi[:, :, 2])
        dst[:, :, 3] = np.where(gray, np.uint8(0), np.uint8(100))

    @staticmethod
    def brush_polygon(cx: float, cy: float, size: float, shape: str) -> np.ndarray:
        """笔刷形状顶点，外接正方形边长为 ``size``，中心在 ``(cx, cy)``。

        Args:
            cx: 中心 x。
            cy: 中心 y。
            size: 外接边长（与圆形直径、正方形边长一致）。
            shape: ``square`` 或 ``triangle``。圆形不走多边形。

        Returns:
            (N, 2) 顶点，三角形尖角朝上。
        """
        half = size / 2.0
        if shape == "square":
            return np.array([
                [cx - half, cy - half],
                [cx + half, cy - half],
                [cx + half, cy + half],
                [cx - half, cy + half],
            ], dtype=np.float32)
        height = size * (3 ** 0.5) / 2.0
        return np.array([
            [cx, cy - height * 2.0 / 3.0],
            [cx + half, cy + height / 3.0],
            [cx - half, cy + height / 3.0],
        ], dtype=np.float32)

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
        shape: str = "circle",
        bgra: np.ndarray | None = None,
    ) -> None:
        """在掩膜上画一段笔触，并只刷新这段笔触的叠加层。

        凸形状沿线段的扫掠等于两端形状的凸包，一次填充即可。
        ``bgra`` 与界面上的 QImage 共享内存，整图重做会在大图上卡几十到几百毫秒。
        """
        color = cls.pencil_color(cls_id, colors, mode)
        size = max(1, int(line_width))
        if shape not in cls.BRUSH_SHAPES:
            LOGGER.warning(f"未知笔刷形状 shape={shape}，回退圆形")
            shape = "circle"
        rect = cls._stroke_rect(start, end, size, shape)
        if shape == "circle":
            cv2.line(
                mask,
                start.astype(np.int32),
                end.astype(np.int32),
                color,
                size,
            )
        else:
            pts = np.vstack([
                cls.brush_polygon(float(start[0]), float(start[1]), size, shape),
                cls.brush_polygon(float(end[0]), float(end[1]), size, shape),
            ])
            hull = cv2.convexHull(pts)
            cv2.fillPoly(mask, [hull.astype(np.int32)], color)
        if bgra is None:
            return
        if bgra.shape[0] != mask.shape[0] or bgra.shape[1] != mask.shape[1]:
            LOGGER.warning(
                f"叠加层尺寸不匹配 bgra={bgra.shape} mask={mask.shape}"
            )
            return
        cls._update_bgra_roi(bgra, mask, *rect)
