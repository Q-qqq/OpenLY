"""FastSelectService —— 快速选区分割纯算法（无 Qt 依赖）。"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from openly.share.datamodel.LYSegment import Segment, Segments


def clip(n: float, min_val: float, max_val: float) -> float:
    """将数值钳制到 [min_val, max_val]。"""
    return max(min_val, min(n, max_val))


class FastSelectService:
    """快速选区阈值 / 漫水填充分割算法。"""

    @staticmethod
    def resolve_img(img: np.ndarray, levels_img: np.ndarray | None) -> np.ndarray | None:
        """选择源图像（优先使用色阶调整后的版本）。"""
        if levels_img is not None:
            return levels_img.astype(np.uint8).copy()
        return img.copy() if img is not None else None

    @staticmethod
    def rect_opt(rect: list, h: int, w: int) -> tuple[list, int]:
        """裁剪并校验选择矩形，返回新列表不修改入参。

        归一化坐标确保 x1≤x2, y1≤y2；x1/y1 用 floor 取起始、x2/y2 用 ceil
        取终止，与 numpy 切片 [start:end) 语义一致，确保覆盖选区内的所有像素。
        """
        x1 = clip(math.floor(min(rect[0], rect[2])), 0, w)
        y1 = clip(math.floor(min(rect[1], rect[3])), 0, h)
        x2 = clip(math.ceil(max(rect[0], rect[2])), 0, w)
        y2 = clip(math.ceil(max(rect[1], rect[3])), 0, h)
        area = (y2 - y1) * (x2 - x1)
        return [x1, y1, x2, y2], area

    @classmethod
    def mask_to_segment(
        cls,
        mask: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        strip_border: bool = False,
        dilate_px: int = 0,
        max_segments: int = 1,
    ) -> Segments:
        """从二值 mask 提取前 N 大连通域轮廓为 Segments。

        形态学闭运算 → 轮廓外扩/内缩 → 找轮廓 → 过滤 → 选前 N 长 → 逐条去重/简化 → 偏移坐标。

        Args:
            mask: 二值图像（uint8, 0/255）。
            offset_x: 轮廓点 x 偏移。
            offset_y: 轮廓点 y 偏移。
            strip_border: 形态学之后剥离 1px 边界。
            dilate_px: 轮廓外扩（正）或内缩（负）的像素数，0 不处理。
            max_segments: 最大提取轮廓数，1 为单轮廓。

        Returns:
            前 N 大轮廓的 Segments 对象，无有效轮廓时返回空 Segments。
        """
        pre_scan = mask[1:-1, 1:-1] if strip_border else mask
        raw_pre = cv2.findContours(
            pre_scan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        pre_contours = [c for c in raw_pre if len(c) > 2]
        if pre_contours:
            best_pre = max(pre_contours, key=len)
            bx, by, bw, bh = cv2.boundingRect(best_pre)
            diag = float(np.linalg.norm([bw, bh]))
            tiny_target = diag < 50
            small_target = diag < 100
            if tiny_target:
                closed = mask
            else:
                if small_target:
                    ksize = 3
                else:
                    ksize = max(3, min(9, int(diag * 0.06) // 2 * 2 + 1))
                kernel = np.ones((ksize, ksize), np.uint8)
                closed = cv2.morphologyEx(
                    mask, cv2.MORPH_CLOSE, kernel, iterations=1,
                )
        else:
            kernel = np.ones((3, 3), np.uint8)
            tiny_target = True
            small_target = True
            closed = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel, iterations=1,
            )
        if dilate_px != 0:
            px = abs(dilate_px)
            dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            if dilate_px > 0:
                closed = cv2.dilate(closed, dk, iterations=px)
            else:
                closed = cv2.erode(closed, dk, iterations=px)
        if strip_border:
            closed = closed[1:-1, 1:-1]
        raw = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        contours = [
            c.squeeze(1).astype(np.float32) for c in raw if len(c) > 2
        ]
        if not contours:
            return Segments()

        contours.sort(key=len, reverse=True)
        results: list[np.ndarray] = []
        for c in contours[:max_segments]:
            cbx, cby, cbw, cbh = cv2.boundingRect(c.reshape(-1, 1, 2))
            c_diag = float(np.linalg.norm([cbw, cbh]))
            c_tiny = c_diag < 50

            if c_tiny:
                c = cls.dedup_contour(c, thresh=0.5)
            else:
                c = cls.unwrap_spiral(c, *closed.shape[:2])
                c = cls.dedup_contour(c)
            if len(c) <= 2:
                continue
            if cv2.contourArea(c.reshape(-1, 1, 2)) < 0.5:
                continue
            n = len(c)
            if n >= 3:
                prev = np.roll(c, 1, axis=0)
                next_ = np.roll(c, -1, axis=0)
                v1 = c - prev
                v2 = next_ - c
                eps = 1e-8
                n1 = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + eps)
                n2 = v2 / (np.linalg.norm(v2, axis=1, keepdims=True) + eps)
                out1 = np.column_stack([n1[:, 1], -n1[:, 0]])
                out2 = np.column_stack([n2[:, 1], -n2[:, 0]])
                normal = out1 + out2
                right_mask = (normal[:, 0] > 0) & (np.abs(normal[:, 0]) >= np.abs(normal[:, 1]))
                bottom_mask = (normal[:, 1] > 0) & (np.abs(normal[:, 1]) >= np.abs(normal[:, 0]))
                c[right_mask, 0] += 1
                c[bottom_mask, 1] += 1
            results.append(c)

        if not results:
            return Segments()

        if offset_x or offset_y:
            for c in results:
                c[:, 0] += offset_x
                c[:, 1] += offset_y

        return Segments([Segment(c) for c in results])

    @staticmethod
    def unwrap_spiral(pts: np.ndarray, h: int, w: int) -> np.ndarray:
        """栅格化回填后重新提取外轮廓，消除自交/螺旋。"""
        if len(pts) <= 3:
            return pts

        pts_i = np.clip(pts, 0, [w - 1, h - 1]).astype(np.int32)
        pts_i = pts_i.reshape(-1, 1, 2)

        tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(tmp, [pts_i], -1, 255, -1)

        contours = cv2.findContours(
            tmp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        valid = [c for c in contours if len(c) > 2]
        if not valid:
            return pts

        best = max(valid, key=len)
        return best.squeeze(1).astype(np.float32)

    @staticmethod
    def dedup_contour(pts: np.ndarray, thresh: int = 2) -> np.ndarray:
        """轮廓点集去重：清理重合点与落在边上的冗余顶点。"""
        n = len(pts)
        if n <= 3:
            return pts

        keep = np.ones(n, dtype=bool)

        dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep[1:][dists <= thresh] = False
        for i in range(n - 1):
            if not keep[i]:
                continue
            dists = np.linalg.norm(pts[i + 1:] - pts[i], axis=1)
            keep[i + 1:][dists <= thresh] = False

        while True:
            kept_idx = np.where(keep)[0]
            m = len(kept_idx)
            if m < 3:
                break

            kept_pts = pts[kept_idx]

            e_start = kept_pts
            e_end = np.roll(kept_pts, -1, axis=0)
            e_vec = e_end - e_start
            e_len2 = np.sum(e_vec ** 2, axis=1)

            pt_vec = kept_pts[:, None, :] - e_start[None, :, :]

            cross = np.abs(
                pt_vec[:, :, 0] * e_vec[None, :, 1]
                - pt_vec[:, :, 1] * e_vec[None, :, 0]
            )

            e_len = np.sqrt(e_len2)
            perp_dist = np.full((m, m), np.inf)
            np.divide(cross, e_len, out=perp_dist, where=(e_len[None, :] > 0))

            dot = np.sum(pt_vec * e_vec[None, :, :], axis=2)
            between = (dot >= 0) & (dot <= e_len2[None, :])

            on_edge = (perp_dist <= thresh) & between

            for k in range(m):
                on_edge[k, k] = False
                on_edge[k, (k - 1) % m] = False

            remove = np.any(on_edge, axis=1)
            if not np.any(remove):
                break
            keep[kept_idx[remove]] = False

        return pts[keep]

    @staticmethod
    def simplify_contour(pts: np.ndarray) -> np.ndarray:
        """Douglas-Peucker 多边形简化。"""
        n = len(pts)
        if n <= 3:
            return pts
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        epsilon = max(diag * 0.001, 0.5)
        simplified = cv2.approxPolyDP(
            pts.reshape(-1, 1, 2), epsilon, closed=True
        )
        return simplified.squeeze(1).astype(np.float32)

    @staticmethod
    def threshold_get_object(
        img: np.ndarray,
        rect: list,
        *,
        h_lo: int,
        h_up: int,
        s_lo: int,
        s_up: int,
        v_lo: int,
        v_up: int,
        auto_threshold: bool,
        auto_invert: bool,
        dilate_px: int,
        max_segments: int,
    ) -> Segments:
        """HSV 三通道阈值分割。"""
        h, w = img.shape[:2]
        rect_opt, area = FastSelectService.rect_opt(rect, h, w)
        if area == 0:
            return Segments()
        x1, y1, x2, y2 = rect_opt
        roi = img[y1:y2, x1:x2]

        if roi.ndim == 3 and roi.shape[2] >= 3:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        else:
            hsv = cv2.cvtColor(cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV)

        mask_h = cv2.inRange(hsv[:, :, 0], h_lo, h_up)
        mask_s = cv2.inRange(hsv[:, :, 1], s_lo, s_up)

        if auto_threshold:
            v_ch = hsv[:, :, 2]
            masked_v = cv2.bitwise_and(v_ch, v_ch, mask=cv2.bitwise_and(mask_h, mask_s))
            nonzero = masked_v[masked_v > 0]
            if len(nonzero) > 0:
                thresh_type = cv2.THRESH_BINARY_INV if auto_invert else cv2.THRESH_BINARY
                otsu_th, _ = cv2.threshold(
                    nonzero, 0, 255, thresh_type + cv2.THRESH_OTSU,
                )
                otsu_val = max(0, int(otsu_th))
                if auto_invert:
                    v_lo_eff, v_up_eff = 0, otsu_val
                else:
                    v_lo_eff, v_up_eff = otsu_val, 255
            else:
                v_lo_eff, v_up_eff = v_lo, v_up
            mask_v = cv2.inRange(v_ch, v_lo_eff, v_up_eff)
        else:
            mask_v = cv2.inRange(hsv[:, :, 2], v_lo, v_up)

        t_mask = cv2.bitwise_and(mask_h, mask_s)
        t_mask = cv2.bitwise_and(t_mask, mask_v)

        return FastSelectService.mask_to_segment(
            t_mask, offset_x=x1, offset_y=y1,
            dilate_px=dilate_px, max_segments=max_segments,
        )

    @staticmethod
    def floodfill_get_object(
        img: np.ndarray,
        rect: list,
        seed: np.ndarray | list,
        *,
        rgb_lo: int,
        rgb_up: int,
        r_lo: int,
        r_up: int,
        g_lo: int,
        g_up: int,
        b_lo: int,
        b_up: int,
        dilate_px: int,
        max_segments: int,
    ) -> Segments:
        """漫水填充分割：从种子点泛洪填充 → 与选择矩形交集 → 轮廓提取。"""
        img_i = img.astype(np.int32)
        h, w = img_i.shape[:2]
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seed_clamped = [clip(round(seed[0]), 0, w), clip(round(seed[1]), 0, h)]
        sample = img[::32, ::32] if img.ndim == 3 else img
        if sample.ndim == 3 and sample.shape[2] >= 3:
            gray = bool(
                (sample[:, :, 0] == sample[:, :, 1]).all()
                and (sample[:, :, 1] == sample[:, :, 2]).all()
            )
        else:
            gray = True
        if gray:
            lo_diff = [rgb_lo] * 3
            up_diff = [rgb_up] * 3
        else:
            lo_diff = [b_lo, g_lo, r_lo]
            up_diff = [b_up, g_up, r_up]
        final_mask = cv2.floodFill(
            img_i, mask, seed_clamped, [0, 0, 0], lo_diff, up_diff,
            flags=cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 8,
        )[2]
        if rect is not None:
            rect_opt, area = FastSelectService.rect_opt(list(rect), h, w)
            if area == 0:
                return Segments()
            mask_rect = np.zeros((h + 2, w + 2), np.uint8)
            mask_rect[
                (rect_opt[1] + 1):(rect_opt[3] + 1),
                (rect_opt[0] + 1):(rect_opt[2] + 1),
            ] = 1
            final_mask = ((final_mask == 1) & (mask_rect == 1)).astype(np.uint8)
        return FastSelectService.mask_to_segment(
            final_mask, strip_border=True, dilate_px=dilate_px,
            max_segments=max_segments,
        )

    @classmethod
    def compute_segments(
        cls,
        method: str,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None,
        seed: np.ndarray | list | None,
        params: dict[str, Any],
    ) -> Segments:
        """按方法名调度阈值、漫水填充或 SAM 框提示。

        Args:
            method: ``threshold``、``floodfill`` 或 ``sam``。
            rect: 选择矩形。
            img: 源图。
            levels_img: 色阶图（优先）。
            seed: 漫水种子。
            params: 算法参数字典。

        Returns:
            分割结果。
        """
        if img is None:
            return Segments()

        if method == "sam":
            from openly.modules.annotation.services.sam_prelabel_service import (
                SamPrelabelService,
            )

            src = levels_img if levels_img is not None else img
            return SamPrelabelService.segment(
                src,
                rect,
                params.get("sam_points") or None,
                params.get("sam_labels") or None,
                dilate_px=int(params.get("dilate_px", 0)),
                max_segments=int(params.get("max_segments", 1)),
            )

        if rect is None:
            return Segments()

        src_img = cls.resolve_img(img, levels_img)
        if src_img is None:
            return Segments()

        if method == "threshold":
            th_keys = (
                "h_lo", "h_up", "s_lo", "s_up", "v_lo", "v_up",
                "auto_threshold", "auto_invert", "dilate_px", "max_segments",
            )
            return cls.threshold_get_object(
                src_img, rect, **{k: params[k] for k in th_keys if k in params},
            )
        if method == "floodfill" and seed is not None:
            ff_keys = (
                "rgb_lo", "rgb_up", "r_lo", "r_up", "g_lo", "g_up",
                "b_lo", "b_up", "dilate_px", "max_segments",
            )
            return cls.floodfill_get_object(
                src_img, rect, seed,
                **{k: params[k] for k in ff_keys if k in params},
            )
        return Segments()
