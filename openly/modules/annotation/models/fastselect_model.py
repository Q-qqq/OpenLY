"""快速选择模型 —— 阈值/抓取/漫水填充分割的纯数据逻辑。

无 Qt 依赖。供 ``FastSelectViewModel`` 使用。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ultralytics.utils.ops import segments2boxes


def _clip(n, min_val, max_val):
    return max(min_val, min(n, max_val))


def _max_len_idx(items):
    """返回最长元素的索引。"""
    if not items:
        return -1
    lengths = [len(it) for it in items]
    return lengths.index(max(lengths))


class FastSelectModel:
    """快速选择数据模型 —— 管理阈值/抓取/漫水填充方法的选择和计算。"""

    def __init__(self) -> None:
        self._method: str = "threshold"

        # floodfill 参数
        self.rgb_lo, self.rgb_up = 0, 0
        self.r_lo, self.r_up = 0, 0
        self.g_lo, self.g_up = 0, 0
        self.b_lo, self.b_up = 0, 0

    @property
    def method(self) -> str:
        return self._method

    @method.setter
    def method(self, value: str) -> None:
        self._method = value

    # ── 分割计算（纯数据输入 → 纯数据输出，同步无信号） ──

    def compute_segment(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> list:
        """根据当前方法计算分割区域。

        Args:
            rect: 选择矩形 [x1, y1, x2, y2]。
            img: 原始图像（BGR）。
            levels_img: 色阶调整后的图像（可选）。
            seed: 漫水填充种子点。

        Returns:
            分割轮廓列表。
        """
        if rect is None or img is None:
            return []

        src_img = self._resolve_img(img, levels_img)

        if self._method == "threshold":
            return self._threshold_get_object(src_img, rect)
        elif self._method == "grabcut":
            return self._grabcut_get_object(src_img, rect)
        elif self._method == "floodfill" and seed is not None:
            return self._floodfill_get_object(src_img, rect, seed)
        else:
            return []

    # ── 提交操作描述 ──

    def build_commit_action(
        self,
        segment: np.ndarray | None,
        task: str = "detect",
        use_pencil: bool = False,
        pencil_mode: str = "add",
        cls: str = "",
    ) -> dict | None:
        """根据分割结果和上下文，返回待执行的标注操作描述。

        Returns:
            None 表示无可提交内容。
            dict 格式: {"type": "add_box"|"add_segment"|"remove_segment", ...}
        """
        if segment is None or not isinstance(segment, np.ndarray):
            return None

        if task == "segment":
            if use_pencil:
                if pencil_mode == "add":
                    return {"type": "add_segment", "segment": segment, "cls": cls}
                else:
                    return {"type": "remove_segment", "segment": segment}
            else:
                return {"type": "add_segment", "segment": segment, "cls": cls}
        else:
            box = segments2boxes([segment])
            return {"type": "add_box", "box": box, "cls": cls, "format": "xywh"}

    # ── 静态辅助方法 ──

    @staticmethod
    def _resolve_img(img: np.ndarray, levels_img: np.ndarray | None) -> np.ndarray | None:
        if levels_img is not None:
            return levels_img.astype(np.uint8).copy()
        return img.copy() if img is not None else None

    @staticmethod
    def _rect_opt(rect, h, w):
        rect[0] = _clip(math.floor(rect[0]), 0, w)
        rect[1] = _clip(math.ceil(rect[1]), 0, h)
        rect[2] = _clip(math.floor(rect[2]), 0, w)
        rect[3] = _clip(math.ceil(rect[3]), 0, h)
        area = (rect[3] - rect[1]) * (rect[2] - rect[0])
        return rect, area

    @staticmethod
    def _find_largest_contour(t_img, rect, method="threshold") -> list:
        """在裁剪图像中查找最大轮廓。"""
        if t_img is None or t_img.size == 0:
            return []
        _, binary = cv2.threshold(t_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        largest = largest.squeeze(1).astype(np.float32)
        if largest.ndim == 1:
            largest = largest.reshape(-1, 2)
        largest[:, 0] += rect[0]
        largest[:, 1] += rect[1]
        return [largest]

    # ── 分割算法（纯数据 → 纯数据） ──

    def _threshold_get_object(self, img: np.ndarray, rect: list) -> list:
        h, w = img.shape[:2]
        rect, area = self._rect_opt(rect, h, w)
        if area == 0:
            return []
        work_img = img
        if work_img.ndim == 3 and work_img.shape[2] == 3:
            work_img = cv2.cvtColor(work_img, cv2.COLOR_RGB2GRAY)
        t_img = work_img[rect[1]:rect[3], rect[0]:rect[2]]
        return self._find_largest_contour(t_img, rect, method="threshold")

    def _grabcut_get_object(self, img: np.ndarray, rect: list) -> list:
        h, w = img.shape[:2]
        rect, area = self._rect_opt(rect, h - 1, w - 1)
        if area == 0:
            return []
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        temp_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.grabCut(img, temp_mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        final_mask = np.where((temp_mask == 1) | (temp_mask == 3), 255, 0).astype(np.uint8)
        _, final_mask = cv2.threshold(final_mask, 128, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        c = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        c = [mc.squeeze(1).astype(np.float32) for mc in c if len(mc) > 2]
        return c[_max_len_idx(c)] if c else []

    def _floodfill_get_object(self, img: np.ndarray, rect: list, seed: np.ndarray) -> list:
        img_i = img.astype(np.int32)
        h, w = img_i.shape[:2]
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seed = [_clip(int(seed[0]), 0, w), _clip(int(seed[1]), 0, h)]
        gray = (img_i[:, :, 0] == img_i[:, :, 1]).all() and (img_i[:, :, 1] == img_i[:, :, 2]).all()
        if gray:
            lo_diff = [self.rgb_lo] * 3
            up_diff = [self.rgb_up] * 3
        else:
            lo_diff = [self.b_lo, self.g_lo, self.r_lo]
            up_diff = [self.b_up, self.g_up, self.r_up]
        final_mask = cv2.floodFill(
            img_i, mask, seed, [0, 0, 0], lo_diff, up_diff,
            flags=cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 8,
        )[2]
        if rect is not None:
            rect_opt, area = self._rect_opt(list(rect), h, w)
            if area == 0:
                return []
            mask_rect = np.zeros((h + 2, w + 2), np.uint8)
            mask_rect[(rect_opt[1] + 1):(rect_opt[3] + 1), (rect_opt[0] + 1):(rect_opt[2] + 1)] = 1
            final_mask = ((final_mask == 1) & (mask_rect == 1)).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        final_mask = final_mask[1:-1, 1:-1]
        c = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        c = [mc.squeeze(1).astype(np.float32) for mc in c if len(mc) > 2]
        return c[_max_len_idx(c)] if c else []
