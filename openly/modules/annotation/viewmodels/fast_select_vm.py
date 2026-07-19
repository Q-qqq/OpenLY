"""快速选区 ViewModel —— 管理快速选区参数和计算逻辑。

从 ``FastSelectDialog`` 提取，遵循 MVVM 原则：
VM 持有方法/参数状态和 Mixin 引用，分割算法收归 VM。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from openly.core.observable import Observable
from openly.share.datamodel.LYSegment import Segment

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.fast_select import FastSelectMixin


# ═══════════════════════════════════════════════════════════════
# 纯数据辅助函数
# ═══════════════════════════════════════════════════════════════

def _clip(n, min_val, max_val):
    return max(min_val, min(n, max_val))


def _max_len_idx(items):
    """返回最长元素的索引。"""
    if not items:
        return -1
    lengths = [len(it) for it in items]
    return lengths.index(max(lengths))


class FastSelectViewModel(Observable):
    """快速选区 ViewModel —— 管理分割方法和参数。

    属性通过 ``set_prop`` 管理，变更时自动发射 ``property_changed`` 信号。
    """

    def __init__(self, parent=None) -> None:
        """初始化快速选区 ViewModel。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._mixin_tool: FastSelectMixin | None = None

    # ═══════════════════════════════════════════════════════
    # Mixin 引用管理
    # ═══════════════════════════════════════════════════════

    def set_mixin(self, mixin: FastSelectMixin) -> None:
        """注入 ``FastSelectMixin`` 实例。

        Args:
            mixin: 实现了 FastSelectMixin 的对象实例。
        """
        self._mixin_tool = mixin

    @property
    def mixin_tool(self) -> FastSelectMixin | None:
        """当前绑定的 FastSelectMixin 实例。"""
        return self._mixin_tool

    # ═══════════════════════════════════════════════════════
    # 方法选择
    # ═══════════════════════════════════════════════════════

    @property
    def method(self) -> str:
        """当前分割方法（"threshold" / "grabcut" / "floodfill"）。"""
        return getattr(self, "_method", "threshold")

    def set_method(self, value: str) -> None:
        """设置分割方法。

        Args:
            value: 方法名。
        """
        self.set_prop("method", value)
        if self._mixin_tool is not None:
            self._mixin_tool.fast_method = value

    # ═══════════════════════════════════════════════════════
    # 状态
    # ═══════════════════════════════════════════════════════

    def start(self, method: str) -> None:
        """启动快速选择。

        Args:
            method: 分割方法名。
        """
        self.set_method(method)
        self.set_prop("active", True)
        if self._mixin_tool is not None:
            self._mixin_tool._fast_active = True
            self._mixin_tool.fast_seed_searching = False

    def cancel(self) -> None:
        """取消快速选择，清理 Mixin 状态。"""
        if self._mixin_tool is not None:
            self._mixin_tool._fast_active = False
            self._mixin_tool.fast_rect = None
            self._mixin_tool.fast_seed_searching = False
            self._mixin_tool.FastSelectSegment = Segment()
        self.set_prop("active", False)
        self.set_prop("seed_searching", False)

    def commit(self) -> None:
        """提交快速选择结果。"""
        self.set_prop("active", False)
        if self._mixin_tool is not None:
            self._mixin_tool._fast_active = False
            self._mixin_tool.fast_rect = None
            self._mixin_tool.fast_seed_searching = False
            if self._mixin_tool.on_fast_select_commit is not None:
                self._mixin_tool.on_fast_select_commit()

    # ═══════════════════════════════════════════════════════
    # 阈值参数
    # ═══════════════════════════════════════════════════════

    @property
    def threshold_lo(self) -> int:
        return getattr(self, "_threshold_lo", 0)

    def set_threshold_lo(self, value: int) -> None:
        self.set_prop("threshold_lo", value)

    @property
    def threshold_up(self) -> int:
        return getattr(self, "_threshold_up", 255)

    def set_threshold_up(self, value: int) -> None:
        self.set_prop("threshold_up", value)

    # ── GrabCut 参数 ──────────────────────────────────────

    @property
    def grabcut_invert(self) -> bool:
        return getattr(self, "_grabcut_invert", False)

    def set_grabcut_invert(self, value: bool) -> None:
        self.set_prop("grabcut_invert", value)

    # ── FloodFill 参数 ────────────────────────────────────

    @property
    def rgb_lo(self) -> int: return getattr(self, "_rgb_lo", 0)
    def set_rgb_lo(self, value: int) -> None: self.set_prop("rgb_lo", value)

    @property
    def rgb_up(self) -> int: return getattr(self, "_rgb_up", 0)
    def set_rgb_up(self, value: int) -> None: self.set_prop("rgb_up", value)

    @property
    def r_lo(self) -> int: return getattr(self, "_r_lo", 0)
    def set_r_lo(self, value: int) -> None: self.set_prop("r_lo", value)

    @property
    def r_up(self) -> int: return getattr(self, "_r_up", 0)
    def set_r_up(self, value: int) -> None: self.set_prop("r_up", value)

    @property
    def g_lo(self) -> int: return getattr(self, "_g_lo", 0)
    def set_g_lo(self, value: int) -> None: self.set_prop("g_lo", value)

    @property
    def g_up(self) -> int: return getattr(self, "_g_up", 0)
    def set_g_up(self, value: int) -> None: self.set_prop("g_up", value)

    @property
    def b_lo(self) -> int: return getattr(self, "_b_lo", 0)
    def set_b_lo(self, value: int) -> None: self.set_prop("b_lo", value)

    @property
    def b_up(self) -> int: return getattr(self, "_b_up", 0)
    def set_b_up(self, value: int) -> None: self.set_prop("b_up", value)

    # ═══════════════════════════════════════════════════════
    # 分割计算
    # ═══════════════════════════════════════════════════════

    def compute(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> Segment:
        """根据当前方法计算分割区域，返回 Segment。

        结果写入 ``mixin_tool.FastSelectSegment``。

        Args:
            rect: 选择矩形 [x1, y1, x2, y2]。
            img: 源图像数组。
            levels_img: 色阶调整后的图像，优先使用。
            seed: 漫水填充种子点 [x, y]。

        Returns:
            计算出的 Segment。
        """
        seg = self._compute_segment(rect, img, levels_img, seed)
        if self._mixin_tool is not None:
            self._mixin_tool.FastSelectSegment = seg
        return seg

    def _compute_segment(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> Segment:
        """根据当前方法计算分割区域，返回 Segment。"""
        if rect is None or img is None:
            return Segment()

        src_img = self._resolve_img(img, levels_img)

        if self.method == "threshold":
            return self._threshold_get_object(src_img, rect)
        elif self.method == "grabcut":
            return self._grabcut_get_object(src_img, rect)
        elif self.method == "floodfill" and seed is not None:
            return self._floodfill_get_object(src_img, rect, seed)
        else:
            return Segment()

    @staticmethod
    def _resolve_img(img: np.ndarray, levels_img: np.ndarray | None) -> np.ndarray | None:
        """选择源图像（优先使用色阶调整后的版本）。"""
        if levels_img is not None:
            return levels_img.astype(np.uint8).copy()
        return img.copy() if img is not None else None

    @staticmethod
    def _rect_opt(rect, h, w):
        """裁剪并校验选择矩形。"""
        rect[0] = _clip(math.floor(rect[0]), 0, w)
        rect[1] = _clip(math.ceil(rect[1]), 0, h)
        rect[2] = _clip(math.floor(rect[2]), 0, w)
        rect[3] = _clip(math.ceil(rect[3]), 0, h)
        area = (rect[3] - rect[1]) * (rect[2] - rect[0])
        return rect, area

    # ── 具体算法 ──────────────────────────────────────────

    def _threshold_get_object(self, img: np.ndarray, rect: list) -> Segment:
        """阈值分割：灰度化 → 双阈值二值化 → 形态学闭运算 → 最大轮廓。

        Args:
            img: 输入图像（BGR/灰度）。
            rect: 选择矩形 [x1, y1, x2, y2]。

        Returns:
            最大轮廓 Segment。
        """
        th_lo = self.threshold_lo
        th_up = self.threshold_up
        h, w = img.shape[:2]
        rect, area = self._rect_opt(rect, h, w)
        if area == 0:
            return Segment()
        work_img = img
        # 彩色 → 灰度
        if work_img.ndim == 3 and work_img.shape[2] == 3:
            work_img = cv2.cvtColor(work_img, cv2.COLOR_RGB2GRAY)
        t_img = work_img[rect[1]:rect[3], rect[0]:rect[2]]
        # 双阈值二值化
        _, t_mask_lo = cv2.threshold(t_img, th_lo, 255, cv2.THRESH_BINARY)
        _, t_mask_up = cv2.threshold(t_img, th_up, 255, cv2.THRESH_BINARY_INV)
        t_mask = cv2.bitwise_and(t_mask_lo, t_mask_up)
        # 形态学闭运算消除孔洞
        kernel = np.ones((3, 3), np.uint8)
        t_mask = cv2.morphologyEx(t_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        # 提取轮廓并转换回原图坐标系
        c = cv2.findContours(t_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not c:
            return Segment()
        c_list = []
        for mc in c:
            if len(mc) > 2:
                mc = mc.squeeze(1).astype(np.float32)
                mc[:, 0] += rect[0]
                mc[:, 1] += rect[1]
                c_list.append(mc)
        sel = c_list[_max_len_idx(c_list)] if c_list else None
        return Segment(sel) if sel is not None else Segment()

    def _grabcut_get_object(self, img: np.ndarray, rect: list) -> Segment:
        """GrabCut 分割：迭代分割前/背景 → 二值化 → 形态学闭运算 → 最大轮廓。

        Args:
            img: 输入图像（BGR）。
            rect: 选择矩形 [x1, y1, x2, y2]。

        Returns:
            最大前景轮廓 Segment。
        """
        h, w = img.shape[:2]
        rect, area = self._rect_opt(rect, h - 1, w - 1)
        if area == 0:
            return Segment()
        # 反转（勾选时对暗色背景目标效果更好）
        if self.grabcut_invert:
            img = 255 - img
        # GrabCut 迭代分割（3 轮）
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        temp_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.grabCut(img, temp_mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        # 提取确定前景 + 可能前景区域
        final_mask = np.where((temp_mask == 1) | (temp_mask == 3), 255, 0).astype(np.uint8)
        _, final_mask = cv2.threshold(final_mask, 128, 255, cv2.THRESH_BINARY)
        # 形态学闭运算消除孔洞
        kernel = np.ones((3, 3), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        c = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        c = [mc.squeeze(1).astype(np.float32) for mc in c if len(mc) > 2]
        sel = c[_max_len_idx(c)] if c else None
        return Segment(sel) if sel is not None else Segment()

    def _floodfill_get_object(self, img: np.ndarray, rect: list, seed: np.ndarray) -> Segment:
        """漫水填充分割：从种子点泛洪填充 → 与选择矩形交集 → 形态学闭运算 → 最大轮廓。

        Args:
            img: 输入图像（BGR）。
            rect: 选择矩形 [x1, y1, x2, y2]。
            seed: 种子点 [x, y]。

        Returns:
            最大连通区域轮廓 Segment。
        """
        img_i = img.astype(np.int32)
        h, w = img_i.shape[:2]
        # 泛洪填充掩膜（+2 边框避免边界判断）
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seed = [_clip(int(seed[0]), 0, w), _clip(int(seed[1]), 0, h)]
        # 判断灰度/彩色 → 选择对应通道的容差
        gray = (img_i[:, :, 0] == img_i[:, :, 1]).all() and (img_i[:, :, 1] == img_i[:, :, 2]).all()
        if gray:
            lo_diff = [self.rgb_lo] * 3
            up_diff = [self.rgb_up] * 3
        else:
            lo_diff = [self.b_lo, self.g_lo, self.r_lo]
            up_diff = [self.b_up, self.g_up, self.r_up]
        # 泛洪填充（固定范围 + 仅掩膜模式 + 8 邻域）
        final_mask = cv2.floodFill(
            img_i, mask, seed, [0, 0, 0], lo_diff, up_diff,
            flags=cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 8,
        )[2]
        # 与选择矩形取交集，限制搜索范围
        if rect is not None:
            rect_opt, area = self._rect_opt(list(rect), h, w)
            if area == 0:
                return Segment()
            mask_rect = np.zeros((h + 2, w + 2), np.uint8)
            mask_rect[(rect_opt[1] + 1):(rect_opt[3] + 1), (rect_opt[0] + 1):(rect_opt[2] + 1)] = 1
            final_mask = ((final_mask == 1) & (mask_rect == 1)).astype(np.uint8)
        # 形态学闭运算消除孔洞
        kernel = np.ones((3, 3), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        # 去掉填充时的 +2 边框，提取轮廓
        final_mask = final_mask[1:-1, 1:-1]
        c = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        c = [mc.squeeze(1).astype(np.float32) for mc in c if len(mc) > 2]
        sel = c[_max_len_idx(c)] if c else None
        return Segment(sel) if sel is not None else Segment()
