"""快速选择对话框 —— 阈值/抓取/漫水填充分割。

自包含的 MVVM 对话框：整合了原 ``FastSelectModel``（纯数据算法）、
``FastSelectViewModel``（信号/线程编排）和 ``FastSelectView``（UI 控件树）
为一个 ``FastSelectDialog`` 类。

MVVM 原则：Dialog 持有 ``FastSelectMixin`` 引用以读取/写入快速选区状态，
计算逻辑不直接触碰任何 widget。图像数据和标注上下文通过属性注入。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PySide6.QtCore import Signal
from openly.ui.commons.debounce_qt import debounce
from ultralytics.utils import threaded

from openly.modules.annotation.contracts.LYSegment import Segment
from openly.modules.annotation.views import fast_selectQT_ui
from openly.ui.framework.base_dialog import FramelessDialog

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.fast_select import FastSelectMixin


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


# ═══════════════════════════════════════════════════════════════
# FastSelectDialog —— 自包含快速选择对话框
# ═══════════════════════════════════════════════════════════════

class FastSelectDialog(FramelessDialog):
    """快速选择对话框（阈值/抓取/漫水填充）。

    自包含数据模型、ViewModel 逻辑和 UI 控件树。
    持有 ``FastSelectMixin`` 引用以读取/写入快速选区状态。

    图像数据通过 ``set_image()`` 注入，标注上下文（task, cls 等）通过属性设置。
    """

    # ── 信号 ──────────────────────────────────────────────────

    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── 内部数据模型 ──
        self._method: str = "threshold"
        # floodfill 参数
        self._rgb_lo, self._rgb_up = 0, 0
        self._r_lo, self._r_up = 0, 0
        self._g_lo, self._g_up = 0, 0
        self._b_lo, self._b_up = 0, 0

        # ── 外部引用 ──
        self._mixin: FastSelectMixin | None = None
        self._img: np.ndarray | None = None

        # ── UI 加载 ──
        self.ui = fast_selectQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)
        self._connect()

    # ═══════════════════════════════════════════════════════════
    # 属性（原 ViewModel 委托属性）
    # ═══════════════════════════════════════════════════════════

    @property
    def method(self) -> str:
        return self._method

    @method.setter
    def method(self, value: str) -> None:
        self._method = value

    @property
    def rgb_lo(self) -> int: return self._rgb_lo
    @rgb_lo.setter
    def rgb_lo(self, value: int) -> None: self._rgb_lo = value

    @property
    def rgb_up(self) -> int: return self._rgb_up
    @rgb_up.setter
    def rgb_up(self, value: int) -> None: self._rgb_up = value

    @property
    def r_lo(self) -> int: return self._r_lo
    @r_lo.setter
    def r_lo(self, value: int) -> None: self._r_lo = value

    @property
    def r_up(self) -> int: return self._r_up
    @r_up.setter
    def r_up(self, value: int) -> None: self._r_up = value

    @property
    def g_lo(self) -> int: return self._g_lo
    @g_lo.setter
    def g_lo(self, value: int) -> None: self._g_lo = value

    @property
    def g_up(self) -> int: return self._g_up
    @g_up.setter
    def g_up(self, value: int) -> None: self._g_up = value

    @property
    def b_lo(self) -> int: return self._b_lo
    @b_lo.setter
    def b_lo(self, value: int) -> None: self._b_lo = value

    @property
    def b_up(self) -> int: return self._b_up
    @b_up.setter
    def b_up(self, value: int) -> None: self._b_up = value

    # ═══════════════════════════════════════════════════════════
    # 外部引用注入
    # ═══════════════════════════════════════════════════════════

    def set_mixin(self, mixin: FastSelectMixin) -> None:
        """绑定 FastSelectMixin（供读取选区状态、接收 Create_Select_Signal）。

        通常传入持有该 Mixin 的 Tool（如 SegmentTool）。
        """
        if self._mixin is not None:
            self._mixin.Create_Select_Signal.disconnect(self._on_mixin_select)
        self._mixin = mixin
        mixin.Create_Select_Signal.connect(self._on_mixin_select)

    @property
    def mixin(self) -> FastSelectMixin | None:
        return self._mixin

    def set_image(self, img: np.ndarray | None) -> None:
        """注入当前图像数据（用于分割计算）。levels_img 从 Mixin 读取。"""
        self._img = img

    # ═══════════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════════

    def showEvent(self, event) -> None:
        """显示时连接 Mixin 信号。"""
        super().showEvent(event)

    def closeEvent(self, event) -> None:
        """关闭时取消选择并断开 Mixin 信号。"""
        self._on_cancel()
        if self._mixin is not None:
            try:
                self._mixin.Create_Select_Signal.disconnect(self._on_mixin_select)
            except RuntimeError:
                pass
        super().closeEvent(event)

    # ═══════════════════════════════════════════════════════════
    # UI 连接
    # ═══════════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → Dialog 逻辑。"""
        self.ui.Thre_cre_sel_pb.clicked.connect(lambda: self._start("threshold"))
        self.ui.GC_cre_sel_pb.clicked.connect(lambda: self._start("grabcut"))
        self.ui.FF_cre_sel_pb.clicked.connect(lambda: self._start("floodfill"))
        self.ui.FF_sel_seed_pb.clicked.connect(self._find_seed)
        self.ui.Finish_pb.clicked.connect(self._on_commit)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Fast_sel_methods_tw.currentChanged.connect(self._method_changed)
        self.ui.FF_lo_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.FF_up_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.Dialog_close_pb.clicked.connect(self._on_cancel)

        # 阈值滑块 → 重新计算
        self.ui.Thre_lo_th_hs.valueChanged.connect(lambda: self._recompute())
        self.ui.Thre_up_th_hs.valueChanged.connect(lambda: self._recompute())
        # GrabCut 反转
        self.ui.GC_invert_cb.stateChanged.connect(lambda: self._recompute())

        # 自身信号 → 控件更新
        self.cancelled.connect(lambda: self.ui.Finish_pb.setVisible(False))
        self.cancelled.connect(lambda: self.ui.Cancel_pb.setVisible(False))

    # ═══════════════════════════════════════════════════════════
    # 操作启动
    # ═══════════════════════════════════════════════════════════

    def _start(self, method: str) -> None:
        """启动快速选择（设置方法，激活 Mixin 选区模式）。"""
        self.method = method
        self._show_action_buttons()
        if self._mixin is not None:
            self._mixin._fast_active = True
            self._mixin.fast_method = method
            self._mixin.fast_seed_searching = False

    def _find_seed(self) -> None:
        """进入种子搜索模式。"""
        self._show_action_buttons()
        if self._mixin is not None:
            self._mixin.fast_seed_searching = True

    def _show_action_buttons(self) -> None:
        self.ui.Finish_pb.setVisible(True)
        self.ui.Cancel_pb.setVisible(True)

    # ═══════════════════════════════════════════════════════════
    # Mixin 信号处理
    # ═══════════════════════════════════════════════════════════

    def _on_mixin_select(self) -> None:
        """Mixin 完成选区（鼠标释放）→ 触发分割计算。"""
        if self._mixin is None:
            return
        self.compute(
            rect=self._mixin.fast_rect,
            img=self._img,
            levels_img=self._mixin.levels_img if self._mixin else None,
            seed=self._mixin.seed,
        )

    # ═══════════════════════════════════════════════════════════
    # 方法 / 参数切换
    # ═══════════════════════════════════════════════════════════

    def _method_changed(self) -> None:
        tab_text = self.ui.Fast_sel_methods_tw.tabText(
            self.ui.Fast_sel_methods_tw.currentIndex()
        )
        self.method = tab_text
        # 仅在 floodfill 标签页显示通道选择
        self.ui.FF_color_ch_cbb.setVisible(tab_text == "floodfill")
        if self._mixin is not None:
            self._mixin.fast_method = tab_text
        self._recompute()

    def _ff_changed(self) -> None:
        """漫水填充参数变更 → 更新模型参数并重新计算。"""
        ch = self.ui.FF_color_ch_cbb.currentText()
        lo, up = self.ui.FF_lo_diff_hs.value(), self.ui.FF_up_diff_hs.value()
        m = {
            "RGB": ("rgb_lo", "rgb_up"),
            "R": ("r_lo", "r_up"),
            "G": ("g_lo", "g_up"),
            "B": ("b_lo", "b_up"),
        }
        if ch in m:
            setattr(self, m[ch][0], lo)
            setattr(self, m[ch][1], up)

        if self._mixin is not None:
            self.compute(
                rect=self._mixin.fast_rect,
                img=self._img,
                levels_img=self._mixin.levels_img if self._mixin else None,
                seed=self._mixin.seed,
            )

    # ═══════════════════════════════════════════════════════════
    # 分割计算
    # ═══════════════════════════════════════════════════════════

    def _recompute(self) -> None:
        """从 Mixin 读取当前选区状态并触发重算。"""
        if self._mixin is None or not self._mixin.fast_rect:
            return
        self.compute(
            rect=self._mixin.fast_rect,
            img=self._img,
            levels_img=self._mixin.levels_img if self._mixin else None,
            seed=self._mixin.seed,
        )

    @debounce(10)
    @threaded
    def compute(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> None:
        """根据当前方法计算分割区域，结果写入 Mixin.FastSelectSegment。"""
        seg = self._compute_segment(rect, img, levels_img, seed)
        if self._mixin is not None:
            self._mixin.FastSelectSegment = seg

    # ═══════════════════════════════════════════════════════════
    # 提交 / 取消
    # ═══════════════════════════════════════════════════════════

    def _on_commit(self) -> None:
        """提交 → 调用 Mixin.on_fast_select_commit 回调。"""
        self._hide_action_buttons()
        if self._mixin is not None:
            self._mixin._fast_active = False
            self._mixin.fast_rect = None
            self._mixin.fast_seed_searching = False
            if self._mixin.on_fast_select_commit is not None:
                self._mixin.on_fast_select_commit()

    def _on_cancel(self) -> None:
        """取消选择 → 清理 Mixin 状态。"""
        if self._mixin is not None:
            self._mixin._fast_active = False
            self._mixin.fast_rect = None
            self._mixin.fast_seed_searching = False
            self._mixin.FastSelectSegment = Segment()
        self.cancelled.emit()

    # ═══════════════════════════════════════════════════════════
    # 分割算法（原 FastSelectModel，纯数据 → 纯数据）
    # ═══════════════════════════════════════════════════════════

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

        if self._method == "threshold":
            return self._threshold_get_object(src_img, rect)
        elif self._method == "grabcut":
            return self._grabcut_get_object(src_img, rect)
        elif self._method == "floodfill" and seed is not None:
            return self._floodfill_get_object(src_img, rect, seed)
        else:
            return Segment()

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

    # ── 具体算法 ──

    def _threshold_get_object(self, img: np.ndarray, rect: list) -> list:
        """阈值分割：灰度化 → 双阈值二值化（lo/hi 滑块） → 形态学闭运算 → 最大轮廓。

        Args:
            img: 输入图像（BGR/灰度）。
            rect: 选择矩形 [x1, y1, x2, y2]。

        Returns:
            最大轮廓点集 [[x,y], ...]。
        """
        th_lo = self.ui.Thre_lo_th_sb.value()
        th_up = self.ui.Thre_up_th_sb.value()
        h, w = img.shape[:2]
        rect, area = self._rect_opt(rect, h, w)
        if area == 0:
            return []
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
            return []
        c_list = []
        for mc in c:
            if len(mc) > 2:
                mc = mc.squeeze(1).astype(np.float32)
                mc[:, 0] += rect[0]
                mc[:, 1] += rect[1]
                c_list.append(mc)
        sel = c_list[_max_len_idx(c_list)] if c_list else None
        return Segment(sel) if sel is not None else Segment()

    def _grabcut_get_object(self, img: np.ndarray, rect: list) -> list:
        """GrabCut 分割：迭代分割前/背景 → 提取前景掩膜 → 二值化 → 形态学闭运算 → 最大轮廓。

        Args:
            img: 输入图像（BGR）。
            rect: 选择矩形 [x1, y1, x2, y2]。

        Returns:
            最大前景轮廓点集 [[x,y], ...]。
        """
        h, w = img.shape[:2]
        rect, area = self._rect_opt(rect, h - 1, w - 1)
        if area == 0:
            return []
        # 反转（勾选时对暗色背景目标效果更好）
        if self.ui.GC_invert_cb.isChecked():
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

    def _floodfill_get_object(self, img: np.ndarray, rect: list, seed: np.ndarray) -> list:
        """漫水填充分割：从种子点出发，在颜色容差范围内泛洪填充 → 与选择矩形交集 → 形态学闭运算 → 最大轮廓。

        Args:
            img: 输入图像（BGR）。
            rect: 选择矩形 [x1, y1, x2, y2]。
            seed: 种子点 [x, y]。

        Returns:
            最大连通区域轮廓点集 [[x,y], ...]。
        """
        img_i = img.astype(np.int32)
        h, w = img_i.shape[:2]
        # 泛洪填充掩膜（+2 边框避免边界判断）
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seed = [_clip(int(seed[0]), 0, w), _clip(int(seed[1]), 0, h)]
        # 判断灰度/彩色 → 选择对应通道的容差
        gray = (img_i[:, :, 0] == img_i[:, :, 1]).all() and (img_i[:, :, 1] == img_i[:, :, 2]).all()
        if gray:
            lo_diff = [self._rgb_lo] * 3
            up_diff = [self._rgb_up] * 3
        else:
            lo_diff = [self._b_lo, self._g_lo, self._r_lo]
            up_diff = [self._b_up, self._g_up, self._r_up]
        # 泛洪填充（固定范围 + 仅掩膜模式 + 8 邻域）
        final_mask = cv2.floodFill(
            img_i, mask, seed, [0, 0, 0], lo_diff, up_diff,
            flags=cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 8,
        )[2]
        # 与选择矩形取交集，限制搜索范围
        if rect is not None:
            rect_opt, area = self._rect_opt(list(rect), h, w)
            if area == 0:
                return []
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
