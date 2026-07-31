"""FastSelectPlugin —— 快速选区插件。

合并 FastSelectMixin + FastSelectViewModel + FastSelectDialog：
- 快速选区状态与交互（矩形拖动 + 种子点选择）
- 分割算法（阈值 / GrabCut / 漫水填充）
- 弹窗 UI（含阈值/GrabCut/漫水填充三标签页）
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, QPoint
from PySide6.QtGui import QMouseEvent, QPainter, QPen, QColor, QBrush
from ultralytics_old.utils import threaded

from openly.ui.commons.debounce_qt import debounce
from openly.share.datamodel.LYSegment import Segment
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.modules.annotation.views.annotationtools.plugins.base import AnnotationPlugin
from openly.modules.annotation.views import fast_selectQT_ui

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool


# ═══════════════════════════════════════════════════════════════
# 纯数据辅助函数
# ═══════════════════════════════════════════════════════════════

def _clip(n: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(n, max_val))



class FastSelectPlugin(AnnotationPlugin):
    """快速选区插件 —— 选区 + 分割计算 + 弹窗。

    绑定到 Tool 后，提供鼠标拖动选区、种子点搜索和分割计算能力。
    弹窗提供阈值 / GrabCut / 漫水填充方法的参数配置。
    """

    plugin_id: str = "fast_select"

    # 形态学闭运算核，避免每次调用时重复创建
    _MORPH_KERNEL: np.ndarray = np.ones((3, 3), np.uint8)

    select_created = Signal()
    refresh_requested = Signal()  # 计算完成后发射，通知 Tool 刷新画布预览
    commit_requested = Signal(Segment)  # 提交时发射，携带 FastSelectSegment

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化快速选区插件。

        Args:
            tool: 宿主 Tool 实例。
            parent: Qt 父对象。
        """
        super().__init__(tool, parent)

        # ── Mixin 状态 ──
        self._fast_active: bool = False
        self.fast_rect: list | None = None
        self.FastSelectSegment: Segment = Segment()
        self.fast_method: str = "threshold"
        self.fast_seed_searching: bool = False
        self.seed: list | None = None
        self._fast_start: tuple[float, float] = (0, 0)

        # ── VM 状态 ──
        self._method: str = "threshold"
        self._threshold_lo: int = 0
        self._threshold_up: int = 255
        self._grabcut_invert: bool = False
        self._rgb_lo: int = 0
        self._rgb_up: int = 0
        self._r_lo: int = 0
        self._r_up: int = 0
        self._g_lo: int = 0
        self._g_up: int = 0
        self._b_lo: int = 0
        self._b_up: int = 0

        # ── UI 加载 ──
        self.ui = fast_selectQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)
        self._connect()

    # ═══════════════════════════════════════════════════════
    # Plugin 钩子
    # ═══════════════════════════════════════════════════════

    def on_init(self) -> None:
        """Tool 初始化后重置选区状态。"""
        self._fast_active = False
        self.fast_rect = None
        self.FastSelectSegment = Segment()
        self.fast_seed_searching = False
        self.seed = None

    @property
    def is_active(self) -> bool:
        """是否处于快速选区模式（拖动或搜索种子点中）。"""
        return self._fast_active or self.fast_seed_searching

    # ═══════════════════════════════════════════════════════
    # 绘制叠加层
    # ═══════════════════════════════════════════════════════

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制快速选区叠加层：虚线选框或种子点光标。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（未使用）。
            transform: 坐标变换器。
            colors: 颜色表（未使用）。
        """
        if self._fast_active and self.fast_rect:
            # 选区矩形：半透明白色填充 + 黄色虚线边框
            x1, y1, x2, y2 = self.fast_rect
            sx1, sy1 = transform.point_pix2screen(x1, y1)
            sx2, sy2 = transform.point_pix2screen(x2, y2)
            fill_color = QColor(255, 255, 255, 80)
            painter.save()
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(fill_color))
            painter.drawRect(int(sx1), int(sy1), int(sx2 - sx1), int(sy2 - sy1))
            painter.restore()
        if self.fast_seed_searching:
            painter.setPen(QPen(Qt.GlobalColor.green, 8, Qt.PenStyle.SolidLine))
            if self._tool is not None:
                painter.drawPoint(
                    int(getattr(self._tool, '_last_mouse_pos', (0, 0))[0]),
                    int(getattr(self._tool, '_last_mouse_pos', (0, 0))[1]),
                )

        # 绘制已计算的分割结果预览：半透明橙色填充 + 边线
        seg = self.FastSelectSegment
        if seg is not None and seg.points is not None and len(seg.points) > 2:
            pts = [transform.point_pix2screen(p[0], p[1]) for p in seg.points]
            qpts = [QPoint(int(x), int(y)) for x, y in pts]
            orange_fill = QColor(255, 165, 0, 100)
            painter.save()
            painter.setPen(QPen(QColor(255, 140, 0), 2, Qt.PenStyle.SolidLine))
            painter.setBrush(QBrush(orange_fill))
            painter.drawPolygon(qpts)
            painter.restore()

    # ═══════════════════════════════════════════════════════
    # 事件处理钩子
    # ═══════════════════════════════════════════════════════

    def on_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标按下：记录拖动起点。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费（快速选区模式中）。
        """
        if not self.is_active:
            return False
        if self._fast_active and not self.fast_seed_searching:
            self._fast_start = (event.x(), event.y())
            return True
        return True

    def on_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标移动：更新选区矩形。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费。
        """
        if not self.is_active:
            return False
        if (self._fast_active and not self.fast_seed_searching
                and event.buttons() == Qt.MouseButton.LeftButton):
            px1, py1 = transform.point_screen2pix(
                self._fast_start[0], self._fast_start[1])
            px2, py2 = transform.point_screen2pix(event.x(), event.y())
            self.fast_rect = [px1, py1, px2, py2]
            return True
        return True

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标释放：计算种子点并发射信号。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费。
        """
        if not self.is_active:
            return False
        if event.button() == Qt.MouseButton.LeftButton:
            px, py = transform.point_screen2pix(event.x(), event.y())
            self.seed = [px, py]
            self.select_created.emit()
        return True

    # ═══════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → 插件逻辑。"""
        self.ui.Thre_cre_sel_pb.clicked.connect(lambda: self._start("threshold"))
        self.ui.GC_cre_sel_pb.clicked.connect(lambda: self._start("grabcut"))
        self.ui.FF_cre_sel_pb.clicked.connect(lambda: self._start("floodfill"))
        self.ui.FF_sel_seed_pb.clicked.connect(self._find_seed)
        self.ui.Finish_pb.clicked.connect(self._on_commit)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Fast_sel_methods_tw.currentChanged.connect(self._method_changed)
        self.ui.FF_lo_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.FF_up_diff_hs.valueChanged.connect(self._ff_changed)

        # 阈值滑块 → 同步参数并重新计算
        self.ui.Thre_lo_th_hs.valueChanged.connect(
            lambda v: (setattr(self, '_threshold_lo', v), self._recompute())
        )
        self.ui.Thre_up_th_hs.valueChanged.connect(
            lambda v: (setattr(self, '_threshold_up', v), self._recompute())
        )
        # GrabCut 反转 → 同步参数并重新计算
        self.ui.GC_invert_cb.stateChanged.connect(
            lambda s: (setattr(self, '_grabcut_invert', bool(s)), self._recompute())
        )

        # 选区完成信号 → 触分计算
        self.select_created.connect(self._on_plugin_select)

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        """关闭时取消选择。"""
        self._on_cancel()
        super().closeEvent(event)

    # ═══════════════════════════════════════════════════════
    # 操作启动 / 提交 / 取消
    # ═══════════════════════════════════════════════════════

    def _start(self, method: str) -> None:
        """启动快速选择，激活选区模式。

        Args:
            method: 分割方法名。
        """
        self.fast_method = method
        self._method = method
        self._fast_active = True
        self.fast_seed_searching = False
        self._show_action_buttons()

    def _find_seed(self) -> None:
        """进入种子搜索模式。"""
        self._show_action_buttons()
        self.fast_seed_searching = True

    def _on_commit(self) -> None:
        """提交 → 发射 commit_requested 信号，携带当前选区。"""
        self._hide_action_buttons()
        self._fast_active = False
        self.fast_rect = None
        self.fast_seed_searching = False
        self.commit_requested.emit(self.FastSelectSegment)
        self.FastSelectSegment = Segment()  # 提交后重置选区
        self.refresh_requested.emit()       # 刷新画布清除预览

    def _on_cancel(self) -> None:
        """取消选择 → 清理状态。"""
        self._fast_active = False
        self.fast_rect = None
        self.fast_seed_searching = False
        self.FastSelectSegment = Segment()

    def _show_action_buttons(self) -> None:
        """显示提交/取消按钮。"""
        self.ui.Finish_pb.setVisible(True)
        self.ui.Cancel_pb.setVisible(True)

    def _hide_action_buttons(self) -> None:
        """隐藏提交/取消按钮。"""
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)

    # ═══════════════════════════════════════════════════════
    # 方法 / 参数切换
    # ═══════════════════════════════════════════════════════

    def _method_changed(self) -> None:
        """标签页切换 → 更新方法。"""
        tab_text = self.ui.Fast_sel_methods_tw.tabText(
            self.ui.Fast_sel_methods_tw.currentIndex()
        )
        self._method = tab_text
        self.ui.FF_color_ch_cbb.setVisible(tab_text == "floodfill")
        self._recompute()

    def _ff_changed(self) -> None:
        """漫水填充参数变更 → 更新参数并重新计算。"""
        ch = self.ui.FF_color_ch_cbb.currentText()
        lo, up = self.ui.FF_lo_diff_hs.value(), self.ui.FF_up_diff_hs.value()
        m = {
            "RGB": ("_rgb_lo", "_rgb_up"),
            "R": ("_r_lo", "_r_up"),
            "G": ("_g_lo", "_g_up"),
            "B": ("_b_lo", "_b_up"),
        }
        if ch in m:
            setattr(self, m[ch][0], lo)
            setattr(self, m[ch][1], up)
        self._recompute()

    # ═══════════════════════════════════════════════════════
    # 选区完成 → 分割计算
    # ═══════════════════════════════════════════════════════

    def _on_plugin_select(self) -> None:
        """选区完成信号 → 触发分割计算。"""
        self.compute(
            rect=self.fast_rect,
            img=self._tool.img if self._tool else None,
            levels_img=self._tool.levels_img if self._tool else None,
            seed=self.seed,
        )

    def _recompute(self) -> None:
        """从当前选区状态触发重算。"""
        if not self.fast_rect:
            return
        self.compute(
            rect=self.fast_rect,
            img=self._tool.img if self._tool else None,
            levels_img=self._tool.levels_img if self._tool else None,
            seed=self.seed,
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
        """根据当前方法计算分割区域，结果写入 FastSelectSegment。

        Args:
            rect: 选择矩形 [x1, y1, x2, y2]。
            img: 源图像数组。
            levels_img: 色阶调整后的图像，优先使用。
            seed: 漫水填充种子点 [x, y]。
        """
        seg = self._compute_segment(rect, img, levels_img, seed)
        self.FastSelectSegment = seg
        self.refresh_requested.emit()

    def _compute_segment(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> Segment:
        """根据当前方法计算分割区域。"""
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
        """选择源图像（优先使用色阶调整后的版本）。"""
        if levels_img is not None:
            return levels_img.astype(np.uint8).copy()
        return img.copy() if img is not None else None

    @staticmethod
    def _rect_opt(rect: list, h: int, w: int) -> tuple[list, int]:
        """裁剪并校验选择矩形，返回新列表不修改入参。"""
        x1 = _clip(math.floor(rect[0]), 0, w)
        y1 = _clip(math.ceil(rect[1]), 0, h)
        x2 = _clip(math.floor(rect[2]), 0, w)
        y2 = _clip(math.ceil(rect[3]), 0, h)
        area = (y2 - y1) * (x2 - x1)
        return [x1, y1, x2, y2], area

    @classmethod
    def _mask_to_segment(
        cls,
        mask: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        strip_border: bool = False,
    ) -> Segment:
        """从二值 mask 提取最大连通域轮廓为 Segment。

        形态学闭运算 → 找轮廓 → 过滤 → 选最长 → 偏移坐标。

        Args:
            mask: 二值图像（uint8, 0/255）。
            offset_x: 轮廓点 x 偏移（用于处理裁剪后的局部 mask）。
            offset_y: 轮廓点 y 偏移。
            strip_border: 形态学之后剥离 1px 边界（floodFill 的填充 mask 自带 +2 padding）。

        Returns:
            最大轮廓对应的 Segment，无有效轮廓时返回空 Segment。
        """
        closed = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cls._MORPH_KERNEL, iterations=2
        )
        if strip_border:
            closed = closed[1:-1, 1:-1]  # 剥离 floodFill 添加的 1px 边界，必须在形态学之后
        raw = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        contours = [
            c.squeeze(1).astype(np.float32) for c in raw if len(c) > 2
        ]
        if not contours:
            return Segment()
        best = max(contours, key=len)  # 一次遍历选出点数最多的轮廓
        best = cls._dedup_contour(best)
        best = cls._simplify_contour(best)
        if len(best) <= 2:
            return Segment()
        if offset_x or offset_y:
            best[:, 0] += offset_x
            best[:, 1] += offset_y
        return Segment(best)

    @staticmethod
    def _dedup_contour(pts: np.ndarray) -> np.ndarray:
        """轮廓点集去重：两阶段处理。

        阶段1 — 连续重合：严格阈值 0.5px，相邻点只删后一个。
        阶段2 — 非连续回环：自适应阈值（对角线 × 0.5%），
        找到非相邻重合点后塌缩中间段，迭代至收敛。

        Args:
            pts: 轮廓点集 [n, 2] float32。

        Returns:
            去重后的点集。
        """
        n = len(pts)
        if n <= 3:
            return pts
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        thresh_adj = 0.5  # 连续重合：固定严格阈值
        thresh_loop = max(diag * 0.005, 1.0)  # 非连续回环：自适应

        keep = np.ones(n, dtype=bool)

        # ── 阶段1：连续重合去重 ──
        for i in range(n - 1):
            if np.linalg.norm(pts[i + 1] - pts[i]) <= thresh_adj:
                keep[i + 1] = False

        # ── 阶段2：非连续回环塌缩 ──
        changed = True
        while changed:
            changed = False
            indices = np.where(keep)[0]
            for pos, i in enumerate(indices):
                tail_idx = indices[pos + 1:]
                if len(tail_idx) <= 1:
                    break
                tail = pts[tail_idx]
                dists = np.linalg.norm(tail - pts[i], axis=1)
                close = np.where(dists <= thresh_loop)[0]
                if len(close) > 0:
                    j = tail_idx[close[0]]
                    if j > i + 1:  # 仅塌缩非相邻段
                        keep[i + 1 : j + 1] = False
                        changed = True
                        break
        return pts[keep]

    @staticmethod
    def _simplify_contour(pts: np.ndarray) -> np.ndarray:
        """Douglas-Peucker 多边形简化。

        epsilon = 外包框对角线 × 0.1%，最小 0.5px，轮廓越大简化越激进。

        Args:
            pts: 轮廓点集 [n, 2] float32。

        Returns:
            简化后的点集。
        """
        n = len(pts)
        if n <= 3:
            return pts
        diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        epsilon = max(diag * 0.001, 0.5)
        # approxPolyDP 需要 [n, 1, 2] 格式，结果 squeeze 回 [n, 2]
        simplified = cv2.approxPolyDP(
            pts.reshape(-1, 1, 2), epsilon, closed=True
        )
        return simplified.squeeze(1).astype(np.float32)

    # ── 具分算法 ──────────────────────────────────────────

    def _threshold_get_object(self, img: np.ndarray, rect: list) -> Segment:
        """阈值分割：灰度化 → cv2.inRange 双阈值 → 形态学闭运算 → 最大轮廓。"""
        h, w = img.shape[:2]
        rect_opt, area = self._rect_opt(rect, h, w)
        if area == 0:
            return Segment()
        if img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        t_img = gray[rect_opt[1]:rect_opt[3], rect_opt[0]:rect_opt[2]]
        # cv2.inRange 等价于 threshold(lo, BINARY) + threshold(up, BINARY_INV) + bitwise_and
        t_mask = cv2.inRange(t_img, self._threshold_lo, self._threshold_up)
        return self._mask_to_segment(t_mask, offset_x=rect_opt[0], offset_y=rect_opt[1])

    def _grabcut_get_object(self, img: np.ndarray, rect: list) -> Segment:
        """GrabCut 分割：迭代分割前/背景 → 二值化 → 形态学闭运算 → 最大轮廓。"""
        h, w = img.shape[:2]
        rect_opt, area = self._rect_opt(rect, h - 1, w - 1)
        if area == 0:
            return Segment()
        if self._grabcut_invert:
            img = 255 - img
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        temp_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.grabCut(img, temp_mask, rect_opt, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        # GC_PR_FGD(3) | GC_FGD(1) → 前景，np.where 已产生 0/255，无需再 threshold
        final_mask = np.where(
            (temp_mask == 1) | (temp_mask == 3), 255, 0
        ).astype(np.uint8)
        return self._mask_to_segment(final_mask)

    def _floodfill_get_object(self, img: np.ndarray, rect: list, seed: np.ndarray) -> Segment:
        """漫水填充分割：从种子点泛洪填充 → 与选择矩形交集 → 形态学闭运算 → 最大轮廓。"""
        img_i = img.astype(np.int32)
        h, w = img_i.shape[:2]
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seed_clamped = [_clip(int(seed[0]), 0, w), _clip(int(seed[1]), 0, h)]
        # 采样判断是否灰度图（步长 32，避免全图 O(h×w) 比较）
        sample = img[::32, ::32] if img.ndim == 3 else img
        if sample.ndim == 3 and sample.shape[2] >= 3:
            gray = bool(
                (sample[:, :, 0] == sample[:, :, 1]).all()
                and (sample[:, :, 1] == sample[:, :, 2]).all()
            )
        else:
            gray = True
        if gray:
            lo_diff = [self._rgb_lo] * 3
            up_diff = [self._rgb_up] * 3
        else:
            lo_diff = [self._b_lo, self._g_lo, self._r_lo]
            up_diff = [self._b_up, self._g_up, self._r_up]
        final_mask = cv2.floodFill(
            img_i, mask, seed_clamped, [0, 0, 0], lo_diff, up_diff,
            flags=cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | 8,
        )[2]
        if rect is not None:
            rect_opt, area = self._rect_opt(list(rect), h, w)
            if area == 0:
                return Segment()
            mask_rect = np.zeros((h + 2, w + 2), np.uint8)
            mask_rect[
                (rect_opt[1] + 1):(rect_opt[3] + 1),
                (rect_opt[0] + 1):(rect_opt[2] + 1),
            ] = 1
            final_mask = ((final_mask == 1) & (mask_rect == 1)).astype(np.uint8)
        # 形态学 + 剥离边界由 _mask_to_segment 统一处理（形态学在 padded mask 上执行）
        return self._mask_to_segment(final_mask, strip_border=True)
