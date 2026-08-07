"""FastSelectPlugin —— 快速选区插件。

合并 FastSelectMixin + FastSelectViewModel + FastSelectDialog：
- 快速选区状态与交互（矩形拖动 + 种子点选择）
- 分割算法（阈值 / 漫水填充）
- 弹窗 UI（含阈值/漫水填充标签页）
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, QPoint, QPointF, QRectF
from PySide6.QtWidgets import QHBoxLayout
from PySide6.QtGui import QMouseEvent, QPainter, QPen, QColor, QBrush, QPolygonF
from openly.share.ops.threading import threaded

from openly.ui.commons.debounce_qt import debounce
from openly.ui.widgets.segmented_control import SegmentedControl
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
    弹窗提供阈值 / 漫水填充方法的参数配置。
    """

    plugin_id: str = "fast_select"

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

        # ── 分段控件按钮组 ──
        self._segmented_control: SegmentedControl | None = None

        # ── VM 状态 ──
        self._method: str = "threshold"
        self._threshold_lo: int = 0
        self._threshold_up: int = 255
        self._rgb_lo: int = 0
        self._rgb_up: int = 0
        self._r_lo: int = 0
        self._r_up: int = 0
        self._g_lo: int = 0
        self._g_up: int = 0
        self._b_lo: int = 0
        self._b_up: int = 0
        self._dilate_px: int = 0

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
        self._fast_active = True
        self.fast_rect = None
        self.FastSelectSegment = Segment()
        self.fast_seed_searching = False
        self.seed = None

    @property
    def is_active(self) -> bool:
        """对话框可见即处于选区模式，始终消费鼠标事件。"""
        return self.isVisible()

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
        if self.fast_rect:
            # 选区矩形：半透明白色填充 + 黄色虚线边框（浮点坐标）
            x1, y1, x2, y2 = self.fast_rect
            sx1, sy1 = transform.point_pix2screen(x1, y1)
            sx2, sy2 = transform.point_pix2screen(x2, y2)
            fill_color = QColor(255, 255, 255, 80)
            painter.save()
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(fill_color))
            painter.drawRect(QRectF(sx1, sy1, sx2 - sx1, sy2 - sy1))
            painter.restore()
        if self.fast_seed_searching:
            painter.setPen(QPen(Qt.GlobalColor.green, 8, Qt.PenStyle.SolidLine))
            if self._tool is not None:
                pos = getattr(self._tool, '_last_mouse_pos', (0, 0))
                painter.drawPoint(QPointF(pos[0], pos[1]))

        # 绘制已计算的分割结果预览：半透明橙色填充 + 边线
        # 轮廓点偏移 (0.5, 0.5) 使像素坐标居中于屏幕像素，避免与裁图框右侧/底边差 1px
        seg = self.FastSelectSegment
        if seg is not None and seg.points is not None and len(seg.points) > 2:
            pts = [transform.point_pix2screen(p[0], p[1]) for p in seg.points]
            qpoly = QPolygonF([QPointF(x, y) for x, y in pts])
            orange_fill = QColor(255, 165, 0, 100)
            painter.save()
            painter.setPen(QPen(QColor(255, 140, 0), 2, Qt.PenStyle.SolidLine))
            painter.setBrush(QBrush(orange_fill))
            painter.drawPolygon(qpoly)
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
        if not self.fast_seed_searching:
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
        if (not self.fast_seed_searching
                and event.buttons() == Qt.MouseButton.LeftButton):
            px1, py1 = transform.point_screen2pix(
                self._fast_start[0], self._fast_start[1])
            px2, py2 = transform.point_screen2pix(event.x(), event.y())
            # 归一化：确保 x1≤x2, y1≤y2，与绘制和 _rect_opt 统一
            self.fast_rect = [min(px1, px2), min(py1, py2),
                              max(px1, px2), max(py1, py2)]
            return True
        return True

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """鼠标释放：种子模式下锁定种子；普通模式下触发分割计算。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已消费。
        """
        if not self.is_active:
            return False
        if event.button() == Qt.MouseButton.LeftButton:
            if self.fast_seed_searching:
                # 种子搜索模式：设置种子并锁定，退出搜索模式
                px, py = transform.point_screen2pix(event.x(), event.y())
                self.seed = [px, py]
                self.fast_seed_searching = False
                self.ui.FF_sel_seed_pb.setText("选取种子点")
            self.select_created.emit()
            self._show_action_buttons()
        return True

    # ═══════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → 插件逻辑。"""
        # ── 分段控件（替换 QTabWidget） ──
        sc = SegmentedControl(self.ui.segmented_placeholder)
        sc.add_segment("阈值分割")
        sc.add_segment("漫水填充")
        sc.currentChanged.connect(self._on_method_clicked)
        self._segmented_control = sc
        # 将 SegmentedControl 填入 placeholder 的布局
        placeholder_layout = QHBoxLayout(self.ui.segmented_placeholder)
        placeholder_layout.setContentsMargins(16, 8, 16, 0)
        placeholder_layout.addWidget(sc)

        # ── 操作按钮 ──
        self.ui.FF_sel_seed_pb.clicked.connect(self._find_seed)
        self.ui.Finish_pb.clicked.connect(self._on_commit)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.FF_lo_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.FF_up_diff_hs.valueChanged.connect(self._ff_changed)

        # 阈值滑块 → 同步参数并重新计算
        self.ui.Thre_lo_th_hs.valueChanged.connect(
            lambda v: (setattr(self, '_threshold_lo', v), self._recompute())
        )
        self.ui.Thre_up_th_hs.valueChanged.connect(
            lambda v: (setattr(self, '_threshold_up', v), self._recompute())
        )

        # 轮廓外扩滑块
        self.ui.Dilate_px_hs.valueChanged.connect(
            lambda v: (setattr(self, '_dilate_px', v), self._recompute())
        )

        # 选区完成信号 → 触分计算
        self.select_created.connect(self._on_plugin_select)

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def showEvent(self, event) -> None:
        """显示时激活选区模式。"""
        self._fast_active = True
        super().showEvent(event)

    def closeEvent(self, event) -> None:
        """关闭时重置状态。"""
        self._fast_active = False
        self.fast_rect = None
        self.fast_seed_searching = False
        self.ui.FF_sel_seed_pb.setText("选取种子点")
        self.FastSelectSegment = Segment()
        super().closeEvent(event)

    # ═══════════════════════════════════════════════════════
    # 种子 / 提交 / 取消
    # ═══════════════════════════════════════════════════════

    def _find_seed(self) -> None:
        """切换种子搜索模式：进入搜索 → 按钮变为确定种子；再次点击退出。"""
        if self.fast_seed_searching:
            self.fast_seed_searching = False
            self.ui.FF_sel_seed_pb.setText("选取种子点")
        else:
            self.fast_seed_searching = True
            self.ui.FF_sel_seed_pb.setText("确定种子")

    def _on_commit(self) -> None:
        """提交 → 发射 commit_requested 信号，携带当前选区。"""
        self._hide_action_buttons()
        self.fast_rect = None
        self.fast_seed_searching = False
        self.ui.FF_sel_seed_pb.setText("选取种子点")
        self.commit_requested.emit(self.FastSelectSegment)
        self.FastSelectSegment = Segment()  # 提交后重置选区
        self.refresh_requested.emit()       # 刷新画布清除预览

    def _on_cancel(self) -> None:
        """取消 → 清除当前选区，保持选区模式可立即重拖。"""
        self._hide_action_buttons()
        self.fast_rect = None
        self.fast_seed_searching = False
        self.ui.FF_sel_seed_pb.setText("选取种子点")
        self.FastSelectSegment = Segment()
        self.refresh_requested.emit()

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

    def _on_method_clicked(self, index: int) -> None:
        """分段控件点击 → 切换方法 + StackedWidget 页面。"""
        self.ui.Fast_sel_methods_sw.setCurrentIndex(index)
        self._method = "threshold" if index == 0 else "floodfill"
        # 切换方法时重置种子和种子搜索状态
        self.seed = None
        self.fast_seed_searching = False
        self.ui.FF_sel_seed_pb.setText("选取种子点")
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
        """裁剪并校验选择矩形，返回新列表不修改入参。

        归一化坐标确保 x1≤x2, y1≤y2；x1/y1 用 floor 取起始、x2/y2 用 ceil
        取终止，与 numpy 切片 [start:end) 语义一致，确保覆盖选区内的所有像素。
        """
        x1 = _clip(math.floor(min(rect[0], rect[2])), 0, w)
        y1 = _clip(math.floor(min(rect[1], rect[3])), 0, h)
        x2 = _clip(math.ceil(max(rect[0], rect[2])), 0, w)
        y2 = _clip(math.ceil(max(rect[1], rect[3])), 0, h)
        area = (y2 - y1) * (x2 - x1)
        return [x1, y1, x2, y2], area

    @classmethod
    def _mask_to_segment(
        cls,
        mask: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        strip_border: bool = False,
        dilate_px: int = 0,
    ) -> Segment:
        """从二值 mask 提取最大连通域轮廓为 Segment。

        形态学闭运算 → 轮廓外扩/内缩 → 找轮廓 → 过滤 → 选最长 → 去重 → 简化 → 偏移坐标。

        Args:
            mask: 二值图像（uint8, 0/255）。
            offset_x: 轮廓点 x 偏移（用于处理裁剪后的局部 mask）。
            offset_y: 轮廓点 y 偏移。
            strip_border: 形态学之后剥离 1px 边界（floodFill 的填充 mask 自带 +2 padding）。
            dilate_px: 轮廓外扩（正）或内缩（负）的像素数，0 不处理。

        Returns:
            最大轮廓对应的 Segment，无有效轮廓时返回空 Segment。
        """
        # ── 自适应核大小：预扫描原始 mask 中最大轮廓，根据外包框对角线计算核 ──
        pre_scan = mask[1:-1, 1:-1] if strip_border else mask
        raw_pre = cv2.findContours(
            pre_scan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        pre_contours = [c for c in raw_pre if len(c) > 2]
        if pre_contours:
            best_pre = max(pre_contours, key=len)
            bx, by, bw, bh = cv2.boundingRect(best_pre)
            diag = float(np.linalg.norm([bw, bh]))
            # 核大小与轮廓对角线成正比，限制在 3~9 且为奇数
            ksize = max(5, min(9, int(diag * 0.06) // 2 * 2 + 1))
            kernel = np.ones((ksize, ksize), np.uint8)
        else:
            kernel = np.ones((3, 3), np.uint8)  # 无轮廓时回退默认 3×3

        closed = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel, iterations=1
        )
        # 轮廓外扩/内缩：正值为 dilate（外扩），负值为 erode（内缩）
        if dilate_px != 0:
            px = abs(dilate_px)
            dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            if dilate_px > 0:
                closed = cv2.dilate(closed, dk, iterations=px)
            else:
                closed = cv2.erode(closed, dk, iterations=px)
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
        # 栅格化回填后重新提取外轮廓：消除 mask 边界自交产生的螺旋轮廓
        best = cls._unwrap_spiral(best, *closed.shape[:2])
        # 先去重再去简化：去重清除打结/回环噪声后再 DP，保证贴边精度
        best = cls._dedup_contour(best)
        best = cls._simplify_contour(best)
        if len(best) <= 2:
            return Segment()
        # 退化多边形检查：共线点集（如 (10,4)(10,6)(10,10)）面积为零，
        # 虽通过 len>2 但仍是一条线，cv2.contourArea 返回 0 过滤掉
        if cv2.contourArea(best.reshape(-1, 1, 2)) < 0.5:
            return Segment()
        # 法线方向判断：右边缘点 x+1，下边缘点 y+1
        # 对闭合 CCW 轮廓，取前后邻边外法线的平均，依主方向偏移
        n = len(best)
        if n >= 3:
            prev = np.roll(best, 1, axis=0)
            next_ = np.roll(best, -1, axis=0)
            v1 = best - prev    # 入边
            v2 = next_ - best   # 出边
            eps = 1e-8
            n1 = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + eps)
            n2 = v2 / (np.linalg.norm(v2, axis=1, keepdims=True) + eps)
            # CCW 轮廓外法线 = 边向量顺时针旋转 90°：(dx, dy) → (dy, -dx)
            out1 = np.column_stack([n1[:, 1], -n1[:, 0]])
            out2 = np.column_stack([n2[:, 1], -n2[:, 0]])
            normal = out1 + out2  # 顶点法线（无需再归一化，只比大小）
            right_mask = (normal[:, 0] > 0) & (np.abs(normal[:, 0]) >= np.abs(normal[:, 1]))
            bottom_mask = (normal[:, 1] > 0) & (np.abs(normal[:, 1]) > np.abs(normal[:, 0]))
            best[right_mask, 0] += 1
            best[bottom_mask, 1] += 1
        if offset_x or offset_y:
            best[:, 0] += offset_x
            best[:, 1] += offset_y
        return Segment(best)

    @staticmethod
    def _unwrap_spiral(pts: np.ndarray, h: int, w: int) -> np.ndarray:
        """栅格化回填后重新提取外轮廓，消除自交/螺旋。

        将轮廓填充到临时二值图后重新 findContours，
        自交处会被填平，螺旋内圈被消除，只保留最外层包络。

        Args:
            pts: 轮廓点集 [n, 2] float32。
            h: mask 高度（closed 裁剪后的行数）。
            w: mask 宽度（closed 裁剪后的列数）。

        Returns:
            修复后的简单多边形轮廓点集。
        """
        if len(pts) <= 3:
            return pts

        # 钳制坐标到有效范围，转为整数像素坐标
        pts_i = np.clip(pts, 0, [w - 1, h - 1]).astype(np.int32)
        pts_i = pts_i.reshape(-1, 1, 2)

        # 栅格化填充：thickness=-1 按奇偶填充规则填满内部
        tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(tmp, [pts_i], -1, 255, -1)

        # 重新提取外轮廓 → 必然是简单多边形
        contours = cv2.findContours(
            tmp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        valid = [c for c in contours if len(c) > 2]
        if not valid:
            return pts  # 回退：保留原始轮廓

        best = max(valid, key=len)
        return best.squeeze(1).astype(np.float32)

    @staticmethod
    def _dedup_contour(pts: np.ndarray) -> np.ndarray:
        """轮廓点集去重：清理重合点与落在边上的冗余顶点。

        阶段1 — 连续 + 不连续重合：先用 O(n) 向量化清理相邻重合点，
        再逐点扫描删除后续所有距离 ≤0.5px 的点，
        处理轮廓自回环产生的非相邻重合。

        阶段2 — 边缘共线去噪：检测落在轮廓任一边（连续两点连线）
        上的冗余顶点，迭代至收敛。封闭轮廓中此类顶点会将其切分为
        多个子区域，对形状无贡献，必须清除。

        不自适应检测非连续回环：窄弯处的正常轮廓与自交噪声
        在原始点密度下无法可靠区分，交由后续 DP 简化处理。

        Args:
            pts: 轮廓点集 [n, 2] float32。

        Returns:
            去重后的点集。
        """
        n = len(pts)
        if n <= 3:
            return pts
        thresh = 2  # 统一严格阈值（像素）

        keep = np.ones(n, dtype=bool)

        # ── 阶段1：连续 + 不连续重合去重 ──
        # 1a. 连续重合：相邻点距离 ≤ thresh 时删后一个（向量化，O(n)）
        dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep[1:][dists <= thresh] = False
        # 1b. 不连续重合：逐点扫描，删除后续所有距离 ≤ thresh 的点
        for i in range(n - 1):
            if not keep[i]:
                continue
            dists = np.linalg.norm(pts[i + 1:] - pts[i], axis=1)
            keep[i + 1:][dists <= thresh] = False

        # ── 阶段2：边缘共线去噪（向量化，迭代至收敛）──
        # 检测落在轮廓任一边（连续两点连线）上的冗余顶点。
        # 封闭轮廓中顶点落在非邻边上会导致轮廓被切分为多个子区域，
        # 此类顶点对形状无贡献，必须清除。
        while True:
            kept_idx = np.where(keep)[0]
            m = len(kept_idx)
            if m < 3:
                break

            kept_pts = pts[kept_idx]  # [m, 2]

            # 构建封闭轮廓的边：edge k = (P_k, P_{k+1 % m})
            e_start = kept_pts                    # [m, 2]
            e_end = np.roll(kept_pts, -1, axis=0) # [m, 2]
            e_vec = e_end - e_start               # [m, 2]
            e_len2 = np.sum(e_vec ** 2, axis=1)   # [m]

            # 每个顶点到每条边起点的向量：[m, m, 2]
            pt_vec = kept_pts[:, None, :] - e_start[None, :, :]

            # 叉积绝对值 → 顶点到边所在直线距离 × |e|
            cross = np.abs(
                pt_vec[:, :, 0] * e_vec[None, :, 1]
                - pt_vec[:, :, 1] * e_vec[None, :, 0]
            )  # [m, m]

            # 点到边的垂直距离
            e_len = np.sqrt(e_len2)
            perp_dist = np.full((m, m), np.inf)
            np.divide(cross, e_len, out=perp_dist, where=(e_len[None, :] > 0))

            # 投影点积 → 判断顶点投影是否落在边的两端点之间
            dot = np.sum(pt_vec * e_vec[None, :, :], axis=2)  # [m, m]
            between = (dot >= 0) & (dot <= e_len2[None, :])

            # 在边上：垂直距离 ≤ thresh 且投影在端点之间
            on_edge = (perp_dist <= thresh) & between

            # 排除顶点自身的两条邻边（端点在边上不算冗余）
            for k in range(m):
                on_edge[k, k] = False             # 顶点是边起点
                on_edge[k, (k - 1) % m] = False   # 顶点是前一条边的终点

            remove = np.any(on_edge, axis=1)
            if not np.any(remove):
                break
            keep[kept_idx[remove]] = False

        return pts[keep]

    @staticmethod
    def _simplify_contour(pts: np.ndarray) -> np.ndarray:
        """Douglas-Peucker 多边形简化。

        epsilon = 外包框对角线 × 0.1%，最小 0.5px，轮廓越大简化越激进。
        小物体（≤500px 对角）统一用 0.5px，消除像素级锯齿但不伤形状。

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
        return self._mask_to_segment(t_mask, offset_x=rect_opt[0], offset_y=rect_opt[1], dilate_px=self._dilate_px)

    def _floodfill_get_object(self, img: np.ndarray, rect: list, seed: np.ndarray) -> Segment:
        """漫水填充分割：从种子点泛洪填充 → 与选择矩形交集 → 形态学闭运算 → 最大轮廓。"""
        img_i = img.astype(np.int32)
        h, w = img_i.shape[:2]
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        seed_clamped = [_clip(round(seed[0]), 0, w), _clip(round(seed[1]), 0, h)]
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
        return self._mask_to_segment(final_mask, strip_border=True, dilate_px=self._dilate_px)
