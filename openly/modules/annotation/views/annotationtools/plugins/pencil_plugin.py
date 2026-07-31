"""PencilPlugin —— 铅笔笔刷插件。

合并 PencilMixin + PencilSetViewModel + PencilSetDialog：
- 掩膜笔刷绘制（add/erase 模式）
- 掩膜 ↔ 多边形互转
- 笔触大小和模式弹窗
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent, QPainter, QPen, QColor, QBrush, QPixmap, QImage

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.modules.annotation.views.annotationtools.plugins.base import AnnotationPlugin
from openly.modules.annotation.views import pencil_setQT_ui

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool


class PencilPlugin(AnnotationPlugin):
    """铅笔笔刷插件 —— 掩膜绘制 + 参数 + 弹窗。

    绑定到 Tool 后，提供 add/erase 笔刷模式、掩膜↔多边形转换和拖膜预览。
    弹窗提供铅笔模式和笔触大小设置。
    """

    plugin_id: str = "pencil"

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化铅笔插件。

        Args:
            tool: 宿主 Tool 实例。
            parent: Qt 父对象。
        """
        super().__init__(tool, parent)

        # ── Mixin 状态 ──
        self.use_pencil: bool = False
        self.use_pen: bool = True
        self.pencil_mode: str = "add"  # "add" | "erase"
        self.mask: np.ndarray | None = None
        self.mask_pixmap = None
        self.line_sp: np.ndarray | None = None
        self.line_ep: np.ndarray | None = None
        self.line_width: int = 5
        self._pencil_color_cache: dict = {}
        self._last_pencil_pos: tuple[float, float] | None = None
        self._active_cls: int = 0

        # ── VM 状态 ──
        self._mode: str = "add"
        self._size: int = 30

        # ── 回调（由 Tool 设置）──
        self.on_mask_init: callable | None = None
        """() -> (instances, colors, img_shape) | None —— 获取当前标注数据用于掩膜初始化。"""

        self.on_mask_sync: callable | None = None
        """(segments: list, classes: list) -> None —— 掩膜转多边形后写回实例。"""

        # ── UI 加载 ──
        self.ui = pencil_setQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._connect()

    # ═══════════════════════════════════════════════════════
    # Plugin 钩子
    # ═══════════════════════════════════════════════════════

    @property
    def is_active(self) -> bool:
        """是否处于铅笔模式（消费事件、绘制掩膜）。"""
        return self.use_pencil

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制铅笔笔刷光标和掩膜预览。

        绘制内容：
        - 掩膜半透明叠加
        - 笔刷光标圆

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（未使用）。
            transform: 坐标变换器。
            colors: 颜色表。
        """
        if not self.use_pencil:
            return

        # 掩膜叠加
        if self.mask_pixmap is not None and transform.viewport:
            painter.drawPixmap(transform.viewport, self.mask_pixmap)

        # 笔刷光标
        if self._last_pencil_pos is not None:
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.SolidLine))
            cls = self._active_cls
            color = QColor(
                colors[cls][0] if cls < len(colors) else 255,
                colors[cls][1] if cls < len(colors) else 255,
                colors[cls][2] if cls < len(colors) else 0,
            )
            color.setAlpha(100)
            painter.setBrush(QBrush(color, Qt.BrushStyle.SolidPattern))
            scale = (transform.viewport.width() / transform.pix_width
                     if transform.pix_width > 0 else 1)
            r = self.line_width * scale / 2
            x, y = self._last_pencil_pos
            painter.drawEllipse(int(x), int(y), int(r), int(r))

    # ═══════════════════════════════════════════════════════
    # 事件处理钩子
    # ═══════════════════════════════════════════════════════

    def on_mouse_press(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """铅笔模式鼠标按下。返回 True 表示事件已消费。"""
        if not self.use_pencil:
            return False
        if event.button() == Qt.MouseButton.LeftButton:
            pos = (event.x(), event.y())
            self._last_pencil_pos = pos
            if self._tool is not None:
                self._active_cls = self._tool.cls
            px, py = transform.point_screen2pix(pos[0], pos[1])
            pt = np.array([px, py], dtype=np.float32)
            self.line_sp = pt
            self.line_ep = pt
            colors = self._tool.colors if self._tool else []
            self.pencil_paint(pos, transform, self._tool.cls if self._tool else 0, colors)
            return True
        return False

    def on_mouse_move(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """铅笔模式鼠标移动。返回 True 表示事件已消费。"""
        if not self.use_pencil:
            return False
        pos = (event.x(), event.y())
        self._last_pencil_pos = pos
        if event.buttons() == Qt.MouseButton.LeftButton:
            colors = self._tool.colors if self._tool else []
            self.pencil_paint(pos, transform, self._active_cls, colors)
            return True
        return True

    def on_mouse_release(self, event: QMouseEvent, transform: CoordinateTransform) -> bool:
        """铅笔模式鼠标释放。返回 True 表示事件已消费。"""
        if not self.use_pencil:
            return False
        self.line_sp = None
        self._sync_mask_to_instances()
        return True

    # ═══════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """建立 UI 控件信号 → 插件的连接。"""
        self.ui.Pencil_add_rb.clicked.connect(
            lambda: self._on_mode_selected("add")
        )
        self.ui.Pencil_sub_pb.clicked.connect(
            lambda: self._on_mode_selected("sub")
        )
        self.ui.Pencil_size_hs.valueChanged.connect(self._on_size_changed)

    # ═══════════════════════════════════════════════════════
    # 显示 / 刷新
    # ═══════════════════════════════════════════════════════

    def show(self) -> None:
        """显示前从图像计算最大笔触并同步模式到 UI。"""
        img = self._tool.img if self._tool is not None else None
        max_sz = self.get_max_pencil_size(img)

        self.ui.Pencil_size_hs.setMaximum(max_sz)
        self.ui.Pencil_size_sb.setMaximum(max_sz)

        if self._mode == "add":
            self.ui.Pencil_add_rb.setChecked(True)
        else:
            self.ui.Pencil_sub_pb.setChecked(True)

        super().show()

    # ═══════════════════════════════════════════════════════
    # UI 事件响应
    # ═══════════════════════════════════════════════════════

    def _on_mode_selected(self, mode: str) -> None:
        """铅笔模式变更 → 同步到插件。

        Args:
            mode: 铅笔模式（"add" 或 "sub" / "erase"）。
        """
        self._mode = mode
        self.pencil_mode = mode

    def _on_size_changed(self, value: int) -> None:
        """笔触大小变更 → 同步到插件。

        Args:
            value: 笔触大小。
        """
        self._size = value

    # ═══════════════════════════════════════════════════════
    # VM 工具方法
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def get_max_pencil_size(img: np.ndarray | None = None) -> int:
        """获取基于图像尺寸的最大笔触大小。

        Args:
            img: 图像数组。为 None 时返回默认值 255。

        Returns:
            max(height, width) 或 255。
        """
        if img is not None:
            h, w = img.shape[:2]
            return max(h, w)
        return 255

    # ═══════════════════════════════════════════════════════
    # 模式切换
    # ═══════════════════════════════════════════════════════

    def open_pencil(self, mode: str = "add") -> None:
        """切换到铅笔绘制模式。

        Args:
            mode: 笔刷模式（"add" 或 "erase"）。
        """
        self._mode = mode
        self.use_pen = False
        self.use_pencil = True
        self.pencil_mode = mode
        self._init_mask_from_instances()

    def open_pen(self) -> None:
        """切换到钢笔绘制模式（掩膜转多边形后保存）。"""
        self._sync_mask_to_instances()
        self.use_pen = True
        self.use_pencil = False
        self.mask = None
        self.mask_pixmap = None

    # ═══════════════════════════════════════════════════════
    # 掩膜生命周期（通过回调与 Tool 协作）
    # ═══════════════════════════════════════════════════════

    def _init_mask_from_instances(self) -> None:
        """通过 on_mask_init 回调获取数据，从多边形生成初始掩膜。"""
        if self.on_mask_init is None:
            return
        result = self.on_mask_init()
        if result is None:
            return
        instances, colors, img_shape = result
        self.mask = self.polygons_to_mask(instances, colors, img_shape)
        _, self.mask_pixmap = self.mask_to_pixmap(self.mask)

    def _sync_mask_to_instances(self) -> None:
        """将掩膜转换为多边形，通过 on_mask_sync 回写实例。"""
        if self.mask is None or self.on_mask_sync is None:
            return
        colors = self._tool.colors if self._tool else []
        cls_list, seg_list = self.mask_to_polygons(self.mask, colors)
        self.on_mask_sync(seg_list, cls_list)

    # ═══════════════════════════════════════════════════════
    # 掩膜 ↔ 多边形
    # ═══════════════════════════════════════════════════════

    def polygons_to_mask(
        self, instances: AnnotationInstances, colors: list, img_shape: tuple
    ) -> np.ndarray:
        """将多边形 segments 渲染为 BGR 掩膜图像。

        Args:
            instances: 包含 segments 的标注实例。
            colors: 类别颜色表 [[r,g,b], ...]。
            img_shape: (height, width) 原始图像尺寸。

        Returns:
            (H, W, 3) BGR uint8 掩膜。
        """
        h, w = img_shape[:2]
        mask = np.zeros((h, w, 3), dtype=np.uint8)
        if instances.segments is None:
            return mask
        try:
            for i, seg in enumerate(instances.segments):
                cls_idx = seg.cls if seg.cls >= 0 else 0
                if cls_idx < len(colors):
                    color = copy.copy(colors[cls_idx])
                    color.reverse()  # RGB → BGR
                    cv2.fillPoly(mask, [seg.points.astype(np.int32)], color)
        except Exception as e:
            LOGGER.error(f"多边形转掩膜失败 count={len(instances.segments)}: {e}")
        return mask

    def mask_to_polygons(
        self, mask: np.ndarray, colors: list
    ) -> tuple[list, list]:
        """将 BGR 掩膜转换为多边形列表。

        Args:
            mask: (H, W, 3) BGR uint8 掩膜。
            colors: 类别颜色表 [[r,g,b], ...]。

        Returns:
            (classes, segments) — classes 是 cls ID 列表，segments 是 (N,2) 点列表。
        """
        classes = []
        segments = []
        try:
            for cls_idx, color in enumerate(colors):
                c = copy.copy(color)
                c.reverse()  # RGB → BGR
                cls_mask = cv2.inRange(
                    mask[:, :, 0:3], np.array(c, dtype=np.uint8), np.array(c, dtype=np.uint8)
                )
                contours = cv2.findContours(
                    cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )[0]
                for cnt in contours:
                    if len(cnt) > 2:
                        segments.append(cnt.squeeze(1).astype(np.float32))
                        classes.append(cls_idx)
        except Exception as e:
            LOGGER.error(f"掩膜转多边形失败 shape={mask.shape}: {e}")
        return classes, segments

    def get_pencil_color(self, cls: int, colors: list) -> list:
        """获取笔刷颜色（BGR）。

        add 模式返回当前类别颜色，erase 返回黑色。

        Args:
            cls: 类别 ID。
            colors: 颜色表。

        Returns:
            BGR 颜色列表 [b, g, r]。
        """
        if self.pencil_mode == "add":
            c = copy.copy(colors[cls]) if cls < len(colors) else [0, 255, 0]
            c.reverse()  # RGB → BGR
            return c
        else:
            return [0, 0, 0]

    # ═══════════════════════════════════════════════════════
    # 掩膜 QPixmap 转换
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def mask_to_pixmap(cv_mask: np.ndarray) -> tuple[np.ndarray, QPixmap]:
        """将 OpenCV 掩膜转换为带透明度的 QPixmap。

        Args:
            cv_mask: (H, W, 3) BGR 或 (H, W) 灰度掩膜。

        Returns:
            (bgr_array, QPixmap) — 原始 BGR 数据和半透明 pixmap。
        """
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

    # ═══════════════════════════════════════════════════════
    # 笔刷绘制
    # ═══════════════════════════════════════════════════════

    def pencil_paint(
        self,
        pos: tuple[float, float],
        transform: CoordinateTransform,
        cls: int,
        colors: list,
    ) -> None:
        """笔刷绘制一行（从上次位置到当前位置）。

        Args:
            pos: 屏幕坐标 (x, y)。
            transform: 坐标映射器。
            cls: 当前类别。
            colors: 颜色表。
        """
        if self.mask is None:
            return
        px, py = transform.point_screen2pix(pos[0], pos[1])
        self.line_ep = np.array([px, py], dtype=np.float32)
        if self.line_sp is None:
            self.line_sp = self.line_ep.copy()
        color = self.get_pencil_color(cls, colors)
        cv2.line(
            self.mask,
            self.line_sp.astype(np.int32),
            self.line_ep.astype(np.int32),
            color,
            self.line_width,
        )
        _, self.mask_pixmap = self.mask_to_pixmap(self.mask)
        self.line_sp = self.line_ep.copy()
