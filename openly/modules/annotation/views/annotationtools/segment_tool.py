"""SegmentTool —— 分割（多边形）标注工具。

通过 PencilMixin + FastSelectMixin 混入提供三种标注模式：
- 钢笔（多边形顶点）绘制
- 铅笔（掩膜笔刷）绘制
- 快速选区（阈值/泛洪填充）
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, QPoint, QPointF
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPainter, QColor, QPen, QBrush, QAction, QPolygonF
from PySide6.QtWidgets import QMenu

from openly.share import LOGGER
from openly.share.datamodel.LYSegment import Segment, Segments
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.geometry import (
    judgePointInCircle, judgePointUpLine,
    get_segment_diagnol_point, points2qpolygon,
)
from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.modules.annotation.contracts.draw_utils import draw_text_with_background
from openly.modules.annotation.views.annotationtools.plugins.levels_plugin import LevelsPlugin
from openly.modules.annotation.views.annotationtools.plugins.fast_select_plugin import FastSelectPlugin
from openly.modules.annotation.views.annotationtools.plugins.pencil_plugin import PencilPlugin


class SegmentTool(AnnotationTool):
    """分割标注 Tool —— 钢笔 + 铅笔 + 快速选区。

    插件:
        LevelsPlugin: 色阶增强覆盖层
        PencilPlugin: 掩膜笔刷绘制（add/erase）
        FastSelectPlugin: 快速选区（阈值/泛洪填充）→ 多边形

    锚点:
        _seg_a1 / _seg_a2 表示多边形的边或顶点索引。
        相等 = 命中顶点，不等 = 命中边。

    属性:
        task (str): 任务类型，固定为 ``"segment"``。
        show_area (bool): 是否显示每个多边形的面积。
        show_cls (bool): 是否显示类别标签。
        colors (list): 当前类别颜色表。
        _seg_a1 (int): 锚点 A（顶点/边起点索引，-1 = 无效）。
        _seg_a2 (int): 锚点 B（顶点/边终点索引）。
    """

    task: str = "segment"
    plugins = [LevelsPlugin, PencilPlugin, FastSelectPlugin]

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化分割工具。

        父类自动创建 Levels + Pencil + FastSelect 插件，
        设置显示开关、锚点状态并连接各类回调。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self.show_area: bool = False
        self.show_cls: bool = True
        self.colors: list = []
        self._seg_a1: int = -1
        self._seg_a2: int = -1
        self._committed_count: int = 0
        self._last_commit_time: float = 0.0
        # 插件信号连接
        fast_sel = self.get_plugin("fast_select")
        if fast_sel is not None:
            fast_sel.commit_requested.connect(self._on_fast_select_commit)
        pencil = self.get_plugin("pencil")
        if pencil is not None:
            pencil.on_mask_init = self._on_mask_init
            pencil.on_mask_sync = self._on_mask_sync

    # ═══════════════════════════════════════════════════════
    # 状态方法（覆写基类）
    # ═══════════════════════════════════════════════════════

    def finish_draw(self) -> None:
        """完成绘制。

        删除浮点顶点，点数不足 3 时删除整个多边形。
        """
        inst = self.true_instances
        idx = self.active_index
        if inst is not None and inst.segments is not None and 0 <= idx < len(inst.segments):
            seg = inst.segments[idx]
            if len(seg.points) > self._committed_count:
                seg.delete_point(-1)  # 删除浮点顶点
            if len(seg.points) < 3:
                self._remove_segment(inst, idx)
            else:
                inst.getBoundingRect()  # 多边形完成时同步 bboxes
        self._committed_count = 0
        super().finish_draw()

    def begin_draw(self, index: int) -> None:
        """开始绘制新多边形。

        重置锚点到顶点 0，进入钢笔绘制模式。

        Args:
            index: 新实例将写入的索引位置。
        """
        super().begin_draw(index)
        self._seg_a1 = self._seg_a2 = 0
        self._committed_count = 0
        self._last_commit_time = 0.0

    def deselect(self) -> None:
        """取消选中并重置锚点。"""
        super().deselect()
        self._seg_a1 = self._seg_a2 = -1

    # ═══════════════════════════════════════════════════════
    # Instances 加载钩子
    # ═══════════════════════════════════════════════════════

    def _on_instances_loaded(self) -> None:
        """图片切换时，若处于铅笔模式则从实例重建掩膜。"""
        pencil = self.get_plugin("pencil")
        if pencil is not None and pencil.use_pencil:
            pencil._init_mask_from_instances()

    # ═══════════════════════════════════════════════════════
    # 绘制
    # ═══════════════════════════════════════════════════════

    def _draw_task(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
        pred: bool = False,
    ) -> None:
        """绘制分割任务内容：多边形 + 叠加层。

        根据当前模式：
        - 钢笔模式（use_pen）：绘制多边形
        - 铅笔模式（use_pencil）：绘制掩膜叠加层
        - 快速选区模式（fast_create）：绘制快速选区叠加层
        - 预测模式（pred）：绘制预测多边形

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（已转换到屏幕坐标）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
            pred: True 表示绘制预测结果。
        """
        self.colors = colors
        pencil = self.get_plugin("pencil")
        fast_sel = self.get_plugin("fast_select")
        if not pred and (pencil is None or pencil.use_pen):
            self._draw_polygons(painter, instances, transform, colors, pred=False)
        elif pred:
            self._draw_polygons(painter, instances, transform, colors, pred=True)
        # 非预测模式：绘制铅笔/快速选区叠加层
        if not pred:
            if pencil is not None and pencil.use_pencil:
                pencil.draw_overlay(painter, instances, transform, colors)
            if fast_sel is not None and fast_sel.is_active:
                fast_sel.draw_overlay(painter, instances, transform, colors)

    def _draw_polygons(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
        pred: bool = False,
    ) -> None:
        """绘制多边形（填充 + 边线 + 标签）。

        对每个 Segment：
        - 少于 3 个顶点时绘制为点集
        - 3 个及以上顶点时绘制为填充多边形
        - 可选显示类别标签和面积

        Args:
            painter: Qt 绘制器。
            instances: 标注实例。
            transform: 坐标变换器。
            colors: 颜色表。
            pred: True 表示预测模式（红色）。
        """
        if instances.segments is None:
            return
        red = QColor(Qt.GlobalColor.red)
        red.setAlpha(150)
        green = QColor(Qt.GlobalColor.green)
        n = len(instances.segments)
        areas = instances.segments_area(transform.pix_width, transform.pix_height) if self.show_area else []
        brush = QBrush(Qt.BrushStyle.SolidPattern)
        qcolors = self._qcolors  # 本地引用，略快
        for i in range(n):
            seg = instances.segments[i]
            c = seg.cls if seg.cls >= 0 else 0
            pts = seg.points
            color = QColor(qcolors[int(c)])  # copy 构造（需 setAlpha，不能共享原对象）
            color.setAlpha(100)
            brush.setColor(color if not pred else red)
            painter.setBrush(brush)
            qpoly = QPolygonF([QPointF(p[0], p[1]) for p in pts])
            if len(pts) < 3:
                # 顶点不足 —— 绘制为独立点
                painter.setPen(QPen(green if not pred else red, 1, Qt.PenStyle.SolidLine))
                painter.drawPoints(qpoly)
                continue
            painter.setPen(QPen(green if not pred else red, 1, Qt.PenStyle.SolidLine))
            painter.drawPolygon(qpoly, Qt.FillRule.WindingFill)
            # 绘制顶点
            pt_color = QColor(qcolors[int(c)])
            pt_color.setAlpha(200)
            painter.setPen(QPen(pt_color.darker(120), 1))
            painter.setBrush(pt_color)
            for j in range(len(pts)):
                painter.drawEllipse(QPointF(pts[j, 0], pts[j, 1]), 3, 3)
            # 类别标签 + 面积
            if self.show_area or self.show_cls:
                lu, rd = get_segment_diagnol_point(pts)
                cls_text = f"{instances.class_name(seg.cls)}  " if self.show_cls else ""
                area_text = f"{areas[i]:3.2f}px" if self.show_area else ""
                mes = cls_text + area_text
                pt = QPointF(rd[0], rd[1]) if pred else QPointF(lu[0], lu[1])
                if pred and seg.conf > 0:
                    mes += f" {seg.conf:3.2f}"
                draw_text_with_background(painter, pt, mes, 12,
                    Qt.GlobalColor.white if pred else Qt.GlobalColor.green)

    # ═══════════════════════════════════════════════════════
    # 命中检测
    # ═══════════════════════════════════════════════════════

    def hit_test(
        self,
        instance: AnnotationInstances,
        pos: tuple[float, float],
        transform: CoordinateTransform,
    ) -> tuple[int, int, Qt.CursorShape]:
        """多边形命中检测。

        铅笔模式下不进行命中检测（返回 CrossCursor）。
        钢笔模式下检测顺序：多边形边 → 顶点。

        Args:
            instance: 当前实例（屏幕坐标）。
            pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            (anchor_a, anchor_b, cursor_shape) —— 命中边时返回
            (i, i+1, PointingHandCursor)，命中顶点时返回
            (i, i, SizeAllCursor)；未命中返回 (-1, -1, CrossCursor)。
        """
        # 铅笔模式下不检测命中
        pencil = self.get_plugin("pencil")
        if pencil is not None and pencil.use_pencil:
            return -1, -1, Qt.CursorShape.CrossCursor
        if instance.segments is None or len(instance.segments) == 0:
            return -1, -1, Qt.CursorShape.CrossCursor
        seg = instance.segments[0]
        polygon = points2qpolygon(seg.points)
        # 固定 2px 命中半径：悬停时精确到像素级，避免缩放时半径过大误触邻点
        r = 4
        qpos = QPoint(int(pos[0]), int(pos[1]))
        for i in range(polygon.count()):
            p = polygon[i]
            ni = i + 1 if i < polygon.count() - 1 else 0
            # 顶点命中（优先于边命中）
            if judgePointInCircle(p, qpos, r):
                self._seg_a1 = self._seg_a2 = i
                return i, i, Qt.CursorShape.SizeAllCursor
            # 边命中
            if judgePointUpLine(p, polygon[ni], qpos, r):
                self._seg_a1, self._seg_a2 = i, ni
                return i, ni, Qt.CursorShape.PointingHandCursor
        return -1, -1, Qt.CursorShape.CrossCursor

    # ═══════════════════════════════════════════════════════
    # 事件处理
    # ═══════════════════════════════════════════════════════

    def on_key_press(
        self, event: QKeyEvent, transform: CoordinateTransform,
    ) -> bool:
        """键盘按下事件。

        钢笔模式下：
        - Esc / Delete：取消并删除当前多边形
        - Backspace / Ctrl+Z：撤回一个顶点

        Args:
            event: 键盘事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_key_press(event, transform):
            return False
        pencil = self.get_plugin("pencil")
        if (pencil is None or pencil.use_pen) and self._drawing:
            key = event.key()
            if key in (Qt.Key.Key_Escape, Qt.Key.Key_Delete):
                # 取消并删除整个多边形
                self.finish_draw()
                idx = self.active_index
                inst = self.true_instances
                if inst is not None and inst.segments is not None and 0 <= idx < len(inst.segments):
                    self._remove_segment(inst, idx)
                self.emit_change()
                return True
            if key == Qt.Key.Key_Backspace or (
                key == Qt.Key.Key_Z
                and event.modifiers() == Qt.KeyboardModifier.ControlModifier
            ):
                # 撤回一个顶点
                self._undo_last_point()
                self.emit_change()
                return True
        return False

    def on_mouse_press(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标按下事件。

        根据当前模式分发：
        - 快速选区模式：委托 FastSelectMixin
        - 铅笔模式：委托 PencilMixin
        - 钢笔模式（drawing）：添加多边形顶点
        - 钢笔模式（边命中 + 已选中）：在多边形边上插入顶点

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_press(event, transform):
            return False
        # 绘制中右键 → 完成绘制，禁止后续弹出右键菜单
        if self._drawing and event.button() == Qt.MouseButton.RightButton:
            self.finish_draw()
            self._suppress_context_menu = True
            self.emit_change()
            return True
        # 快速选区 / 铅笔模式 —— 委托 Plugin
        fast_sel = self.get_plugin("fast_select")
        pencil = self.get_plugin("pencil")
        if fast_sel is not None and fast_sel.is_active:
            return fast_sel.on_mouse_press(event, transform)
        if pencil is not None and pencil.use_pencil and self.mode == AnnotationMode.EDIT:
            return pencil.on_mouse_press(event, transform)
        if event.button() != Qt.MouseButton.LeftButton or self.mode == AnnotationMode.DISABLED:
            return False
        inst = self.true_instances
        px, py = transform.point_screen2pix(event.x(), event.y())
        point = np.array([px, py], dtype=np.float32)

        # CREATE 模式（钢笔）：左键点击自动创建新多边形并开始绘制
        if (pencil is None or pencil.use_pen) and self.mode == AnnotationMode.CREATE and not self._drawing:
            seg = Segment(np.empty((0, 2), dtype=np.float32), cls=self.cls)
            inst.add_instance(seg)  # 自动同步 bboxes
            self.begin_draw(len(inst.segments) - 1)
            # 直接在此次点击中添加第一个顶点
            inst.segments[self.active_index].add_point(float(point[0]), float(point[1]))
            inst.getBoundingRect()  # 顶点更新后重新计算 bboxes
            self._committed_count = 1  # 首个顶点即为已提交顶点
            self._last_commit_time = time.perf_counter()
            self.emit_change()
            return True

        if inst.segments is None:
            return False

        if self._drawing:
            # 绘制模式：提交浮点顶点；双击则完成绘制
            idx = self.active_index
            if 0 <= idx < len(inst.segments):
                now = time.perf_counter()
                if now - self._last_commit_time < 0.2:
                    # 双击左键 → 完成绘制（与右键一致）
                    self.finish_draw()
                    self.emit_change()
                    return True
                # 单击 → 提交浮点
                self._committed_count = len(inst.segments[idx].points)
                self._last_commit_time = now
                self.emit_change()
                return True
        # 编辑模式：在边上插入顶点
        if self._seg_a1 != self._seg_a2 and self.active_index >= 0:
            idx = self.active_index
            if idx < len(inst.segments):
                seg = inst.segments[idx]
                seg.insert_point(self._seg_a2, px, py)
                self.emit_change()
                return True
        return False

    def on_mouse_move(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标移动事件。

        根据当前模式分发：
        - 快速选区模式：委托 FastSelectMixin
        - 铅笔模式：委托 PencilMixin
        - 钢笔绘制模式：实时更新最后一个顶点的位置
        - 钢笔编辑模式：拖拽已有顶点

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_move(event, transform):
            return False
        # 快速选区 / 铅笔模式 —— 委托 Plugin
        fast_sel = self.get_plugin("fast_select")
        pencil = self.get_plugin("pencil")
        if fast_sel is not None and fast_sel.is_active:
            return fast_sel.on_mouse_move(event, transform)
        if pencil is not None and pencil.use_pencil and self.mode == AnnotationMode.EDIT:
            return pencil.on_mouse_move(event, transform)
        inst = self.true_instances
        if inst.segments is None:
            return False
        # 钢笔绘制模式：鼠标移动时追踪浮点顶点（含按住左键拖拽）
        if self._drawing:
            idx = self.active_index
            if 0 <= idx < len(inst.segments):
                px, py = transform.point_screen2pix(event.x(), event.y())
                n = len(inst.segments[idx].points)
                seg = inst.segments[idx]
                if n > self._committed_count:
                    # 浮点顶点已存在 —— 移动它
                    seg.change_point(-1, px, py)
                else:
                    # 尚无浮点顶点 —— 以鼠标位置创建浮点顶点
                    seg.add_point(px, py)
                self.emit_change()
                return True
        # 钢笔编辑模式：拖拽顶点（不含 Ctrl 修饰键）
        if (self.mode == AnnotationMode.EDIT
                and event.buttons() == Qt.MouseButton.LeftButton
                and event.modifiers() != Qt.KeyboardModifier.ControlModifier
                and self.active_index >= 0 and self._seg_a1 == self._seg_a2 >= 0):
            idx = self.active_index
            if idx < len(inst.segments) and self._seg_a1 < len(inst.segments[idx].points):
                px, py = transform.point_screen2pix(event.x(), event.y())
                inst.segments[idx].change_point(self._seg_a1, px, py)
                self.emit_change()
                return True
        return False

    def on_mouse_release(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标释放事件。

        根据当前模式分发到对应的 Mixin 处理。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_release(event, transform):
            return False
        fast_sel = self.get_plugin("fast_select")
        pencil = self.get_plugin("pencil")
        if fast_sel is not None and fast_sel.is_active:
            return fast_sel.on_mouse_release(event, transform)
        if pencil is not None and pencil.use_pencil and self.mode == AnnotationMode.EDIT:
            return pencil.on_mouse_release(event, transform)
        return False

    # ═══════════════════════════════════════════════════════
    # 右键菜单
    # ═══════════════════════════════════════════════════════

    def _build_task_menu(self, menu: QMenu) -> None:
        """构建任务专属右键菜单。

        当命中顶点时：显示"删除点"
        始终显示："删除标签"

        Args:
            menu: 父菜单，子菜单项将添加到此。
        """
        inst = self.true_instances
        if inst.segments is None or self.active_index < 0:
            return
        # 命中顶点 —— 删除该顶点
        if self._seg_a1 == self._seg_a2 >= 0:
            del_pt = QAction(text="删除点", parent=menu)

            def _del_pt() -> None:
                """删除当前命中的顶点。"""
                idx = self.active_index
                if 0 <= idx < len(inst.segments):
                    seg = inst.segments[idx]
                    if self._seg_a1 < len(seg.points):
                        # 删除顶点
                        seg.delete_point(self._seg_a1)
                        if len(seg.points) < 3:
                            self._remove_segment(inst, idx)
                        self._cleanup(inst)

            del_pt.triggered.connect(_del_pt)
            menu.addAction(del_pt)
        # 删除整个标签
        del_seg = QAction(text="删除标签", parent=menu)
        del_seg.triggered.connect(lambda: self._delete_instance(self.active_index))
        menu.addAction(del_seg)

    def _remove_segment(self, inst: AnnotationInstances, idx: int) -> None:
        """从实例中移除指定索引的多边形。

        Args:
            inst: 标注实例。
            idx: 要移除的索引。
        """
        inst.remove_instance(idx)
        self.deselect()

    def _cleanup(self, inst: AnnotationInstances) -> None:
        """清理相同顶点的多边形并更新包围盒。

        Args:
            inst: 标注实例。
        """
        inst.remove_same_point_segments()
        inst.getBoundingRect()

    # ═══════════════════════════════════════════════════════
    # 通用操作
    # ═══════════════════════════════════════════════════════

    def _delete_instance(self, index: int) -> None:
        """删除指定索引的分割多边形。

        Args:
            index: 要删除的多边形索引。
        """
        self._remove_segment(self.true_instances, index)

    def _undo_last_point(self) -> None:
        """撤回当前绘制多边形的最后一个顶点。

        优先删除最后一个已提交的固定顶点，
        其次删除浮点顶点（鼠标跟踪中的）。
        若无顶点剩余则删除整个多边形并停止绘制。
        """
        inst = self.true_instances
        if not inst or not inst.segments:
            return
        idx = self.active_index
        if not (0 <= idx < len(inst.segments)):
            return
        seg = inst.segments[idx]
        if self._committed_count > 0:
            # 删除最后一个已提交顶点
            seg.delete_point(-1)
            self._committed_count -= 1
            if self._committed_count == 0:
                # 无顶点剩余 —— 删除多边形，停止绘制
                self._remove_segment(inst, idx)
                self.finish_draw()
        elif len(seg.points) > self._committed_count:
            # 有浮点顶点 —— 删掉它
            seg.delete_point(-1)

    def cancel(self) -> None:
        """撤销最近一次钢笔绘制操作。

        移除最后一个多边形的最后一个顶点；
        若多边形剩余顶点不足 3 个，则删除整个多边形。
        """
        inst = self.true_instances
        if not inst.segments:
            return
        idx = len(inst.segments) - 1  # 最后一个多边形
        seg = inst.segments[idx]
        if len(seg.points) > 0:
            seg.delete_point(-1)  # 移除最后一个顶点
        # 顶点不足 3 个 —— 删除整个多边形
        if len(seg.points) < 3:
            inst.remove_instance(idx)
        inst.remove_same_point_segments()
        inst.getBoundingRect()
        self._committed_count = 0


    # ═══════════════════════════════════════════════════════
    # 快速选区回调
    # ═══════════════════════════════════════════════════════

    def _on_fast_select_commit(self, segs: Segments) -> None:
        """快速选择提交：将选区多边形列表写入 true_instances。

        Args:
            segs: FastSelectPlugin 提交的 Segments。
        """
        inst = self.true_instances
        for seg in segs.segments:
            if seg.points is None or len(seg.points) == 0:
                continue
            seg.cls = self.cls
            inst.add_instance(seg)
        self.emit_change()

    # ═══════════════════════════════════════════════════════
    # 铅笔掩膜回调
    # ═══════════════════════════════════════════════════════

    def _on_mask_init(self) -> tuple | None:
        """PencilPlugin 回调：获取当前标注数据用于掩膜初始化。

        Returns:
            (instances, colors, img_shape) 三元组，数据无效时返回 None。
        """
        if self.img is None or self.true_instances is None:
            return None
        return self.true_instances, self.colors, self.img.shape

    def _on_mask_sync(self, seg_list: list, cls_list: list) -> None:
        """PencilPlugin 回调：掩膜转多边形后写回 true_instances。

        Args:
            seg_list: 多边形顶点列表 [(N, 2), ...]。
            cls_list: 每个多边形对应的类别 ID 列表。
        """
        segments = [Segment(pts, cls=c) for pts, c in zip(seg_list, cls_list)]
        self.true_instances.segments = Segments(segments) if segments else None
        self.true_instances.getBoundingRect()
        self.emit_change()
