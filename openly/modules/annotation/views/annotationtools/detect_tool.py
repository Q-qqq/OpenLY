"""DetectTool —— 目标检测（矩形框）标注工具。

通过 FastSelectMixin 混入提供快速选区（阈值/泛洪填充）能力。
将快速选区的包围盒写入 true_instances.bboxes。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QPoint
from PySide6.QtGui import QPainter, QColor, QKeyEvent, QMouseEvent, QAction
from PySide6.QtWidgets import QMenu

from openly.share import LOGGER
from openly.share.datamodel.LYBox import Box
from openly.share.datamodel.LYSegment import Segments
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.geometry import judgePointInCircle, judgePointUpLine
from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.modules.annotation.views.annotationtools.plugins.levels_plugin import LevelsPlugin
from openly.modules.annotation.views.annotationtools.plugins.fast_select_plugin import FastSelectPlugin
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.modules.annotation.contracts.draw_utils import (
    box_corners, box_center, two_points_to_box,
    draw_box, draw_corner_points, draw_class_label,
)

# ═══════════════════════════════════════════════════════
# 模块常量 —— 锚点索引
# ═══════════════════════════════════════════════════════

CORNER_LU, CORNER_RU, CORNER_LD, CORNER_RD = 0, 1, 2, 3
CENTER = 4


class DetectTool(AnnotationTool):
    """目标检测标注 Tool —— 矩形框 + 快速选区。

    插件:
        LevelsPlugin: 色阶增强覆盖层
        FastSelectPlugin: 快速选区（阈值/泛洪填充）→ bbox

    锚点常量:
        CORNER_LU/RU/LD/RD —— 四角
        CENTER —— 中心

    属性:
        task (str): 任务类型，固定为 ``"detect"``。
        _drag_anchor (tuple[float, float]): 拖拽起始锚点坐标（屏幕坐标）。
        _corner_a (int): 命中的锚点 A 索引。
        _corner_b (int): 命中的锚点 B 索引。
    """

    task: str = "detect"
    plugins = [LevelsPlugin, FastSelectPlugin]

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化检测工具。

        父类自动创建 Levels + FastSelect 插件，
        设置拖拽锚点与角点状态并连接快速选区回调。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._drag_anchor: tuple[float, float] = (0, 0)
        self._corner_a: int = -1
        self._corner_b: int = -1
        # 快速选择提交信号
        fast_sel = self.get_plugin("fast_select")
        if fast_sel is not None:
            fast_sel.commit_requested.connect(self._on_fast_select_commit)

    # ═══════════════════════════════════════════════════════
    # 状态方法（覆写基类）
    # ═══════════════════════════════════════════════════════

    def begin_draw(self, index: int) -> None:
        """开始绘制新矩形框。

        重置角点锚点到 CORNER_LU，进入绘制模式。

        Args:
            index: 新实例将写入的索引位置。
        """
        super().begin_draw(index)
        self._corner_a = self._corner_b = 0  # 新框从左上角开始

    def deselect(self) -> None:
        """取消选中并重置角点锚点。"""
        super().deselect()
        self._corner_a = self._corner_b = -1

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
        """绘制检测框（矩形框 + 角点 + 类别标签）。

        非预测模式下还绘制快速选区叠加层（当 fast_create 激活时）。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（已转换到屏幕坐标）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
            pred: True 表示绘制预测结果（红色）。
        """
        if instances.bboxes is None:
            return
        red = QColor(Qt.GlobalColor.red)
        red.setAlpha(150)
        green = QColor(Qt.GlobalColor.green)
        for i in range(len(instances.bboxes)):
            box = instances.bboxes[i]
            c = box.cls if box.cls >= 0 else 0
            color = self._qcolors[c] if c < len(self._qcolors) else QColor(0, 255, 0)
            pen_color = red if pred else color
            draw_box(painter, box, pen_color)
            draw_corner_points(painter, box, green if not pred else red)
            if not pred:
                draw_class_label(painter, box, instances.class_name(box.cls))
            elif box.conf > 0:
                draw_class_label(painter, box,
                    f"{instances.class_name(box.cls)} {box.conf:3.2f}",
                    color=Qt.GlobalColor.white)
        # 非预测模式：绘制快速选区叠加层
        if not pred:
            fast_sel = self.get_plugin("fast_select")
            if fast_sel is not None and fast_sel.is_active:
                fast_sel.draw_overlay(painter, instances, transform, colors)

    # ═══════════════════════════════════════════════════════
    # 命中检测
    # ═══════════════════════════════════════════════════════

    def hit_test(
        self,
        instance: AnnotationInstances,
        pos: tuple[float, float],
        transform: CoordinateTransform,
    ) -> tuple[int, int, Qt.CursorShape]:
        """矩形框命中检测。

        检测顺序：上边 → 下边 → 左边 → 右边 → 四角 → 中心。
        返回命中的锚点索引和对应的光标形状。

        Args:
            instance: 当前实例（屏幕坐标）。
            pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            (anchor_a, anchor_b, cursor_shape) —— 命中时返回
            对应的角点锚点和光标形状；未命中返回 (-1, -1, CrossCursor)。
        """
        if instance.bboxes is None or len(instance.bboxes) == 0:
            return -1, -1, Qt.CursorShape.CrossCursor
        box = instance.bboxes[0]
        r = min(transform.viewport.width(), transform.viewport.height()) / 40
        qpos = QPoint(int(pos[0]), int(pos[1]))
        lu, ru, ld, rd = box_corners(box)
        center = box_center(box)

        def _on_hit(a1: int, a2: int, cur: Qt.CursorShape) -> tuple[int, int, Qt.CursorShape]:
            """更新内部角点状态并返回命中结果。"""
            self._corner_a, self._corner_b = a1, a2
            return a1, a2, cur

        # 四边命中（水平/垂直边 —— 调整高度/宽度）
        if judgePointUpLine(lu, ru, qpos, r):
            return _on_hit(CORNER_LU, CORNER_RU, Qt.CursorShape.SizeVerCursor)
        if judgePointUpLine(ld, rd, qpos, r):
            return _on_hit(CORNER_LD, CORNER_RD, Qt.CursorShape.SizeVerCursor)
        if judgePointUpLine(lu, ld, qpos, r):
            return _on_hit(CORNER_LU, CORNER_LD, Qt.CursorShape.SizeHorCursor)
        if judgePointUpLine(ru, rd, qpos, r):
            return _on_hit(CORNER_RU, CORNER_RD, Qt.CursorShape.SizeHorCursor)
        # 四角命中
        if judgePointInCircle(lu, qpos, r):
            return _on_hit(CORNER_LU, CORNER_LU, Qt.CursorShape.SizeFDiagCursor)
        if judgePointInCircle(rd, qpos, r):
            return _on_hit(CORNER_RD, CORNER_RD, Qt.CursorShape.SizeFDiagCursor)
        if judgePointInCircle(ru, qpos, r):
            return _on_hit(CORNER_RU, CORNER_RU, Qt.CursorShape.SizeBDiagCursor)
        if judgePointInCircle(ld, qpos, r):
            return _on_hit(CORNER_LD, CORNER_LD, Qt.CursorShape.SizeBDiagCursor)
        # 中心命中
        if judgePointInCircle(center, qpos, r):
            return _on_hit(CENTER, CENTER, Qt.CursorShape.SizeAllCursor)
        return -1, -1, Qt.CursorShape.CrossCursor

    # ── 辅助：根据角点计算拖拽锚点 ──────────────────────────

    def _get_anchor_point(self, box: Box) -> tuple[float, float]:
        """根据命中的角点计算对角的锚点坐标。

        用于在拖拽开始时记录不动点（锚点），拖拽过程中以此为基础
        调整矩形框。

        Args:
            box: 当前矩形框（屏幕坐标）。

        Returns:
            锚点坐标 (x, y)。
        """
        a1, a2 = self._corner_a, self._corner_b
        if a1 == a2 == CORNER_LU:
            return (box.x2, box.y2)
        elif a1 == a2 == CORNER_RU:
            return (box.x1, box.y2)
        elif a1 == a2 == CORNER_LD:
            return (box.x2, box.y1)
        elif a1 == a2 == CORNER_RD:
            return (box.x1, box.y1)
        elif a1 == CORNER_LU and a2 == CORNER_RU:
            return (box.x1, box.y2)
        elif a1 == CORNER_LD and a2 == CORNER_RD:
            return (box.x1, box.y1)
        elif a1 == CORNER_LU and a2 == CORNER_LD:
            return (box.x2, box.y1)
        elif a1 == CORNER_RU and a2 == CORNER_RD:
            return (box.x1, box.y1)
        return (0, 0)

    # ═══════════════════════════════════════════════════════
    # 事件处理
    # ═══════════════════════════════════════════════════════

    def on_key_press(
        self, event: QKeyEvent, transform: CoordinateTransform,
    ) -> bool:
        """键盘按下事件。

        Esc / Delete：取消当前绘制中的矩形框。

        Args:
            event: 键盘事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_key_press(event, transform):
            return False
        # Esc / Delete：取消当前绘制
        if self._drawing and event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Delete):
            self._cancel_current_draw()
            self.emit_change()
            return True
        return False

    def on_mouse_press(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标按下事件。

        处理场景：
        - 快速选区模式：委托给 FastSelectMixin
        - CREATE 模式左键：未绘制时开始绘制（设置锚点），绘制中则完成绘制
        - CREATE 模式右键（绘制中）：完成绘制并抑制右键菜单
        - EDIT 模式（已选中）：记录拖拽锚点

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_press(event, transform):
            return False
        # 快速选区模式 —— 委托 Plugin 处理
        fast_sel = self.get_plugin("fast_select")
        if fast_sel is not None and fast_sel.is_active:
            return fast_sel.on_mouse_press(event, transform)
        inst = self.true_instances

        # ── CREATE 模式 ──────────────────────────────────────
        if self.mode == AnnotationMode.CREATE:
            # 左键：开始绘制 或 完成绘制
            if event.button() == Qt.MouseButton.LeftButton:
                if not self._drawing:
                    # 开始绘制 —— 在点击位置创建初始矩形框
                    bbox_len = len(inst.bboxes) if inst.bboxes else 0
                    self.begin_draw(bbox_len)
                    px, py = transform.point_screen2pix(event.x(), event.y())
                    if inst.bboxes is None or len(inst.bboxes) == self.active_index:
                        inst.add_instance(Box(px, py, px, py, cls=self.cls))
                    else:
                        inst.bboxes.setItemData(self.active_index, px, py, px, py)
                    self._drag_anchor = (px, py)
                    self.emit_change()
                    return True
                else:
                    # 绘制中 —— 点击完成绘制（面积需 > 1）
                    if inst.bboxes and self.active_index < len(inst.bboxes):
                        box = inst.bboxes[self.active_index]
                        if (box.x2 - box.x1) * (box.y2 - box.y1) > 1:
                            self.finish_draw()
                            self.emit_change()
                            return True
                    return True  # 面积过小，忽略点击但消费事件

            # 右键（绘制中）：完成绘制并抑制右键菜单
            if event.button() == Qt.MouseButton.RightButton and self._drawing:
                if inst.bboxes and self.active_index < len(inst.bboxes):
                    box = inst.bboxes[self.active_index]
                    if (box.x2 - box.x1) * (box.y2 - box.y1) > 1:
                        self._suppress_context_menu = True
                        self.finish_draw()
                        self.emit_change()
                        return True
                return True
            return False

        # ── EDIT 模式：记录拖拽锚点 ──────────────────────────
        if self.mode == AnnotationMode.EDIT and self.active_index >= 0 and inst.bboxes:
            if self.active_index < len(inst.bboxes):
                li = transform.instance_pix2screen(inst)
                if li.bboxes and self.active_index < len(li.bboxes):
                    self._drag_anchor = self._get_anchor_point(li.bboxes[self.active_index])
            return True
        return False

    def on_mouse_move(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标移动事件。

        处理三种场景：
        - 快速选区模式：委托给 FastSelectMixin
        - 绘制模式：实时更新新框位置（无需按住鼠标按键）
        - 编辑模式：拖拽已有矩形框的角点/边/中心

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_move(event, transform):
            return False
        # 快速选区模式 —— 委托 Plugin 处理
        fast_sel = self.get_plugin("fast_select")
        if fast_sel is not None and fast_sel.is_active:
            return fast_sel.on_mouse_move(event, transform)
        inst = self.true_instances
        if inst.bboxes is None:
            return False

        # 绘制模式：实时更新矩形框（无需按住鼠标，锚点 → 当前鼠标位置）
        if self._drawing and self.active_index < len(inst.bboxes):
            px, py = transform.point_screen2pix(event.x(), event.y())
            box = two_points_to_box(self._drag_anchor, (px, py))
            inst.bboxes.setItemData(self.active_index, box.x1, box.y1, box.x2, box.y2)
            self.emit_change()
            return True

        # 编辑模式：拖拽已有框（不含 Ctrl 修饰键）
        if (self.mode == AnnotationMode.EDIT
                and event.buttons() == Qt.MouseButton.LeftButton
                and event.modifiers() != Qt.KeyboardModifier.ControlModifier
                and self.active_index >= 0):
            return self._drag_existing_box(event, transform)
        return False

    def _drag_existing_box(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """拖拽已有矩形框。

        根据命中的角点类型执行不同变换：
        - 水平边 (LU,RU) / (LD,RD)：垂直平移
        - 垂直边 (LU,LD) / (RU,RD)：水平平移
        - 单个角点：缩放（移动该角点）
        - 中心：平移整个框

        变换在屏幕坐标进行，完成后转回像素坐标写入实例。

        Args:
            event: 鼠标移动事件。
            transform: 坐标变换器。

        Returns:
            True 表示执行了拖拽变换。
        """
        inst = self.true_instances
        if inst.bboxes is None:
            return False
        li = transform.instance_pix2screen(inst)
        if li.bboxes is None:
            return False
        a1, a2 = self._corner_a, self._corner_b
        ax, ay = self._drag_anchor
        ex, ey = event.x(), event.y()
        if (a1, a2) in ((CORNER_LU, CORNER_RU), (CORNER_LD, CORNER_RD)):
            li.bboxes.translateVer(self.active_index, ay, ey)
        elif (a1, a2) in ((CORNER_LU, CORNER_LD), (CORNER_RU, CORNER_RD)):
            li.bboxes.translateHor(self.active_index, ax, ex)
        elif a1 == a2 in (CORNER_LU, CORNER_RU, CORNER_LD, CORNER_RD):
            li.bboxes.translatePoint(self.active_index, ax, ay, ex, ey)
        elif a1 == a2 == CENTER:
            li.bboxes.moveBox(self.active_index, ex, ey)
        pi = transform.instance_screen2pix(li)
        if pi.bboxes and self.active_index < len(pi.bboxes):
            box = pi.bboxes[self.active_index]
            inst.bboxes.setItemData(self.active_index, box.x1, box.y1, box.x2, box.y2)
        self.emit_change()
        return True

    def on_mouse_release(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标释放事件。

        绘制完成由 on_mouse_press 中的点击处理（左键/右键确认），
        on_mouse_release 无需额外逻辑。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理（基类处理删除按钮等）。
        """
        if not super().on_mouse_release(event, transform):
            return False
        # 快速选区模式 —— 委托 Plugin 处理
        fast_sel = self.get_plugin("fast_select")
        if fast_sel is not None and fast_sel.is_active:
            return fast_sel.on_mouse_release(event, transform)
        return False

    # ═══════════════════════════════════════════════════════
    # 右键菜单
    # ═══════════════════════════════════════════════════════

    def _build_task_menu(self, menu: QMenu) -> None:
        """构建任务专属右键菜单 —— 删除当前选中框。

        Args:
            menu: 父菜单，子菜单项将添加到此。
        """
        inst = self.true_instances
        if self.active_index < 0 or inst.bboxes is None:
            return
        delete_a = QAction(text="删除", parent=menu)
        menu.addAction(delete_a)
        delete_a.triggered.connect(lambda: self._delete_instance(self.active_index))

    # ═══════════════════════════════════════════════════════
    # 通用操作
    # ═══════════════════════════════════════════════════════

    def _delete_instance(self, index: int) -> None:
        """删除指定索引的矩形框。

        Args:
            index: 要删除的框索引。
        """
        inst = self.true_instances
        if not inst.bboxes or not (0 <= index < len(inst.bboxes)):
            return
        inst.remove_instance(index)
        self.deselect()

    def _cancel_current_draw(self) -> None:
        """取消当前绘制中的矩形框。

        移除 active_index 对应的进行中标注，重置绘制状态和角点锚点。
        """
        inst = self.true_instances
        if inst.bboxes and self.active_index < len(inst.bboxes):
            inst.remove_instance(self.active_index)
            LOGGER.debug(f"取消绘制框 idx={self.active_index}")
        self._drawing = False
        self._active_index = -1
        self._corner_a = self._corner_b = -1

    def cancel(self) -> None:
        """撤销最近一次绘制的矩形框。

        移除 true_instances.bboxes 中最后添加的框。
        """
        inst = self.true_instances
        if inst.bboxes and len(inst.bboxes) > 0:
            inst.remove_instance(len(inst.bboxes) - 1)


    # ── 快速选区回调 ──────────────────────────────────────

    def _on_fast_select_commit(self, segs: Segments) -> None:
        """快速选择提交：将选区包围盒写入 true_instances。

        Args:
            segs: FastSelectPlugin 提交的 Segments。
        """
        inst = self.true_instances
        for seg in segs.segments:
            if seg.points is None or len(seg.points) == 0:
                continue
            box = seg.bounding_box()
            box.cls = self.cls
            inst.add_instance(box)
        self.emit_change()
