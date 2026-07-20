"""ObbTool —— 定向框（Oriented Bounding Box）标注工具。

通过三个控制点定义带旋转角度的矩形框：
先确定边 0→1，再通过边 1→2 的方向确定矩形的宽高和旋转角度。
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QObject, Qt, QPoint
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QMouseEvent, QKeyEvent, QAction
from PySide6.QtWidgets import QMenu

from openly.share.datamodel.LYOBB import OBB, OBBS
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.geometry import judgePointInCircle, LineTool, P2P_rot_angle
from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.ui.widgets.canvas.transform import CoordinateTransform

# ═══════════════════════════════════════════════════════
# 模块常量 —— 锚点索引
# ═══════════════════════════════════════════════════════

CORNER_0, CORNER_1, CORNER_2, CORNER_3 = 0, 1, 2, 3
CTR_POINT, ROT_POINT = 4, 5


class ObbTool(AnnotationTool):
    """定向框标注 Tool。

    通过三个鼠标点击定义旋转矩形：
    1. CORNER_0 → CORNER_1：定义第一条边
    2. CORNER_1 → 鼠标位置：计算 CORNER_2、CORNER_3（自动完成矩形）

    编辑模式支持：
    - 拖拽四角：保持相邻边方向，缩放矩形
    - 拖拽中心：平移整个矩形
    - 拖拽旋转点：绕中心旋转

    锚点:
        _hit_part (int): 命中部位索引。
            CORNER_0 ~ CORNER_3 = 四角
            CTR_POINT = 中心
            ROT_POINT = 旋转点

    属性:
        task (str): 任务类型，固定为 ``"obb"``。
        _hit_part (int): 当前命中的锚点部位（-1 = 无效）。
    """

    task: str = "obb"

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化定向框工具。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._hit_part: int = -1  # 命中部位: CORNER_0~3 / CTR_POINT / ROT_POINT

    # ═══════════════════════════════════════════════════════
    # 状态方法（覆写基类）
    # ═══════════════════════════════════════════════════════

    def begin_draw(self, index: int) -> None:
        """开始绘制新定向框。

        将命中部位重置为 CORNER_0，进入三步绘制流程。

        Args:
            index: 新实例将写入的索引位置。
        """
        super().begin_draw(index)
        self._hit_part = CORNER_0

    def deselect(self) -> None:
        """取消选中并重置命中部位。"""
        super().deselect()
        self._hit_part = -1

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
        """绘制定向框（填充多边形 + 四角 + 中心 + 旋转点）。

        绘制顺序：
        1. 填充多边形
        2. 四个角点
        3. 中心点（对角线交点）
        4. 旋转点（边 2-3 中点，用于旋转变换的锚点）

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（已转换到屏幕坐标）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
            pred: True 表示绘制预测结果（红色）。
        """
        if instances.obbs is None:
            return
        red = QColor(Qt.GlobalColor.red)
        red.setAlpha(150)
        for i in range(len(instances.obbs)):
            obb = instances.obbs[i]
            c = obb.cls if obb.cls >= 0 else 0
            pts = obb.points
            poly = [QPoint(int(pts[j, 0]), int(pts[j, 1])) for j in range(4)]
            if len(poly) == 4:
                color = QColor(colors[int(c)][0], colors[int(c)][1], colors[int(c)][2])
                painter.setPen(QPen(Qt.GlobalColor.green if not pred else red, 2, Qt.PenStyle.SolidLine))
                painter.setBrush(QBrush(color if not pred else red, Qt.BrushStyle.SolidPattern))
                painter.drawPolygon(poly, Qt.FillRule.WindingFill)
                # 中心点和旋转点追加到 poly 末尾，随后统一绘制
                ctr, rot = self._obb_center(pts), self._obb_rotate_point(pts)
                poly.append(QPoint(int(ctr[0]), int(ctr[1])))
                poly.append(QPoint(int(rot[0]), int(rot[1])))
            painter.setPen(QPen(Qt.GlobalColor.green if not pred else red, 10, Qt.PenStyle.SolidLine))
            painter.drawPoints(poly)

    # ── 几何辅助 ──────────────────────────────────────────

    def _obb_center(
        self, pts: np.ndarray,
    ):
        """计算定向框中心点（对角线 0-2 与 1-3 的交点）。

        Args:
            pts: (4, 2) 形状的四角坐标数组。

        Returns:
            (x, y) 中心点坐标。
        """
        return LineTool(pts[0, 0], pts[0, 1], pts[2, 0], pts[2, 1]).insertLineAndLine(
            LineTool(pts[1, 0], pts[1, 1], pts[3, 0], pts[3, 1]))

    def _obb_rotate_point(
        self, pts: np.ndarray,
    ) -> tuple[float, float]:
        """计算旋转操作点（边 2-3 的中点）。

        该点在编辑模式下用于拖拽旋转变换。

        Args:
            pts: (4, 2) 形状的四角坐标数组。

        Returns:
            (x, y) 旋转点坐标。
        """
        return ((pts[2, 0] + pts[3, 0]) / 2, (pts[2, 1] + pts[3, 1]) / 2)

    # ═══════════════════════════════════════════════════════
    # 命中检测
    # ═══════════════════════════════════════════════════════

    def hit_test(
        self,
        instance: AnnotationInstances,
        pos: tuple[float, float],
        transform: CoordinateTransform,
    ) -> tuple[int, int, Qt.CursorShape]:
        """定向框命中检测。

        检测顺序：旋转点 → 中心点 → 四角。
        优先级从高到低，确保小控制点能被优先检测。

        Args:
            instance: 当前实例（屏幕坐标）。
            pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            (anchor_a, anchor_b, cursor_shape) —— 命中旋转点返回
            (ROT_POINT, ROT_POINT, WaitCursor)，命中中心返回
            (CTR_POINT, CTR_POINT, SizeAllCursor)，命中角点返回
            (i, i, SizeAllCursor)；未命中返回 (-1, -1, CrossCursor)。
        """
        if instance.obbs is None or len(instance.obbs) == 0:
            return -1, -1, Qt.CursorShape.CrossCursor
        obb = instance.obbs[0]
        pts = obb.points
        r = min(transform.viewport.width(), transform.viewport.height()) / 15
        qpos = QPoint(int(pos[0]), int(pos[1]))
        # 旋转点优先级最高
        rot = self._obb_rotate_point(pts)
        if judgePointInCircle(QPoint(int(rot[0]), int(rot[1])), qpos, r):
            self._hit_part = ROT_POINT
            return ROT_POINT, ROT_POINT, Qt.CursorShape.WaitCursor
        # 中心点
        ctr = self._obb_center(pts)
        if judgePointInCircle(QPoint(int(ctr[0]), int(ctr[1])), qpos, r):
            self._hit_part = CTR_POINT
            return CTR_POINT, CTR_POINT, Qt.CursorShape.SizeAllCursor
        # 四角
        for j in range(4):
            if judgePointInCircle(QPoint(int(pts[j, 0]), int(pts[j, 1])), qpos, r):
                self._hit_part = j
                return j, j, Qt.CursorShape.SizeAllCursor
        return -1, -1, Qt.CursorShape.CrossCursor

    # ═══════════════════════════════════════════════════════
    # 事件处理
    # ═══════════════════════════════════════════════════════

    def on_key_press(
        self, event: QKeyEvent, transform: CoordinateTransform,
    ) -> bool:
        """键盘按下事件。

        Enter 键：创建新的零初始化定向框并开始三步绘制流程。

        Args:
            event: 键盘事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_key_press(event, transform):
            return False
        if event.text() != "\r" or self.mode != AnnotationMode.CREATE or self._drawing:
            return False
        inst = self.true_instances
        obb = OBB(np.zeros((4, 2), dtype=np.float32), cls=self.cls)
        if inst.obbs is None:
            inst.obbs = OBBS([obb])
        else:
            inst.obbs = OBBS([inst.obbs[i] for i in range(len(inst.obbs))] + [obb])
        self.begin_draw(len(inst.obbs) - 1)
        self.emit_change()
        return True

    def on_mouse_press(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标按下事件。

        绘制模式（三步流程）：
        1. 点击设置 CORNER_0 → 前进到 CORNER_1
        2. 点击设置 CORNER_1 → 前进到 CORNER_2
        3. 点击确认 CORNER_2（自动计算 CORNER_3） → 完成绘制

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_press(event, transform):
            return False
        # CREATE 模式：左键点击自动创建新定向框并开始绘制
        if self.mode == AnnotationMode.CREATE and not self._drawing:
            inst = self.true_instances
            obb = OBB(np.zeros((4, 2), dtype=np.float32), cls=self.cls)
            if inst.obbs is None:
                inst.obbs = OBBS([obb])
            else:
                inst.obbs = OBBS([inst.obbs[i] for i in range(len(inst.obbs))] + [obb])
            self.begin_draw(len(inst.obbs) - 1)
            self.emit_change()

        if event.button() != Qt.MouseButton.LeftButton or not self._drawing:
            return False
        inst = self.true_instances
        if inst.obbs is None:
            return False
        idx = self.active_index
        if idx < 0 or idx >= len(inst.obbs):
            return False
        px, py = transform.point_screen2pix(event.x(), event.y())
        obb = inst.obbs[idx]
        # 三步绘制流程
        if self._hit_part == CORNER_0:
            # 第 1 步：设置角点 0，前进到角点 1
            obb.points[0] = [px, py]
            self._hit_part = CORNER_1
        elif self._hit_part == CORNER_1:
            # 第 2 步：设置角点 1，自动计算角点 2、3，前进到角点 2
            self._hit_part = CORNER_2
            self._calc_23(obb, event, transform)
        elif self._hit_part == CORNER_2:
            # 第 3 步：确认完成
            self.finish_draw()
        self.emit_change()
        return True

    def _calc_23(
        self, obb: OBB, event: QMouseEvent, transform: CoordinateTransform,
    ) -> None:
        """根据边 0-1 和鼠标位置计算角点 2 和角点 3。

        边 0-1 确定矩形方向，边 1-2 确定矩形宽度，
        通过垂直关系自动计算完整的四个角点。

        Args:
            obb: 当前定向框。
            event: 鼠标事件（确定边 1-2 的方向）。
            transform: 坐标变换器。
        """
        l01 = LineTool(obb.points[0, 0], obb.points[0, 1], obb.points[1, 0], obb.points[1, 1])
        px, py = transform.point_screen2pix(event.x(), event.y())
        l23 = LineTool(px, py, l01.k)  # 平行于边 0-1 的线
        l12 = LineTool(obb.points[1, 0], obb.points[1, 1], -1 / l01.k)  # 垂直于边 0-1
        l30 = LineTool(obb.points[0, 0], obb.points[0, 1], -1 / l01.k)  # 垂直于边 0-1
        obb.points[2] = [*l23.insertLineAndLine(l12)]
        obb.points[3] = [*l23.insertLineAndLine(l30)]

    def on_mouse_move(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标移动事件。

        绘制模式：实时更新当前步骤的角点位置。
        编辑模式（已选中 + 非绘制 + 左键拖拽）：
        - 角点拖拽：调用 _mv_corner（保持相邻边方向缩放）
        - 中心拖拽：平移整个定向框
        - 旋转点拖拽：绕中心旋转

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_move(event, transform):
            return False
        inst = self.true_instances
        if inst.obbs is None:
            return False
        # 绘制模式：实时更新当前角点
        if self._drawing:
            idx = self.active_index
            if idx < 0 or idx >= len(inst.obbs):
                return False
            obb = inst.obbs[idx]
            if self._hit_part in (CORNER_0, CORNER_1):
                px, py = transform.point_screen2pix(event.x(), event.y())
                obb.points[self._hit_part] = [px, py]
            elif self._hit_part == CORNER_2:
                self._calc_23(obb, event, transform)
            self.emit_change()
            return True
        # 编辑模式：拖拽已有定向框（不含 Ctrl 修饰键）
        if (self.mode == AnnotationMode.EDIT
                and event.buttons() == Qt.MouseButton.LeftButton
                and event.modifiers() != Qt.KeyboardModifier.ControlModifier
                and self.active_index >= 0):
            idx = self.active_index
            if idx >= len(inst.obbs):
                return False
            obb = inst.obbs[idx]
            if self._hit_part in (0, 1, 2, 3):
                self._mv_corner(obb, self._hit_part, event, transform)
            elif self._hit_part == CTR_POINT:
                # 平移：以角点 0 为参考计算偏移量
                px, py = transform.point_screen2pix(event.x(), event.y())
                obb.points[:, 0] += px - obb.points[0, 0]
                obb.points[:, 1] += py - obb.points[0, 1]
            elif self._hit_part == ROT_POINT:
                self._rotate(obb, event, transform)
            self.emit_change()
            return True
        return False

    def _mv_corner(
        self, obb: OBB, ci: int,
        event: QMouseEvent, transform: CoordinateTransform,
    ) -> None:
        """移动角点 ci，保持相邻边的方向不变。

        通过保持与相邻边平行/垂直的关系，
        仅缩放与 ci 相关的两条边。

        Args:
            obb: 当前定向框。
            ci: 被拖拽的角点索引 (0-3)。
            event: 鼠标移动事件。
            transform: 坐标变换器。
        """
        px, py = transform.point_screen2pix(event.x(), event.y())
        pts = obb.points
        # 构建四条边的直线方程
        lines = [LineTool(pts[i, 0], pts[i, 1], pts[(i + 1) % 4, 0], pts[(i + 1) % 4, 1]) for i in range(4)]
        # 受影响的边索引
        li = 3 if ci == 0 else ci - 1  # 前一条边
        ni = 0 if ci == 3 else ci + 1  # 后一条边
        # 新的平行线
        ll = LineTool(px, py, lines[ci - 1].k)
        ln = LineTool(px, py, lines[ci].k)
        # 计算新位置
        pts[li] = np.array(ll.insertLineAndLine(lines[ci - 2]), dtype=np.float32)
        pts[ni] = np.array(ln.insertLineAndLine(lines[ni]), dtype=np.float32)
        pts[ci] = np.array([px, py], dtype=np.float32)

    def _rotate(
        self, obb: OBB, event: QMouseEvent, transform: CoordinateTransform,
    ) -> None:
        """绕中心点旋转定向框。

        根据鼠标位置相对于旋转点的角度差计算旋转量，
        将四个角点统一绕中心旋转。

        Args:
            obb: 当前定向框。
            event: 鼠标移动事件。
            transform: 坐标变换器。
        """
        pts = obb.points
        px, py = transform.point_screen2pix(event.x(), event.y())
        ctr = np.array(self._obb_center(pts))
        rot = np.array(self._obb_rotate_point(pts))
        # 计算旋转角度差
        da = (
            math.atan(LineTool(px, py, ctr[0], ctr[1]).k)
            - math.atan(LineTool(rot[0], rot[1], ctr[0], ctr[1]).k)
        )
        # 绕中心旋转所有角点
        for i in range(4):
            pts[i] = [*P2P_rot_angle(pts[i, 0], pts[i, 1], ctr[0], ctr[1], da)]

    # ═══════════════════════════════════════════════════════
    # 右键菜单
    # ═══════════════════════════════════════════════════════

    def _build_task_menu(self, menu: QMenu) -> None:
        """构建任务专属右键菜单 —— 删除当前选中定向框。

        Args:
            menu: 父菜单，子菜单项将添加到此。
        """
        inst = self.true_instances
        if inst.obbs is None or self.active_index < 0:
            return
        da = QAction(text="删除标签", parent=menu)
        da.triggered.connect(lambda: self._delete_instance(self.active_index))
        menu.addAction(da)

    # ═══════════════════════════════════════════════════════
    # 通用操作
    # ═══════════════════════════════════════════════════════

    def _delete_instance(self, index: int) -> None:
        """删除指定索引的定向框。

        Args:
            index: 要删除的定向框索引。
        """
        inst = self.true_instances
        if not inst.obbs or not (0 <= index < len(inst.obbs)):
            return
        n = len(inst.obbs)
        keep = [inst.obbs[i] for i in range(n) if i != index]
        inst.obbs = OBBS(keep) if keep else None
        self.deselect()

    def cancel(self) -> None:
        """撤销最近一次添加的定向框。

        移除 true_instances.obbs 中最后一个实例；
        若移除后为空则设为 None。
        """
        inst = self.true_instances
        if inst.obbs and len(inst.obbs) > 0:
            idx = len(inst.obbs) - 1  # 最后一个定向框
            n = len(inst.obbs)
            keep = [inst.obbs[i] for i in range(n) if i != idx]
            inst.obbs = OBBS(keep) if keep else None

    def clear(self) -> None:
        """清空当前实例的所有定向框。"""
        self.true_instances.obbs = None
