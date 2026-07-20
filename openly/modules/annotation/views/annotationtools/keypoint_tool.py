"""KeypointTool —— 关键点标注工具。

支持多点关键点标注，每个实例可包含 nkpt 个关键点，
每个关键点可带可见性标记（ndim=3 时）。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Qt, QPoint
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QMouseEvent, QKeyEvent, QAction
from PySide6.QtWidgets import QMenu

from openly.share.datamodel.LYKeyPoint import KeyPoint, KeyPoints
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.widgets.geometry import judgePointInCircle
from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.ui.widgets.canvas.transform import CoordinateTransform


class KeypointTool(AnnotationTool):
    """关键点标注 Tool。

    支持多点关键点标注，每个实例可包含多个关键点，
    每个关键点可带可见性标记（ndim=3 时第三维为可见性）。

    锚点:
        _kp_point_idx (int): 当前正在编辑的关键点索引，-1 = 无效。
        Alt+点击在 ndim=3 模式下切换可见性。

    属性:
        task (str): 任务类型，固定为 ``"keypoint"``。
        _kp_point_idx (int): 当前关键点索引。
    """

    task: str = "keypoint"

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化关键点工具。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._kp_point_idx: int = -1  # 当前关键点索引（-1 = 无效）

    # ═══════════════════════════════════════════════════════
    # 状态方法（覆写基类）
    # ═══════════════════════════════════════════════════════

    def begin_draw(self, index: int) -> None:
        """开始绘制新关键点实例。

        将关键点索引重置为 0，进入关键点绘制模式。

        Args:
            index: 新实例将写入的索引位置。
        """
        super().begin_draw(index)
        self._kp_point_idx = 0

    def deselect(self) -> None:
        """取消选中并重置关键点索引。"""
        super().deselect()
        self._kp_point_idx = -1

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
        """绘制关键点（点 + 索引标签）。

        每个关键点按其类别着色，同一类别的连续实例使用不同饱和度区分。
        ndim=3 时标签包含可见性标记。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（已转换到屏幕坐标）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
            pred: True 表示绘制预测结果（红色）。
        """
        if instances.keypoints is None:
            return
        n = len(instances.keypoints)
        red = QColor(Qt.GlobalColor.red)
        red.setAlpha(150)
        # 每个类别的饱和度计数，用于同类别连续实例的颜色区分
        s = [1] * (max((instances.keypoints[i].cls for i in range(n)), default=0) + 1) if n else [1]

        for i in range(n):
            kp = instances.keypoints[i]
            c = kp.cls if kp.cls >= 0 else 0
            pts = kp.points
            points = []
            painter.setFont(QFont("宋体", 15))
            for pi in range(pts.shape[0]):
                px, py = pts[pi, 0], pts[pi, 1]
                vis = int(pts[pi, 2]) if pts.shape[1] >= 3 else 1
                ndim = instances.keypoints.ndim or 2
                # 标签格式：ndim=3 时显示 "索引:可见性"，否则仅显示索引
                text = f"{pi}:{vis}" if ndim == 3 else f"{pi}"
                painter.drawText(int(px - 8), int(py - 5), text)
                points.append(QPoint(int(px), int(py)))
            # 同类别连续实例使用渐增的饱和度以区分
            color = QColor(colors[c][0], colors[c][1], colors[c][2])
            color.setHsv(color.hue(), min(color.saturation() * s[c] // 4 + 40, 250), color.value(), 255)
            s[c] += 1
            painter.setPen(QPen(color if not pred else red, 10, Qt.PenStyle.SolidLine))
            painter.drawPoints(points)

    # ═══════════════════════════════════════════════════════
    # 命中检测
    # ═══════════════════════════════════════════════════════

    def hit_test(
        self,
        instance: AnnotationInstances,
        pos: tuple[float, float],
        transform: CoordinateTransform,
    ) -> tuple[int, int, Qt.CursorShape]:
        """关键点命中检测。

        遍历所有关键点实例的每个点，判断鼠标位置是否命中。

        Args:
            instance: 当前实例（屏幕坐标）。
            pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            (point_idx, point_idx, SizeAllCursor) —— 命中时返回
            关键点索引；未命中返回 (-1, -1, CrossCursor)。
        """
        if instance.keypoints is None:
            return -1, -1, Qt.CursorShape.CrossCursor
        r = min(transform.viewport.width(), transform.viewport.height()) / 20
        qpos = QPoint(int(pos[0]), int(pos[1]))
        for i in range(len(instance.keypoints)):
            kp = instance.keypoints[i]
            for j in range(len(kp)):
                if judgePointInCircle(QPoint(int(kp.points[j, 0]), int(kp.points[j, 1])), qpos, r):
                    self._kp_point_idx = j
                    return j, j, Qt.CursorShape.SizeAllCursor
        return -1, -1, Qt.CursorShape.CrossCursor

    # ═══════════════════════════════════════════════════════
    # 事件处理
    # ═══════════════════════════════════════════════════════

    def on_key_press(
        self, event: QKeyEvent, transform: CoordinateTransform,
    ) -> bool:
        """键盘按下事件。

        Enter 键：在 paint_enabled 且未绘制时创建新关键点实例并开始绘制。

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
        # 创建新的关键点实例
        nkpt = inst.keypoints.nkpt if inst.keypoints and inst.keypoints.nkpt else 1
        ndim = inst.keypoints.ndim if inst.keypoints and inst.keypoints.ndim else 2
        kp = KeyPoint(np.zeros((nkpt, ndim), dtype=np.float32), cls=self.cls)
        if inst.keypoints is None:
            inst.keypoints = KeyPoints([kp], nkpt=nkpt, ndim=ndim)
        else:
            kps = [inst.keypoints[i] for i in range(len(inst.keypoints))] + [kp]
            inst.keypoints = KeyPoints(kps, nkpt=inst.keypoints.nkpt, ndim=inst.keypoints.ndim)
        self.begin_draw(len(inst.keypoints) - 1)
        self.emit_change()
        return True

    def on_mouse_press(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标按下事件。

        绘制模式下，左键确认当前关键点位置并前进到下一个关键点。
        Alt+左键在 ndim=3 模式下切换当前关键点的可见性。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_press(event, transform):
            return False
        # CREATE 模式：左键点击自动创建新关键点实例并开始绘制
        if self.mode == AnnotationMode.CREATE and not self._drawing:
            inst = self.true_instances
            nkpt = inst.keypoints.nkpt if inst.keypoints and inst.keypoints.nkpt else 1
            ndim = inst.keypoints.ndim if inst.keypoints and inst.keypoints.ndim else 2
            kp = KeyPoint(np.zeros((nkpt, ndim), dtype=np.float32), cls=self.cls)
            if inst.keypoints is None:
                inst.keypoints = KeyPoints([kp], nkpt=nkpt, ndim=ndim)
            else:
                kps = [inst.keypoints[i] for i in range(len(inst.keypoints))] + [kp]
                inst.keypoints = KeyPoints(kps, nkpt=inst.keypoints.nkpt, ndim=inst.keypoints.ndim)
            self.begin_draw(len(inst.keypoints) - 1)
            self.emit_change()

        if event.button() != Qt.MouseButton.LeftButton or not self._drawing:
            return False
        inst = self.true_instances
        if inst.keypoints is None:
            return False
        idx = self.active_index
        if idx < 0 or idx >= len(inst.keypoints):
            return False
        kp = inst.keypoints[idx]
        # Alt+点击：切换可见性（仅 ndim=3）
        if event.modifiers() == Qt.KeyboardModifier.AltModifier and (inst.keypoints.ndim or 2) == 3:
            if self._kp_point_idx < len(kp):
                kp.points[self._kp_point_idx, 2] = 1.0
        # 前进到下一个关键点
        self._kp_point_idx += 1
        if self._kp_point_idx >= len(kp):
            self.finish_draw()  # 所有关键点已标注完成
        self.emit_change()
        return True

    def on_mouse_move(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标移动事件。

        绘制模式：实时更新当前关键点的位置。
        编辑模式（已选中 + 非绘制 + 左键拖拽）：移动已有关键点。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理。
        """
        if not super().on_mouse_move(event, transform):
            return False
        inst = self.true_instances
        if inst.keypoints is None:
            return False
        # 绘制模式：更新当前关键点位置
        if self._drawing:
            idx = self.active_index
            if 0 <= idx < len(inst.keypoints):
                kp = inst.keypoints[idx]
                if self._kp_point_idx < len(kp):
                    px, py = transform.point_screen2pix(event.x(), event.y())
                    kp.points[self._kp_point_idx, 0] = px
                    kp.points[self._kp_point_idx, 1] = py
                    self.emit_change()
                    return True
        # 编辑模式：拖拽已有关键点（不含 Ctrl 修饰键）
        if (self.mode == AnnotationMode.EDIT
                and event.buttons() == Qt.MouseButton.LeftButton
                and event.modifiers() != Qt.KeyboardModifier.ControlModifier
                and self.active_index >= 0 and self._kp_point_idx >= 0):
            idx = self.active_index
            if idx < len(inst.keypoints):
                kp = inst.keypoints[idx]
                if self._kp_point_idx < len(kp):
                    px, py = transform.point_screen2pix(event.x(), event.y())
                    kp.points[self._kp_point_idx, 0] = px
                    kp.points[self._kp_point_idx, 1] = py
                    self.emit_change()
                    return True
        return False

    # ═══════════════════════════════════════════════════════
    # 右键菜单
    # ═══════════════════════════════════════════════════════

    def _build_task_menu(self, menu: QMenu) -> None:
        """构建任务专属右键菜单。

        ndim=3 且命中有效关键点时：显示"可见"（切换可见性标记）
        始终显示："删除标签"

        Args:
            menu: 父菜单，子菜单项将添加到此。
        """
        inst = self.true_instances
        if inst.keypoints is None or self.active_index < 0:
            return
        ndim = inst.keypoints.ndim or 2
        # 可见性切换（仅 ndim=3）
        if ndim == 3 and self._kp_point_idx >= 0:
            idx = self.active_index
            if idx < len(inst.keypoints):
                kp = inst.keypoints[idx]
                if self._kp_point_idx < len(kp):
                    va = QAction(text="可见", parent=menu)
                    va.setCheckable(True)
                    va.setChecked(bool(kp.points[self._kp_point_idx, 2]))

                    def _tv() -> None:
                        """切换关键点可见性。"""
                        kp.points[self._kp_point_idx, 2] = float(va.isChecked())

                    va.triggered.connect(_tv)
                    menu.addAction(va)
        # 删除标签
        da = QAction(text="删除标签", parent=menu)
        da.triggered.connect(lambda: self._delete_instance(self.active_index))
        menu.addAction(da)

    # ═══════════════════════════════════════════════════════
    # 通用操作
    # ═══════════════════════════════════════════════════════

    def _delete_instance(self, index: int) -> None:
        """删除指定索引的关键点实例。

        Args:
            index: 要删除的关键点实例索引。
        """
        inst = self.true_instances
        if not inst.keypoints or not (0 <= index < len(inst.keypoints)):
            return
        n = len(inst.keypoints)
        keep = [inst.keypoints[i] for i in range(n) if i != index]
        inst.keypoints = KeyPoints(keep) if keep else None
        self.deselect()

    def cancel(self) -> None:
        """撤销最近一次添加的关键点实例。

        移除 true_instances.keypoints 中最后一个实例；
        若移除后为空则设为 None。
        """
        inst = self.true_instances
        if inst.keypoints and len(inst.keypoints) > 0:
            idx = len(inst.keypoints) - 1  # 最后一个关键点实例
            n = len(inst.keypoints)
            keep = [inst.keypoints[i] for i in range(n) if i != idx]
            inst.keypoints = KeyPoints(keep) if keep else None

    def clear(self) -> None:
        """清空当前实例的所有关键点。"""
        self.true_instances.keypoints = None
