"""KeypointsTransformerLabel —— 关键点标注控件。"""

import copy

import numpy as np
import torch
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from openly.ui.commons.widget_utils import getcat
from openly.ui.widgets.geometry import judgePointInCircle
from openly.ui.widgets.labels.transformer_label import QTransformerLabel


class KeypointsTransformerLabel(QTransformerLabel):
    """关键点标注 —— 每组 N 个关键点，支持可见性标记。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.task = "keypoint"

    # ── 绘制 ──────────────────────────────────────────────────

    def drawLabel(self, painter, label, pred=False):
        instance = label["instances"]
        if instance.keypoints is None:
            return
        keypoints = instance.keypoints
        cls = label["cls"]
        s = [1] * (max(cls) + 1)
        for i, (keypoint, c) in enumerate(zip(keypoints, cls)):
            points = []
            pL = (
                self.point_ind1
                if self.painting and self.index == i
                else len(keypoint)
            )
            for pi in range(pL):
                p = keypoint[pi]
                if isinstance(p, torch.Tensor):
                    p = p.tolist()
                painter.setFont(QFont("宋体", 15))
                painter.drawText(
                    QPoint(p[0] - 8, p[1] - 5),
                    f"{pi}:{int(p[2])}"
                    if self.label["ndim"] == 3
                    else f"{pi}",
                )
                points.append(QPoint(p[0], p[1]))
            color = QColor(
                self.colors[int(c)][0],
                self.colors[int(c)][1],
                self.colors[int(c)][2],
            )
            color.setHsv(
                color.hue(),
                min(color.saturation() * s[c] / 4 + 40, 250),
                color.value(),
                255,
            )
            s[c] += 1
            painter.setPen(
                QPen(
                    color if not pred else self.red,
                    10,
                    Qt.PenStyle.SolidLine,
                )
            )
            painter.drawPoints(points)

    # ── 标签编辑 ──────────────────────────────────────────────

    def addKeypoints(self, keypoints, cls):
        """添加一组关键点。"""
        cat = getcat(self.label["instances"].keypoints)
        self.label["instances"].keypoints = (
            cat((self.label["instances"].keypoints, keypoints), 0)
            if self.label["instances"].keypoints is not None
            else keypoints
        )
        self.label["cls"].append(cls)

    def setKeypoint(self, key_i, point_i, point):
        """设置指定关键点的坐标。"""
        if point_i == 5:
            return
        p = self.getPixSizePoint(point.x(), point.y())
        self.label["instances"].keypoints[key_i, point_i, 0] = p[0].item()
        self.label["instances"].keypoints[key_i, point_i, 1] = p[1].item()

    def removeKeypoints(self, key_i):
        """移除一组关键点。"""
        cat = getcat(self.label["instances"].keypoints)
        self.label["instances"].keypoints = cat(
            (
                self.label["instances"].keypoints[:key_i],
                self.label["instances"].keypoints[key_i + 1 :],
            ),
            0,
        )
        self.label["cls"].pop(key_i)

    def clearLabel(self):
        self.label["instances"].keypoints = None
        self.label["cls"] = []
        self.index = -1
        self.point_ind1 = -1
        self.point_ind2 = -1

    def cancelPaint(self):
        self.painting = False
        self.removeKeypoints(self.index)
        self._emit_label_changed()
        self.update()

    # ── 光标样式 ──────────────────────────────────────────────

    def setInstanceCursor(self, instance, pos):
        """设置光标是否落在关键点上。"""
        if instance.keypoints is None:
            return
        keypoint = instance.keypoints
        r = min(self.width(), self.height()) / 20
        for i, p in enumerate(keypoint):
            if judgePointInCircle(
                QPoint(p[0].item(), p[1].item()), pos, r
            ):
                self.point_ind1 = i
                self.point_ind2 = i
                self.setCursor(Qt.CursorShape.SizeAllCursor)
                break
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)

    # ── 事件处理 ──────────────────────────────────────────────

    def mousePressEvent(self, event: QMouseEvent):
        super().mousePressEvent(event)
        if self._should_skip_event(event):
            return
        if self.painting:
            if event.button() == Qt.MouseButton.LeftButton:
                self.point_ind1 += 1
            elif (
                event.modifiers() == Qt.Key.Key_Alt
                and event.buttons() == Qt.MouseButton.LeftButton
                and self.label["ndim"] == 3
            ):
                self.label["instances"].keypoints[
                    self.index, self.point_ind1, 2
                ] = 1
                self.point_ind1 += 1
            if self.point_ind1 == self.label["nkpt"]:
                self.painting = False
            self._emit_label_changed()

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)
        if (
            self._should_skip_event(event)
            or not self.image_rect.contains(event.pos())
        ):
            return
        if self.painting:
            self.setKeypoint(self.index, self.point_ind1, self.mouse_point)

        if self.paint and not self.painting:
            if (
                event.buttons() == Qt.MouseButton.LeftButton
                and event.modifiers() != Qt.KeyboardModifier.ControlModifier
            ):
                if self.cursor().shape() != Qt.CursorShape.CrossCursor:
                    if self.label["instances"].keypoints is not None:
                        if (
                            self.cursor().shape()
                            == Qt.CursorShape.SizeAllCursor
                        ):
                            self.setKeypoint(
                                self.index, self.point_ind1, event.pos()
                            )
                            self._emit_label_changed()
        self.update()

    def keyPressEvent(self, ev: QKeyEvent):
        super().keyPressEvent(ev)
        if self._should_skip_event(ev):
            return
        if ev.text() == "\r" and self.paint and not self.painting:
            keypoints = torch.zeros(
                (1, self.label["nkpt"], self.label["ndim"]),
                dtype=torch.float32,
            )
            self.addKeypoints(keypoints, self.cls)
            self.point_ind1 = self.point_ind2 = 0
            self.index = len(self.label["instances"].keypoints) - 1
            self.setKeypoint(self.index, self.point_ind1, self.mouse_point)
            self.painting = True

    def contextMenuEvent(self, ev: QContextMenuEvent) -> None:
        if self.painting:
            self.cancelPaint()
            return
        if self.cursor().shape() == Qt.CursorShape.SizeAllCursor:
            main_menu = QMenu(self)
            main_menu.setObjectName("right_menu")
            visible_a = QAction(text="可见", parent=main_menu)
            visible_a.setCheckable(True)
            visible_a.setChecked(
                bool(
                    self.label["instances"].keypoints[
                        self.index, self.point_ind1, 2
                    ]
                )
                if len(self.label["instances"].keypoints)
                else False
            )
            delete_seg_a = QAction(text="删除标签", parent=main_menu)
            if self.label["ndim"] == 3:
                main_menu.addAction(visible_a)
            main_menu.addAction(delete_seg_a)
            req = main_menu.exec_(self.mapToGlobal(ev.pos()))
            if req == visible_a:
                self.label["instances"].keypoints[
                    self.index, self.point_ind1, 2
                ] = int(visible_a.isChecked())
                self._emit_label_changed()
            elif req == delete_seg_a:
                self.removeKeypoints(self.index)
                self._emit_label_changed()
            self.update()
        else:
            super().contextMenuEvent(ev)
