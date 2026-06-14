"""ObbTransformerLabel —— 定向框（Oriented Bounding Box）标注控件。"""

import copy
import math

import numpy as np
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from openly.ui.widgets.geometry import (
    judgePointInCircle,
    LineTool,
    P2P_rot_angle,
)
from openly.ui.widgets.labels.transformer_label import QTransformerLabel


class ObbTransformerLabel(QTransformerLabel):
    """定向框标注 —— 四点旋转矩形，支持旋转、平移、角点拖拽。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.task = "obb"

    # ── 绘制 ──────────────────────────────────────────────────

    def drawLabel(self, painter, label, pred=False):
        instance = label["instances"]
        obbs = instance.segments
        cls = self.label["cls"]

        for i, (obb, c) in enumerate(zip(obbs, cls)):
            points = []
            for j in range(len(obb)):
                points.append(QPoint(obb[j, 0].item(), obb[j, 1].item()))
            if len(points) == 4:
                painter.setPen(
                    QPen(
                        Qt.GlobalColor.green if not pred else self.red,
                        2,
                        Qt.PenStyle.SolidLine,
                    )
                )
                color = QColor(
                    self.colors[int(c)][0],
                    self.colors[int(c)][1],
                    self.colors[int(c)][2],
                )
                painter.setBrush(
                    QBrush(
                        color if not pred else self.red,
                        Qt.BrushStyle.SolidPattern,
                    )
                )
                painter.drawPolygon(points, Qt.WindingFill)
                c_point = self.getObbCenter(obb, True)
                r_point = self.getObbRotate(obb, True)
                points.append(c_point)
                points.append(r_point)
            painter.setPen(
                QPen(
                    Qt.GlobalColor.green if not pred else self.red,
                    10,
                    Qt.PenStyle.SolidLine,
                )
            )
            painter.drawPoints(points)

    # ── 几何工具 ──────────────────────────────────────────────

    def getObbCenter(self, obb, qpoint=False):
        """计算定向框中心点（对角线交点）。"""
        line02 = LineTool(obb[0, 0], obb[0, 1], obb[2, 0], obb[2, 1])
        line13 = LineTool(obb[1, 0], obb[1, 1], obb[3, 0], obb[3, 1])
        c = line02.insertLineAndLine(line13)
        return c if not qpoint else QPoint(int(c[0]), int(c[1]))

    def getObbRotate(self, obb, qpoint=False):
        """获取旋转控制点（边 23 中点）。"""
        r = (
            (obb[2, 0] + obb[3, 0]) / 2,
            (obb[2, 1] + obb[3, 1]) / 2,
        )
        return r if not qpoint else QPoint(int(r[0]), int(r[1]))

    def getPoint23(self, line01, pos):
        """根据已知边 01 和光标位置计算点 2、3。"""
        line12 = LineTool(line01.x2, line01.y2, -1 / line01.k)
        line23 = LineTool(pos[0], pos[1], line01.k)
        line30 = LineTool(line01.x1, line01.y1, -1 / line01.k)
        p2 = line23.insertLineAndLine(line12)
        p3 = line23.insertLineAndLine(line30)
        return p2, p3

    # ── 标签编辑 ──────────────────────────────────────────────

    def addObb(self, obb, cls):
        self.label["instances"].segments.append(obb)
        if len(self.label["instances"].segments) != len(self.label["cls"]):
            self.label["cls"].append(cls)

    def removeObb(self, obb_i):
        self.label["instances"].segments.pop(obb_i)
        self.label["cls"].pop(obb_i)

    def setPoint(self, obb_i, point_i, point):
        self.label["instances"].segments[obb_i][point_i] = point

    def addPoint(self, obb_i, point):
        self.label["instances"].segments[obb_i] = np.concatenate(
            (self.label["instances"].segments[obb_i], point[None]), 0
        )

    def movePoint(self, obb_i, point_i, point):
        """移动角点，带动相邻两条边保持平行关系。"""
        p = self.getPixSizePoint(point.x(), point.y())
        obb = self.label["instances"].segments[obb_i]
        line01 = LineTool(obb[0, 0], obb[0, 1], obb[1, 0], obb[1, 1])
        line12 = LineTool(obb[1, 0], obb[1, 1], obb[2, 0], obb[2, 1])
        line23 = LineTool(obb[2, 0], obb[2, 1], obb[3, 0], obb[3, 1])
        line30 = LineTool(obb[3, 0], obb[3, 1], obb[0, 0], obb[0, 1])
        lines = [line01, line12, line23, line30]
        last_i = 3 if point_i == 0 else point_i - 1
        next_i = 0 if point_i == 3 else point_i + 1
        line_last = LineTool(p[0], p[1], lines[point_i - 1].k)
        line_next = LineTool(p[0], p[1], lines[point_i].k)
        last_p = np.array(
            line_last.insertLineAndLine(lines[point_i - 2]), dtype=np.float32
        )
        next_p = np.array(
            line_next.insertLineAndLine(lines[next_i]), dtype=np.float32
        )
        flag = [
            0 < pp[0] < self.pix.width() and 0 < pp[1] < self.pix.height()
            for pp in [last_p, next_p, p]
        ]
        if all(flag):
            self.label["instances"].segments[obb_i][last_i] = last_p
            self.label["instances"].segments[obb_i][next_i] = next_p
            self.label["instances"].segments[obb_i][point_i] = np.array(
                p, dtype=np.float32
            )

    def rotateObb(self, obb_i, pos):
        """绕中心旋转定向框。"""
        obb = self.label["instances"].segments[obb_i]
        p = self.getPixSizePoint(pos.x(), pos.y())
        c = self.getObbCenter(obb)
        r = self.getObbRotate(obb, False)
        line_pc = LineTool(p[0], p[1], c[0], c[1])
        line_rc = LineTool(r[0], r[1], c[0], c[1])
        d_angle = math.atan(line_pc.k) - math.atan(line_rc.k)
        p0 = np.array(
            P2P_rot_angle(obb[0, 0], obb[0, 1], c[0], c[1], d_angle),
            dtype=np.float32,
        )
        p1 = np.array(
            P2P_rot_angle(obb[1, 0], obb[1, 1], c[0], c[1], d_angle),
            dtype=np.float32,
        )
        p2 = np.array(
            P2P_rot_angle(obb[2, 0], obb[2, 1], c[0], c[1], d_angle),
            dtype=np.float32,
        )
        p3 = np.array(
            P2P_rot_angle(obb[3, 0], obb[3, 1], c[0], c[1], d_angle),
            dtype=np.float32,
        )
        flag = [
            0 < p[0] < self.pix.width() and 0 < p[1] < self.pix.height()
            for p in [p0, p1, p2, p3]
        ]
        if all(flag):
            for i, pt in enumerate([p0, p1, p2, p3]):
                self.label["instances"].segments[obb_i][i] = pt

    def setPoint23(self, obb_i, pos):
        """根据第一条边和光标位置设置点 2、3。"""
        obb = self.label["instances"].segments[obb_i]
        line01 = LineTool(obb[0, 0], obb[0, 1], obb[1, 0], obb[1, 1])
        p = self.getPixSizePoint(pos.x(), pos.y())
        p2, p3 = self.getPoint23(line01, p)
        L = len(self.label["instances"].segments[obb_i])
        flag = [
            0 < pp[0] < self.pix.width() and 0 < pp[1] < self.pix.height()
            for pp in [p2, p3]
        ]
        if all(flag):
            if L == 2:
                self.addPoint(obb_i, np.array(p2, dtype=np.float32))
                self.addPoint(obb_i, np.array(p3, dtype=np.float32))
            else:
                self.setPoint(obb_i, 2, np.array(p2, dtype=np.float32))
                self.setPoint(obb_i, 3, np.array(p3, dtype=np.float32))

    def moveObb(self, obb_i, last_pos, pos):
        """平移整个定向框。"""
        p0 = self.getPixSizePoint(last_pos.x(), last_pos.y())
        p1 = self.getPixSizePoint(pos.x(), pos.y())
        tx = p1[0] - p0[0]
        ty = p1[1] - p0[1]
        obb = self.label["instances"].segments[obb_i]
        flag = (
            all(obb[..., 0] + tx > 0)
            and all(obb[..., 0] + tx < self.pix.width())
            and all(obb[..., 1] + ty > 0)
            and all(obb[..., 1] + ty < self.pix.height())
        )
        if flag:
            self.label["instances"].segments[obb_i][..., 0] += tx
            self.label["instances"].segments[obb_i][..., 1] += ty

    def clearLabel(self):
        self.label["instances"].segments.clear()
        self.label["cls"].clear()

    def cancelPaint(self):
        if self.point_ind1 in [0, 1]:
            self.removeObb(self.index)
        self.painting = False
        self._emit_label_changed()
        self.update()

    # ── 光标样式 ──────────────────────────────────────────────

    def setInstanceCursor(self, instance, pos):
        """根据鼠标在定向框上的位置设置光标样式。"""
        obb = instance.segments[0]
        r = min(self.width(), self.height()) / 15
        r_point = self.getObbRotate(obb, True)
        c = self.getObbCenter(obb)
        c_point = QPoint(c[0], c[1])
        if judgePointInCircle(r_point, pos, r):
            self.point_ind1 = self.point_ind2 = 5
            self.setCursor(Qt.CursorShape.WaitCursor)
        elif judgePointInCircle(c_point, pos, r):
            self.point_ind1 = self.point_ind2 = 4
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            for i in range(4):
                p = QPoint(obb[i, 0].item(), obb[i, 1].item())
                if judgePointInCircle(p, pos, r):
                    self.point_ind1 = self.point_ind2 = i
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                    break
                else:
                    self.setCursor(Qt.CursorShape.CrossCursor)

    # ── 事件处理 ──────────────────────────────────────────────

    def mousePressEvent(self, event: QMouseEvent):
        super().mousePressEvent(event)
        if self.painting:
            if self.point_ind1 == self.point_ind2 == 0:
                p = self.getPixSizePoint(event.x(), event.y())
                self.addPoint(self.index, p)
                self.point_ind1 += 1
                self.point_ind2 += 1
            elif self.point_ind1 == self.point_ind2 == 1:
                self.point_ind1 += 1
                self.point_ind2 += 1
                self.setPoint23(self.index, event.pos())
            elif self.point_ind1 == self.point_ind2 == 2:
                self.painting = False

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)
        if not self.image_rect.contains(event.pos()):
            return
        if self.painting:
            if self.point_ind1 == self.point_ind2 in (0, 1):
                p = self.getPixSizePoint(event.x(), event.y())
                self.setPoint(self.index, self.point_ind1, p)
            elif self.point_ind1 == self.point_ind2 == 2:
                self.setPoint23(self.index, event.pos())
        elif (
            self.paint
            and event.buttons() == Qt.MouseButton.LeftButton
            and event.modifiers() is not Qt.MouseButton.ControlModifier
        ):
            if self.cursor().shape() == Qt.CursorShape.SizeAllCursor:
                if self.point_ind1 == self.point_ind2 in [0, 1, 2, 3]:
                    self.movePoint(
                        self.index, self.point_ind1, event.pos()
                    )
                elif self.point_ind1 == self.point_ind2 == 4:
                    self.moveObb(self.index, self.start, event.pos())
                    self.start = event.pos()
                self._emit_label_changed()
            elif self.cursor().shape() == Qt.CursorShape.WaitCursor:
                self.rotateObb(self.index, event.pos())
                self._emit_label_changed()
        self.update()

    def keyPressEvent(self, ev: QKeyEvent):
        super().keyPressEvent(ev)
        if ev.text() == "\r" and not self.painting:
            self.addObb(np.array([[0, 0]], dtype=np.float32), self.cls)
            self.index = len(self.label["instances"].segments) - 1
            self.point_ind1 = self.point_ind2 = 0
            self.painting = True

    def contextMenuEvent(self, ev: QContextMenuEvent):
        if self.painting:
            self.cancelPaint()
            return
        if self.cursor().shape() in (
            Qt.CursorShape.SizeAllCursor,
            Qt.CursorShape.WaitCursor,
        ):
            main_menu = QMenu(self)
            main_menu.setObjectName("right_menu")
            delete_seg_a = QAction(text="删除标签", parent=main_menu)
            main_menu.addActions([delete_seg_a])
            req = main_menu.exec_(self.mapToGlobal(ev.pos()))
            if req == delete_seg_a:
                self.removeObb(self.index)
                self._emit_label_changed()
            self.update()
        else:
            super().contextMenuEvent(ev)
