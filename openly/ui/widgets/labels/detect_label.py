"""DetectTransformerLabel —— 目标检测（矩形框）标注控件。"""

import copy

import numpy as np
import torch
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from openly.ui.commons.widget_utils import getcat
from openly.modules.annotation.contracts.AnnotationInstances import QBboxes
from openly.ui.widgets.geometry import (
    box2qrect,
    judgePointInCircle,
    judgePointUpLine,
    qrect2box,
    twoPoints2box,
)
from openly.ui.widgets.labels.fast_select_label import QFastSelectLabel


class DetectTransformerLabel(QFastSelectLabel):
    """目标检测标注 —— 矩形框的绘制、移动、缩放和删除。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.bounding_rect = True
        self.ori_x = -1
        self.ori_y = -1
        self.task = "detect"

    # ── 绘制 ──────────────────────────────────────────────────

    def drawLabel(self, painter, label, pred=False):
        super().drawLabel(painter, label, pred)
        if (
            self.painting
            and label["instances"]._bboxes is not None
            and len(label["instances"]._bboxes) == self.index
        ):
            painter.setPen(QPen(Qt.GlobalColor.green, 10, Qt.PenStyle.SolidLine))
            painter.drawPoint(self.mouse_point)

    # ── 标签编辑 ──────────────────────────────────────────────

    def addBox(self, box, cls: int):
        """添加矩形标签。"""
        if isinstance(box, list):
            assert len(box) == 4
            box = np.array(box, dtype=np.float32)
        elif isinstance(box, QRect):
            box = qrect2box(
                box,
                self.label["instances"]._bboxes.format
                if self.label["instances"]._bboxes is not None
                else "xywh",
            )
        box = box if box.ndim == 3 else box[None]
        if self.label["instances"]._bboxes is not None:
            cat = getcat(box)
            self.label["instances"]._bboxes.bboxes = (
                cat((self.label["instances"]._bboxes.bboxes, box), 0)
                if len(self.label["instances"]._bboxes)
                else box
            )
        else:
            self.label["instances"]._bboxes = QBboxes(box, format="xywh")
        self.label["cls"].append(cls)
        self._emit_label_changed()

    def removeBox(self, index):
        cat = getcat(self.label["instances"].bboxes)
        self.label["instances"]._bboxes.bboxes = cat(
            (
                self.label["instances"].bboxes[:index],
                self.label["instances"].bboxes[index + 1 :],
            ),
            0,
        )
        self.label["cls"].pop(index)

    def clearLabel(self):
        self.label["instances"]._bboxes.bboxes = torch.tensor(
            [], dtype=torch.float32
        )
        self.label["cls"].clear()
        self.index = -1
        self.point_ind1 = -1
        self.point_ind2 = -1

    def cancelPaint(self):
        self.painting = False
        self._emit_label_changed()
        self.update()

    # ── 光标样式 ──────────────────────────────────────────────

    def setInstanceCursor(self, instance, pos):
        """根据鼠标在矩形框上的位置设置光标样式。"""
        rect = box2qrect(instance.bboxes, instance._bboxes.format)
        r = min(self.width(), self.height()) / 40
        point_lu = QPoint(rect.x(), rect.y())
        point_ru = QPoint(rect.x() + rect.width(), rect.y())
        point_ld = QPoint(rect.x(), rect.y() + rect.height())
        point_rd = QPoint(rect.x() + rect.width(), rect.y() + rect.height())
        point_c = rect.center()

        if judgePointUpLine(point_lu, point_ru, pos, r):
            self.point_ind1, self.point_ind2 = 0, 1
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        elif judgePointUpLine(point_ld, point_rd, pos, r):
            self.point_ind1, self.point_ind2 = 2, 3
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        elif judgePointUpLine(point_lu, point_ld, pos, r):
            self.point_ind1, self.point_ind2 = 0, 2
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif judgePointUpLine(point_ru, point_rd, pos, r):
            self.point_ind1, self.point_ind2 = 1, 3
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif judgePointInCircle(point_lu, pos, r):
            self.point_ind1 = self.point_ind2 = 0
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif judgePointInCircle(point_rd, pos, r):
            self.point_ind1 = self.point_ind2 = 3
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif judgePointInCircle(point_ru, pos, r):
            self.point_ind1 = self.point_ind2 = 1
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif judgePointInCircle(point_ld, pos, r):
            self.point_ind1 = self.point_ind2 = 2
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif judgePointInCircle(point_c, pos, r):
            self.point_ind1 = self.point_ind2 = 4
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    # ── 事件处理 ──────────────────────────────────────────────

    def getOri(self):
        """获取矩形框的拖拽锚点。"""
        instance = self.getLabelSizeInstance(copy.deepcopy(self.label["instances"]))
        instance.convert_bbox("xyxy")
        x1, y1, x2, y2 = instance.bboxes[self.index]
        if self.point_ind1 == self.point_ind2 == 0:
            self.ori_x, self.ori_y = x2, y2
        elif self.point_ind1 == self.point_ind2 == 1:
            self.ori_x, self.ori_y = x1, y2
        elif self.point_ind1 == self.point_ind2 == 2:
            self.ori_x, self.ori_y = x2, y1
        elif self.point_ind1 == self.point_ind2 == 3:
            self.ori_x, self.ori_y = x1, y1
        elif self.point_ind1 == self.point_ind2 == 4:
            self.ori_x, self.ori_y = x1, x1
        elif self.point_ind1 == 0 and self.point_ind2 == 1:
            self.ori_x, self.ori_y = x1, y2
        elif self.point_ind1 == 2 and self.point_ind2 == 3:
            self.ori_x, self.ori_y = x1, y1
        elif self.point_ind1 == 0 and self.point_ind2 == 2:
            self.ori_x, self.ori_y = x2, y1
        elif self.point_ind1 == 1 and self.point_ind2 == 3:
            self.ori_x, self.ori_y = x1, y1

    def mousePressEvent(self, event: QMouseEvent):
        super().mousePressEvent(event)
        if self._should_skip_event(event):
            return
        if self.painting and event.button() == Qt.MouseButton.LeftButton:
            # 优化 3: 用 elif 避免两个分支同时命中
            if len(self.label["instances"]._bboxes) - 1 == self.index:
                self.painting = False
            elif len(self.label["instances"]._bboxes) == self.index:
                p = self.getPixSizePoint(event.x(), event.y())
                self.addBox([p[0], p[1], 0, 0], self.cls)
                self.ori_x = p[0]
                self.ori_y = p[1]
        if (
            not self.painting
            and self.paint
            and event.button() == Qt.MouseButton.LeftButton
            and self.cursor().shape() != Qt.CursorShape.CrossCursor
        ):
            self.getOri()

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)
        if (
            self._should_skip_event(event)
            or not self.image_rect.contains(event.pos())
        ):
            return
        if (
            self.painting
            and event.buttons() == Qt.LeftButton
            and len(self.label["instances"]._bboxes) == self.index
        ):
            p = self.getPixSizePoint(event.x(), event.y())
            self.addBox([p[0], p[1], 0, 0], self.cls)
            self.ori_x = p[0]
            self.ori_y = p[1]
        if (
            self.painting
            and len(self.label["instances"]._bboxes) - 1 == self.index
        ):
            p = self.getPixSizePoint(event.x(), event.y())
            p1 = [p[0].item(), p[1].item()]
            p2 = [self.ori_x, self.ori_y]
            box = twoPoints2box(
                p1, p2, self.label["instances"]._bboxes.format
            )
            self.label["instances"]._bboxes.setItem(
                self.index, box, self.label["instances"]._bboxes.format
            )
            self._emit_label_changed()
        elif self.paint and not self.painting:
            if (
                event.buttons() == Qt.LeftButton
                and event.modifiers() != Qt.KeyboardModifier.ControlModifier
            ):
                tx = event.x() - self.start.x()
                ty = event.y() - self.start.y()
                self.start = QPoint(event.x(), event.y())
                if self.cursor().shape() != Qt.CursorShape.CrossCursor:
                    instance = self.label["instances"][self.index]
                    if instance.bboxes is not None:
                        instance = self.getLabelSizeInstance(instance)
                        if self.cursor().shape() == Qt.CursorShape.SizeVerCursor:
                            instance._bboxes.translateVer(
                                0, self.ori_y, event.y()
                            )
                        elif self.cursor().shape() == Qt.CursorShape.SizeHorCursor:
                            instance._bboxes.translateHor(
                                0, self.ori_x, event.x()
                            )
                        elif self.cursor().shape() in (
                            Qt.CursorShape.SizeFDiagCursor,
                            Qt.CursorShape.SizeBDiagCursor,
                        ):
                            instance._bboxes.translatePoint(
                                0, self.ori_x, self.ori_y, event.x(), event.y()
                            )
                        elif self.cursor().shape() == Qt.CursorShape.SizeAllCursor:
                            instance._bboxes.moveBox(0, event.x(), event.y())
                        instance = self.getPixSizeInstance(instance)
                        self.label["instances"].setItem(self.index, instance)
                        self._emit_label_changed()
        self.update()

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        if (
            self.painting
            and len(self.label["instances"]._bboxes) - 1 == self.index
            and self.label["instances"]._bboxes.areas()[-1] > 10
            and ev.button() == Qt.MouseButton.LeftButton
        ):
            self.painting = False

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        super().keyPressEvent(ev)
        if self._should_skip_event(ev):
            return
        if ev.text() == "\r" and self.paint and not self.painting:
            self.index = len(self.label["instances"]._bboxes)
            self.painting = True
            self.update()

    def contextMenuEvent(self, ev: QContextMenuEvent) -> None:
        if self.painting:
            self.cancelPaint()
            return
        if self.cursor().shape() == Qt.CursorShape.CrossCursor:
            super().contextMenuEvent(ev)
        else:
            main_menu = QMenu(self)
            main_menu.setObjectName("right_menu")
            delete_a = main_menu.addAction("删除")
            req = main_menu.exec_(self.mapToGlobal(ev.pos()))
            if req == delete_a:
                self.removeBox(self.index)
                self._emit_label_changed()
