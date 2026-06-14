"""SegmentTransformerLabel —— 分割（多边形 / 掩膜）标注控件。"""

import copy
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from PySide6.QtCore import Qt as _Qt

from openly.ui.widgets.geometry import (
    get_segment_diagnol_point,
    judgePointInCircle,
    judgePointUpLine,
    points2qpolygon,
)
from openly.ui.widgets.labels.fast_select_label import QFastSelectLabel


class SegmentTransformerLabel(QFastSelectLabel):
    """分割标注 —— 支持钢笔（多边形顶点）和铅笔（掩膜笔刷）两种绘制模式。

    Signals:
        Fast_Sel_Cop_Signal(list): 快速选择完成信号。
    """

    Fast_Sel_Cop_Signal = Signal(list)

    def __init__(self, parent):
        super().__init__(parent)
        self.bounding_rect = False
        self.task = "segment"
        self.show_area = False

        self.mask = None
        self.mask_pixmap = None

        self.use_pen = True
        self.use_pencil = False
        self.pencil_mode = "add"
        self.line_sp = [0, 0]
        self.line_ep = [0, 0]
        self.line_width = 5

    # ── 图像加载 ──────────────────────────────────────────────

    def load_image(self, image: Union[str, Path], label=None):
        super().load_image(image, label)
        if self.use_pencil:
            self.mask = self.polygonsToMask(
                self.label["instances"].segments, self.label["cls"]
            )
            self.mask, self.mask_pixmap = self.setOpencvMask(self.mask)

    # ── 绘制 ──────────────────────────────────────────────────

    def drawLabel(self, painter, label, pred=False):
        super().drawLabel(painter, label, pred)
        instance = label["instances"]
        classes = label["cls"]
        areas = (
            self.getPixSizeInstance(copy.deepcopy(instance))
            .segments_area(self.pix.width(), self.pix.height())
        )

        if self.use_pencil:
            self._draw_pencil_mode(painter, areas)

        if pred or self.use_pen:
            self._draw_polygon_mode(painter, instance, classes, areas, pred)

    def _draw_pencil_mode(self, painter, areas):
        """铅笔模式绘制：掩膜叠加 + 笔刷光标。"""
        mask = self.mask.copy()
        if self.fast_segment is not None and len(self.fast_segment):
            color = self.getPencilColor()
            fast_segment = copy.deepcopy(self.fast_segment)
            cv2.fillPoly(mask, [fast_segment.astype(np.int32)], color)
        _, mask_pixmap = self.setOpencvMask(mask)
        painter.drawPixmap(self.image_rect, mask_pixmap)
        if not self.fast_rect:
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.SolidLine))
            color = QColor(
                self.colors[self.cls][0],
                self.colors[self.cls][1],
                self.colors[self.cls][2],
            )
            color.setAlpha(100)
            painter.setBrush(QBrush(color, Qt.BrushStyle.SolidPattern))
            h, w = self.img.shape[:2]
            scale = self.image_rect.width() / w
            painter.drawEllipse(
                self.mouse_point,
                self.line_width * scale / 2,
                self.line_width * scale / 2,
            )

    def _draw_polygon_mode(self, painter, instance, classes, areas, pred):
        """钢笔模式绘制：多边形 + 类别文本 + 面积。"""
        segments = instance.segments
        if not segments:
            return

        brush = QBrush(Qt.BrushStyle.SolidPattern)
        for i, (segment, area, c) in enumerate(zip(segments, areas, classes)):
            color = QColor(
                self.colors[c][0], self.colors[c][1], self.colors[c][2]
            )
            color.setAlpha(100)
            brush.setColor(color if not pred else self.red)
            painter.setBrush(brush)
            points = []
            for p in segment:
                points.append(QPoint(int(p[0]), int(p[1])))
            if len(segment) < 3:
                painter.setPen(
                    QPen(
                        Qt.GlobalColor.green if not pred else self.red,
                        1,
                        Qt.PenStyle.SolidLine,
                    )
                )
                painter.drawPoints(points)
                continue
            painter.setPen(
                QPen(
                    Qt.GlobalColor.green if not pred else self.red,
                    1,
                    Qt.PenStyle.SolidLine,
                )
            )
            painter.drawPolygon(points, _Qt.WindingFill)
            if self.show_area or self.show_cls:
                lu, rd = get_segment_diagnol_point(segment)
                mes = (
                    f"{self.label['names'][int(c)]}  " * self.show_cls
                    + f"{area:3.2f}px" * self.show_area
                )
                if pred:
                    self.drawText(
                        painter,
                        QPoint(int(rd[0]), int(rd[1])),
                        mes + f" {self.pred_label['conf'][i]:3.2f}",
                        12,
                        Qt.GlobalColor.white,
                    )
                else:
                    self.drawText(
                        painter,
                        QPoint(int(lu[0]), int(lu[1])),
                        mes,
                        12,
                        Qt.GlobalColor.green,
                    )

    # ── 掩膜操作 ──────────────────────────────────────────────

    def setOpencvMask(self, cv_mask: np.ndarray):
        """将 OpenCV 图像转换为 QPixmap 掩膜。"""
        if cv_mask.ndim == 2:
            cv2.merge([cv_mask, cv_mask, cv_mask], cv_mask)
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
            QImage.Format_ARGB32,
        )
        return cv_mask[:, :, 0:3].copy(), QPixmap.fromImage(qimage)

    def getOpencvMask(self) -> np.ndarray:
        """获取当前掩膜的 OpenCV BGRA 格式。"""
        qimage = self.mask_pixmap.toImage().convertToFormat(QImage.Format_ARGB32)
        ptr = qimage.bits()
        ptr.setsize(qimage.byteCount())
        arr = np.frombuffer(ptr, np.uint8).reshape(
            qimage.height(), qimage.width(), 4
        )
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)

    def polygonsToMask(self, segments, classes):
        h, w = self.img.shape[:2]
        mask = np.zeros((h, w, 3), dtype=np.uint8)
        for seg, cls in zip(segments, classes):
            color = copy.copy(self.colors[cls])
            color.reverse()
            cv2.fillPoly(mask, [seg.astype(np.int32)], color)
        return mask

    def maskToPolygons(self, mask):
        """将掩膜转换为多边形列表。"""
        classes = []
        segments = []
        for cls, color in enumerate(self.colors):
            color = copy.copy(color)
            color.reverse()
            cls_mask = cv2.inRange(
                self.mask[:, :, 0:3], np.array(color), np.array(color)
            )
            c = cv2.findContours(
                cls_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            c = [mc.squeeze(1).astype(np.float32) for mc in c if len(mc) > 2]
            if len(c):
                segments = segments + c
            classes = classes + [cls] * len(c)
        return classes, segments

    def saveMask(self):
        self.label["cls"], self.label["instances"].segments = self.maskToPolygons(
            self.mask
        )
        self._emit_label_changed()

    def getPencilColor(self):
        if self.pencil_mode == "add":
            color = copy.copy(self.colors[self.cls])
            color.reverse()
        else:
            color = [0, 0, 0]
        return color

    # ── 模式切换 ──────────────────────────────────────────────

    def openPencil(self, mode="add"):
        """切换到铅笔绘制模式。"""
        self.use_pen = False
        self.use_pencil = True
        self.mask = self.polygonsToMask(
            self.label["instances"].segments, self.label["cls"]
        )
        self.mask, self.mask_pixmap = self.setOpencvMask(self.mask)
        self.pencil_mode = mode
        self.update()

    def openPen(self):
        """切换到钢笔绘制模式。"""
        self.use_pen = True
        self.use_pencil = False
        self.saveMask()
        self.update()

    def pencilPaint(self, pos):
        """铅笔笔刷绘制。"""
        self.line_ep = self.getPixSizePoint(pos.x(), pos.y())
        color = self.getPencilColor()
        cv2.line(
            self.mask,
            self.line_sp.astype(np.int32),
            self.line_ep.astype(np.int32),
            color,
            self.line_width,
        )
        self.mask, self.mask_pixmap = self.setOpencvMask(self.mask)
        self.line_sp = self.line_ep.astype(np.int32).copy()
        self.saveMask()
        self.update()

    # ── 多边形点编辑 ──────────────────────────────────────────

    def removePoint(self, seg_i, point_i):
        """删除指定顶点。"""
        self.label["instances"].segments[seg_i] = np.concatenate(
            (
                self.label["instances"].segments[seg_i][:point_i],
                self.label["instances"].segments[seg_i][point_i + 1 :],
            ),
            0,
        )

    def addPoint(self, seg_i, point):
        """添加顶点。"""
        if len(self.label["instances"].segments) == seg_i:
            self.addSegment(np.array([[0, 0]], dtype=np.float32), self.cls)
            self.label["instances"].segments[seg_i][0] = point
        else:
            self.label["instances"].segments[seg_i] = np.concatenate(
                (self.label["instances"].segments[seg_i], point[None]), 0
            )

    def setPoint(self, seg_i, point_i, point):
        """设置顶点坐标。"""
        if len(self.label["instances"].segments) == seg_i:
            self.addSegment(np.array([[0, 0]], dtype=np.float32), self.cls)
            point_i = -1
        self.label["instances"].segments[seg_i][point_i] = point

    def insertPoint(self, seg_i, point_i, point):
        """插入顶点。"""
        segment = self.label["instances"].segments[seg_i].tolist()
        segment.insert(point_i, point)
        self.label["instances"].segments[seg_i] = np.array(
            segment, dtype=np.float32
        )

    def addSegment(self, segment, cls):
        """添加新分割实例。"""
        if self.use_pencil:
            color = self.getPencilColor()
            cv2.fillPoly(self.mask, [segment.astype(np.int32)], color)
            self.mask, self.mask_pixmap = self.setOpencvMask(self.mask)
            self.saveMask()
        else:
            if self.label["instances"].segments is None:
                self.label["instances"].segments = []
            self.label["instances"].segments.append(segment)
            if len(self.label["cls"]) != len(self.label["instances"].segments):
                self.label["cls"].append(cls)
            if len(segment) > 2:
                self._emit_label_changed()

    def removeSegment(self, seg):
        """移除分割实例。"""
        if self.use_pencil:
            cv2.fillPoly(self.mask, [seg.astype(np.int32)], [0, 0, 0])
            self.mask, self.mask_pixmap = self.setOpencvMask(self.mask)
            self.saveMask()
        else:
            self.label["instances"].segments.pop(seg)
            self.label["cls"].pop(seg)
            self.label["instances"].getBoundingRect()
            self._emit_label_changed()
            self.update()

    def clearLabel(self):
        self.label["instances"].segments.clear()
        self.label["cls"].clear()
        self.label["instances"].getBoundingRect()
        self.index = -1
        self.point_ind1 = -1
        self.point_ind2 = -1
        self._emit_label_changed()

    # ── 光标样式 ──────────────────────────────────────────────

    def setInstanceCursor(self, instance, pos):
        """设置光标落在多边形顶点/边上的样式。"""
        if self.use_pencil:
            return
        segment = points2qpolygon(instance.segments[0])
        r = min(self.width(), self.height()) / 50
        for i in range(segment.count()):
            p = segment[i]
            next_i = i + 1 if i < segment.count() - 1 else 0
            next_p = segment[next_i]
            if judgePointUpLine(p, next_p, pos, r):
                self.point_ind1 = i
                self.point_ind2 = next_i
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                break
            elif judgePointInCircle(p, pos, r):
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
        if event.button() == Qt.MouseButton.LeftButton and self.paint:
            point = self.getPixSizePoint(event.x(), event.y())
            if self.use_pencil:
                self.line_sp = point
                self.line_ep = point
                self.pencilPaint(event.pos())
            elif self.painting:
                self.setPoint(self.index, -1, point)
                self.addPoint(self.index, point)
            elif self.cursor().shape() == Qt.CursorShape.PointingHandCursor:
                self.insertPoint(self.index, self.point_ind2, point)
                self._emit_label_changed()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)
        if (
            self._should_skip_event(event)
            or not self.image_rect.contains(event.pos())
        ):
            return
        if self.paint:
            if self.use_pencil and event.buttons() == Qt.MouseButton.LeftButton:
                self.pencilPaint(event.pos())
            elif self.painting:
                point = self.getPixSizePoint(event.x(), event.y())
                if event.buttons() == Qt.MouseButton.LeftButton:
                    self.addPoint(self.index, point)
                else:
                    self.setPoint(self.index, -1, point)
                self.update()
            else:
                if (
                    event.buttons() == Qt.MouseButton.LeftButton
                    and event.modifiers() != Qt.KeyboardModifier.ControlModifier
                ):
                    tx = event.x() - self.start.x()
                    ty = event.y() - self.start.y()
                    self.start = QPoint(event.x(), event.y())
                    if self.cursor().shape() != Qt.CursorShape.CrossCursor:
                        instance = copy.deepcopy(self.label["instances"])[
                            self.index
                        ]
                        if instance.segments is not None:
                            instance = self.getLabelSizeInstance(instance)
                            if (
                                self.cursor().shape()
                                == Qt.CursorShape.SizeAllCursor
                            ):
                                instance.segments[0][
                                    self.point_ind1, 0
                                ] += tx
                                instance.segments[0][
                                    self.point_ind1, 1
                                ] += ty
                            instance = self.getPixSizeInstance(instance)
                            self.label["instances"].setItem(
                                self.index, instance
                            )
                            self._emit_label_changed()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent):
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev: QKeyEvent):
        super().keyPressEvent(ev)
        if self._should_skip_event(ev):
            return
        if (
            ev.text() == "\r"
            and self.paint
            and self.use_pen
            and not self.painting
        ):
            self.addSegment(np.array([[0, 0]], dtype=np.float32), self.cls)
            self.index = len(self.label["instances"].segments) - 1
            self.painting = True
        if (
            ev.text() == "\x1b"
            and self.use_pen
            and self.painting
            and self.paint
        ):
            self.painting = False
            self.removeSegment(-1)
        self.update()

    def cancelPaint(self):
        self.painting = False
        self.removePoint(
            self.index, len(self.label["instances"].segments[self.index]) - 1
        )
        self.label["instances"].remove_same_point_segments()
        if len(self.label["instances"].segments[self.index]) < 3:
            self.removeSegment(-1)
            self.update()
            return
        self.label["instances"].getBoundingRect()
        self._emit_label_changed()
        self.update()

    def contextMenuEvent(self, ev: QContextMenuEvent) -> None:
        if self.painting:
            self.cancelPaint()
            return
        if self.cursor().shape() == Qt.CursorShape.SizeAllCursor:
            main_menu = QMenu(self)
            main_menu.setObjectName("right_menu")
            delete_point_a = QAction(text="删除点", parent=main_menu)
            delete_seg_a = QAction(text="删除标签", parent=main_menu)
            main_menu.addActions([delete_point_a, delete_seg_a])
            req = main_menu.exec_(self.mapToGlobal(ev.pos()))
            if req == delete_point_a:
                self.removePoint(self.index, self.point_ind1)
                self._emit_label_changed()
            elif req == delete_seg_a:
                self.removeSegment(self.index)
                self._emit_label_changed()
            self.update()
        else:
            super().contextMenuEvent(ev)
