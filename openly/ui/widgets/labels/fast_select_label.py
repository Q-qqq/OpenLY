"""QFastSelectLabel —— 带快速选择（阈值/泛洪填充）功能的标注控件。"""

import copy

import numpy as np
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from openly.modules.annotation.contracts.AnnotationInstances import QBboxes
from openly.ui.widgets.geometry import segment2Box, twoPoints2box
from openly.ui.widgets.labels.transformer_label import QTransformerLabel


class QFastSelectLabel(QTransformerLabel):
    """支持快速选区（阈值分割 / 泛洪填充）的标注控件基类。

    Signals:
        Fast_Sel_Cop_Signal(list): 快速选择完成时发射种子点坐标。
    """

    Fast_Sel_Cop_Signal = Signal(list)

    def __init__(self, parent):
        super().__init__(parent)
        self.fast_cre_sel = False
        self.fast_rect = None
        self.fast_segment = None
        self.fast_method = "threshold"
        self.fast_seed_searching = False
        self.seed = None

    def init(self):
        super().init()
        self.fast_cre_sel = False
        self.fast_rect = None
        self.fast_segment = None
        self.fast_seed_searching = False
        self.seed = None
        self.update()
        self.Fast_Sel_Cop_Signal.emit(self.seed)

    @property
    def fastCreate(self):
        """快速选区进行中。"""
        return self.fast_cre_sel or self.fast_seed_searching

    def _should_skip_event(self, event) -> bool:
        """扩展基类守卫：快速选区进行中也跳过。"""
        return super()._should_skip_event(event) or self.fastCreate

    # ── 绘制 ──────────────────────────────────────────────────

    def drawLabel(self, painter, label, pred=False):
        if pred:
            return

        # 绘制快速选择搜索区域矩形
        if self.fast_cre_sel and self.fast_rect:
            painter.setPen(QPen(Qt.yellow, 2, Qt.DashLine))
            p1 = self.getLabelSizePoint(self.fast_rect[0], self.fast_rect[1])
            p2 = self.getLabelSizePoint(self.fast_rect[2], self.fast_rect[3])
            painter.drawRect(
                QRect(int(p1[0]), int(p1[1]), int(p2[0] - p1[0]), int(p2[1] - p1[1]))
            )

        # 绘制种子点搜索光标
        if self.fast_seed_searching:
            painter.setPen(QPen(Qt.green, 8, Qt.SolidLine))
            painter.drawPoint(self.mouse_point)

        # 快速选区预览 —— label 已是 draw() 中的显示副本，修改它是安全的
        if (
            self.fast_segment is not None
            and len(self.fast_segment)
            and (self.fast_cre_sel or self.fast_seed_searching)
        ):
            fast_segment = copy.deepcopy(self.fast_segment)
            instance = label["instances"]

            # 变换到像素坐标系以合并 fast_segment
            instance = self.getPixSizeInstance(instance)

            if self.task == "segment":
                if instance.segments is None:
                    instance.segments = []
                instance.segments.append(fast_segment)
                instance.getBoundingRect()
            else:
                fmt = instance._bboxes.format if instance._bboxes else "xyxy"
                box = segment2Box(fast_segment, fmt)
                if instance._bboxes:
                    instance._bboxes.addBox(box, fmt)
                else:
                    instance._bboxes = QBboxes(box, format=fmt)

            # 变换回 Label 坐标用于绘制
            label["instances"] = self.getLabelSizeInstance(instance)
            label["cls"] = label["cls"] + [self.cls]

    # ── 事件处理 ──────────────────────────────────────────────

    def mousePressEvent(self, event):
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if (
            self.paint
            and event.buttons() == Qt.MouseButton.LeftButton
            and self.fast_cre_sel
            and not self.fast_seed_searching
            and not self.resizing(event)
        ):
            p1 = self.getPixSizePoint(self.start.x(), self.start.y())
            p2 = self.getPixSizePoint(event.x(), event.y())
            self.fast_rect = twoPoints2box(p1, p2, "xyxy")[0].tolist()
            self.update()

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        if (
            self.paint
            and ev.button() == Qt.MouseButton.LeftButton
            and (
                (self.fast_cre_sel and self.fast_rect is not None)
                or (self.fast_method == "floodfill" and self.fast_seed_searching)
            )
            and not self.resizing(ev)
        ):
            self.seed = self.getPixSizePoint(ev.x(), ev.y()).tolist()
            self.Fast_Sel_Cop_Signal.emit(self.seed)
