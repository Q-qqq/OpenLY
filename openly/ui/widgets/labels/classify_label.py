"""ClassifyTransformerLabel —— 图像分类标注控件。"""

import copy
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from openly.ui.widgets.labels.transformer_label import QTransformerLabel


class ClassifyTransformerLabel(QTransformerLabel):
    """分类标注 —— 为整张图像分配一个类别标签。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.task = "classify"

    def drawLabel(self, painter, label=None, pred=False):
        """绘制分类名称和置信度。"""
        cls = label["cls"]
        if cls == -1:
            return
        name = self.label["names"][cls]
        painter.setPen(
            QPen(
                Qt.GlobalColor.green if not pred else self.red,
                5,
                Qt.PenStyle.SolidLine,
            )
        )
        painter.setFont(QFont("宋体", min(self.width(), self.height()) / 20))
        ty = self.image_rect.y() + min(self.width(), self.height()) / 20
        painter.drawText(
            QPoint(
                self.image_rect.x(),
                ty
                if not pred
                else ty + min(self.width(), self.height()) / 20,
            ),
            f"{cls}:{name}"
            + f"  {label.get('conf', 0.00):3.2f}" * pred,
        )

    def keyPressEvent(self, ev: QKeyEvent):
        super().keyPressEvent(ev)
        if self._should_skip_event(ev):
            return
        if self.paint:
            if ev.text() == "\r":
                self.label["cls"] = self.cls
                self._emit_label_changed()
            elif ev.key() == Qt.Key.Key_Escape:
                self.label["cls"] = -1
            self.update()
