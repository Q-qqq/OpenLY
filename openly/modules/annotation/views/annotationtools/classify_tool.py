"""ClassifyTool —— 图像分类标注工具。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QColor, QPen, QFont

from openly.modules.annotation.contracts.AnnotationInstances import AnnotationInstances
from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool
from openly.ui.widgets.canvas.transform import CoordinateTransform


class ClassifyTool(AnnotationTool):
    """分类标注 Tool。使用 AnnotationInstances.classify_cls / classify_conf。"""

    task: str = "classify"

    def _draw_task(
        self, painter: QPainter, instances: AnnotationInstances,
        transform: CoordinateTransform, colors: list, pred: bool = False,
    ) -> None:
        cls_val = instances.classify_cls
        if cls_val < 0:
            return
        name = instances.class_name(cls_val)
        pen_color = QColor(Qt.GlobalColor.green if not pred else Qt.GlobalColor.red)
        painter.setPen(QPen(pen_color, 5, Qt.PenStyle.SolidLine))
        fs = max(8, min(transform.viewport.width(), transform.viewport.height()) // 20)
        painter.setFont(QFont("宋体", fs))
        ty = transform.viewport.y() + fs
        text = f"{cls_val}:{name}"
        if pred and instances.classify_conf > 0:
            text += f"  {instances.classify_conf:3.2f}"
        painter.drawText(int(transform.viewport.x()), int(ty), text)

    def hit_test(self, instance, pos, transform):
        return -1, -1, Qt.CursorShape.CrossCursor

    def on_key_press(self, event, transform):
        if not super().on_key_press(event, transform):
            return False
        if not self.paint_enabled:
            return False
        inst = self.true_instances
        if event.text() == "\r":
            inst.classify_cls = self.cls
            self.emit_change()
            return True
        elif event.key() == Qt.Key.Key_Escape:
            inst.classify_cls = -1
            self.emit_change()
            return True
        return False
