"""ClassifyTool —— 图像分类标注工具。"""

from __future__ import annotations

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QFont

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.tools.annotation_tool import AnnotationTool
from openly.ui.widgets.canvas.transform import CoordinateTransform


class ClassifyTool(AnnotationTool):
    """分类标注 Tool。使用 AnnotationInstances.classify (LyClassify)。

    交互：无 CREATE 模式；在编辑模式下于类别列表点选即写入
    当前图像的分类标签（见 Panel 对分类任务的 Tooltip）。
    """

    task: str = "classify"

    def set_cls(self, cls: int) -> None:
        """设置分类类别，同步更新当前实例的分类标签并发射变更信号。

        Args:
            cls: 类别索引。
        """
        super().set_cls(cls)
        if self._true_instances is not None:
            self._true_instances.classify.cls = cls
            self.emit_change(history=True)

    def _draw_task(
        self, painter: QPainter, instances: AnnotationInstances,
        transform: CoordinateTransform, colors: list, pred: bool = False,
    ) -> None:
        cls_val = instances.classify.cls
        if cls_val < 0:
            return
        name = instances.class_name(cls_val)
        pen_color = QColor(Qt.GlobalColor.green if not pred else Qt.GlobalColor.red)
        painter.setPen(QPen(pen_color, 5, Qt.PenStyle.SolidLine))
        fs = max(8, min(transform.viewport.width(), transform.viewport.height()) // 20)
        painter.setFont(QFont("宋体", fs))
        ty = transform.viewport.y() + fs
        # 预测标签下移一行，避免与真实标签重叠
        if pred:
            ty += painter.fontMetrics().lineSpacing()
        text = f"{cls_val}:{name}"
        if pred and instances.classify.conf > 0:
            text += f"  {instances.classify.conf:3.2f}"
        painter.drawText(QPointF(transform.viewport.x(), ty), text)

    def hit_test(self, instance, pos, transform):
        return -1, -1, Qt.CursorShape.CrossCursor

    def on_key_press(self, event, transform):
        if not super().on_key_press(event, transform):
            return False
        if self.mode != AnnotationMode.EDIT:
            return False
        inst = self.true_instances
        if event.text() == "\r":
            inst.classify.cls = self.cls
            self.emit_change(history=True)
            return True
        return False
