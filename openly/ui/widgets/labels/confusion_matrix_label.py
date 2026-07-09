"""ConfusionMatrixLabel —— 混淆矩阵热力图可视化控件。"""

from pathlib import Path

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from openly.foundation.file_io import read_yaml

from openly.ui.widgets.labels._common import LabelPainterMixin


class ConfusionMatrixLabel(LabelPainterMixin, QLabel):
    """混淆矩阵热力图，支持悬停高亮和双击选择。

    Signals:
        Select_signal(str): 双击单元格时发射，格式 "T:<gt_name>-P:<pred_name>"
    """

    Select_signal = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self._init_label_common()

        self.select_rect = None
        self.rects = None
        self.pred_i = -1
        self.gt_i = -1
        self.nc = 0
        self.cls_names = []
        self.max_value = 1
        self.min_value = 0
        self.matrix_data = None

        self.left_margin = 30
        self.right_margin = 10
        self.top_margin = 10
        self.bottom_margin = 30

        self.color_map = {}

    # ── 数据加载 ──────────────────────────────────────────────

    def load_from_yaml(self, matrix_yaml, cls_names):
        """从 YAML 文件加载混淆矩阵。"""
        if Path(matrix_yaml).exists():
            confusion_matrix = read_yaml(matrix_yaml)
            if not confusion_matrix:
                return
            self.matrix_data = [
                [[] for _ in range(len(confusion_matrix))]
                for _ in range(len(confusion_matrix))
            ]
            for P_cls, T in confusion_matrix.items():
                for T_cls, im_files in T.items():
                    # Bug 修复: pi/ti 先定义后使用
                    pi = cls_names.index(P_cls)
                    ti = cls_names.index(T_cls)
                    if pi not in range(len(cls_names)) or ti not in range(
                        len(cls_names)
                    ):
                        QMessageBox.warning(
                            self.parent(),
                            "警告",
                            "混淆矩阵文件种类与当前种类不匹配",
                        )
                        return
                    self.matrix_data[pi][ti] = len(im_files)

            self.load_confusion_matrix(self.matrix_data, cls_names)
        else:
            self.nc = 0
            self.matrix_data = None

    def load_confusion_matrix(self, matrix_data, cls_names):
        """直接加载混淆矩阵数据。"""
        self.nc = len(matrix_data)
        self.rects = [[None for _ in range(self.nc)] for _ in range(self.nc)]
        self.matrix_data = matrix_data
        self.select_rect = None
        self.pred_i = -1
        self.gt_i = -1
        self.cls_names = cls_names
        self.max_value = 0
        self.min_value = float("inf")

        if matrix_data is not None:
            flat_data = [item for row in matrix_data for item in row]
            self.max_value = max(flat_data) if flat_data else 1
            self.min_value = min(flat_data) if flat_data else 0
        self.update()

    # ── 交互 ──────────────────────────────────────────────────

    def mouseMoveEvent(self, ev: QMouseEvent):
        self._setRectFocus(ev.pos())
        self.update()

    def _setRectFocus(self, pos):
        """设置当前悬停的单元格。"""
        for pred_i in range(self.nc):
            for gt_i in range(self.nc):
                if (
                    self.rects[pred_i][gt_i]
                    and self.rects[pred_i][gt_i].contains(pos)
                ):
                    self.select_rect = self.rects[pred_i][gt_i]
                    self.pred_i = pred_i
                    self.gt_i = gt_i

                    pred_name = (
                        self.cls_names[self.pred_i]
                        if self.cls_names and self.pred_i < len(self.cls_names)
                        else str(self.pred_i)
                    )
                    gt_name = (
                        self.cls_names[self.gt_i]
                        if self.cls_names and self.gt_i < len(self.cls_names)
                        else str(self.gt_i)
                    )
                    value = (
                        self.matrix_data[self.pred_i][self.gt_i]
                        if self.matrix_data is not None
                        else 0
                    )
                    hover_info = (
                        f"Predicted: {pred_name}\n"
                        f"Actual: {gt_name}\n"
                        f"Count: {value}"
                    )
                    self.setToolTip(hover_info)
                    return
        self.select_rect = None
        self.pred_i = -1
        self.gt_i = -1
        self.setToolTip("")

    def mouseDoubleClickEvent(self, event):
        if self.pred_i == self.gt_i == -1 or self.matrix_data is None:
            return
        pred_name = self.cls_names[self.pred_i]
        gt_name = self.cls_names[self.gt_i]
        self.Select_signal.emit(f"T:{gt_name}-P:{pred_name}")

    # ── 布局计算 ──────────────────────────────────────────────

    def _getClsRects(self):
        """计算所有单元格的矩形区域。"""
        if self.nc == 0:
            return

        available_width = self.width() - self.left_margin - self.right_margin
        available_height = self.height() - self.top_margin - self.bottom_margin
        cell_width = available_width / self.nc
        cell_height = available_height / self.nc

        start_x = self.left_margin
        start_y = self.top_margin

        for pred_i in range(self.nc):
            for gt_i in range(self.nc):
                x = start_x + gt_i * cell_width
                y = start_y + pred_i * cell_height
                self.rects[pred_i][gt_i] = QRect(
                    int(x), int(y), int(cell_width), int(cell_height)
                )

    def _get_color_for_value(self, gt_i, pred_i, value):
        """根据值计算热力图颜色。"""
        if self.max_value == self.min_value:
            if value == 0:
                return QColor(255, 255, 255, 100)
            else:
                return QColor(255, 0, 0, 200)

        normalized = (
            (value - self.min_value) / (self.max_value - self.min_value)
            if (self.max_value - self.min_value) > 0
            else 0
        )

        if pred_i == gt_i:
            r = int(255 * (1 - normalized))
            g = 255
            b = int(255 * (1 - normalized))
        else:
            r = 255
            g = int(255 * (1 - normalized))
            b = int(255 * (1 - normalized))

        alpha = int(100 + 155 * normalized)
        return QColor(r, g, b, alpha)

    # ── 绘制 ──────────────────────────────────────────────────

    def draw(self, painter):
        self._getClsRects()
        if self.nc == 0:
            return

        base_font_size = max(
            8, min(self.width(), self.height()) // max(30, self.nc)
        )
        painter.setFont(QFont("Arial", base_font_size))

        # 绘制单元格
        for pred_i in range(self.nc):
            for gt_i in range(self.nc):
                if self.rects[pred_i][gt_i]:
                    rect = self.rects[pred_i][gt_i]

                    if (
                        self.matrix_data is not None
                        and pred_i < len(self.matrix_data)
                        and gt_i < len(self.matrix_data[pred_i])
                    ):
                        value = self.matrix_data[pred_i][gt_i]
                        color = self._get_color_for_value(gt_i, pred_i, value)
                    else:
                        if pred_i == gt_i:
                            color = QColor(0, 200, 0, 150)
                        else:
                            color = QColor(200, 0, 0, 150)

                    painter.setBrush(QBrush(color))
                    painter.setPen(QPen(Qt.GlobalColor.black, 1))
                    painter.drawRect(rect)

                    painter.setPen(QPen(Qt.GlobalColor.white))
                    if (
                        self.matrix_data is not None
                        and pred_i < len(self.matrix_data)
                        and gt_i < len(self.matrix_data[pred_i])
                    ):
                        value_text = str(int(self.matrix_data[pred_i][gt_i]))
                        painter.drawText(
                            rect, Qt.AlignmentFlag.AlignCenter, value_text
                        )

        # 绘制选中高亮
        if self.select_rect is not None:
            painter.setPen(
                QPen(Qt.GlobalColor.yellow, 3, Qt.PenStyle.SolidLine)
            )
            painter.setBrush(QBrush(QColor(0, 0, 255, 100)))
            painter.drawRect(self.select_rect)

        # 绘制坐标轴
        self._draw_axis_labels(painter, base_font_size)

    def _draw_axis_labels(self, painter, font_size):
        """绘制坐标轴标签和标题。"""
        if self.matrix_data is None:
            return

        painter.setFont(QFont("Arial", font_size))
        text_color = self.palette().color(QPalette.ColorRole.Text)
        painter.setPen(text_color)

        available_width = self.width() - self.left_margin - self.right_margin
        available_height = self.height() - self.top_margin - self.bottom_margin
        cell_width = available_width / self.nc if self.nc > 0 else 0
        cell_height = available_height / self.nc if self.nc > 0 else 0

        start_x = self.left_margin
        start_y = self.top_margin

        # X 轴（真实标签）
        for i in range(self.nc):
            x = start_x + i * cell_width + cell_width / 2
            y = start_y + available_height
            label = str(i)
            if i == self.nc - 1 and self.cls_names[i] == "null":
                label = "null"
            painter.drawText(
                QRect(int(x - 10), int(y), 20, 20),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

        # Y 轴（预测标签）
        for i in range(self.nc):
            x = start_x - 25
            y = start_y + i * cell_height + cell_height / 2
            label = str(i)
            if i == self.nc - 1 and self.cls_names[i] == "null":
                label = "null"
            painter.drawText(
                QRect(int(x), int(y - 10), 20, 20),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        # 轴标题
        painter.setFont(QFont("Arial", font_size + 1, QFont.Weight.Bold))
        painter.drawText(
            QRect(
                start_x,
                self.top_margin + available_height + 10,
                int(available_width),
                20,
            ),
            Qt.AlignmentFlag.AlignCenter,
            "Actual",
        )

        painter.save()
        painter.translate(10, start_y + available_height / 2)
        painter.rotate(-90)
        painter.drawText(
            QRect(-50, -15, 100, 20),
            Qt.AlignmentFlag.AlignCenter,
            "Predicted",
        )
        painter.restore()
