"""ConfusionMatrixLabel —— 混淆矩阵热力图可视化控件。

显示约定（与 ultralytics 一致）：行 = 预测类别（Predicted），列 = 真实类别（Actual）。
底层数据 ``matrix_data`` 与显示同向 ``[pred][gt]``，直接读取无需转置。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from openly.share.file_io import read_yaml

from openly.ui.framework.dialogs import MessageDialog
from openly.ui.widgets.labels._common import LabelPainterMixin


class ConfusionMatrixLabel(LabelPainterMixin, QLabel):
    """混淆矩阵热力图，支持悬停高亮和双击选择。

    显示约定：
        行 = 预测类别（Predicted），列 = 真实类别（Actual），
        与数据 ``matrix_data[pred_i][gt_i]`` 同向。
    刻度约定：
        类别名最多显示 2 个字符，超出以 "..." 表示；背景类显示 "背景"。

    Signals:
        Select_signal(str): 双击单元格时发射，格式 "T:<gt_name>-P:<pred_name>"
    """

    Select_signal = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self._init_label_common()

        self.select_rect = None
        self.rects = None  # [pred_i][gt_i] —— 行=预测，列=真实（与数据同向）
        self.pred_i = -1
        self.gt_i = -1
        self.nc = 0
        self.cls_names = []
        self.max_value = 1
        self.min_value = 0
        self.matrix_data = None  # [pred_i][gt_i] —— 与显示同向

        self.left_margin = 30
        self.right_margin = 10
        self.top_margin = 10
        self.bottom_margin = 30

        self.color_map = {}

    # ── 数据加载 ──────────────────────────────────────────────

    def load_from_yaml(self, matrix_yaml, cls_names):
        """从 YAML 文件加载混淆矩阵。"""
        if not Path(matrix_yaml).exists():
            self.nc = 0
            self.matrix_data = None
            return
        confusion_matrix = read_yaml(matrix_yaml)
        if not confusion_matrix:
            self.nc = 0
            self.matrix_data = None
            return
        self.matrix_data = [
            [[] for _ in range(len(cls_names))]
            for _ in range(len(cls_names))
        ]
        for P_cls, T in confusion_matrix.items():
            for T_cls, im_files in T.items():
                # YAML key 带 "P_"/"T_" 前缀（契约 save 格式），需剥离后匹配类别名
                pred_name = str(P_cls)[2:] if str(P_cls).startswith("P_") else str(P_cls)
                gt_name = str(T_cls)[2:] if str(T_cls).startswith("T_") else str(T_cls)
                if pred_name not in cls_names or gt_name not in cls_names:
                    MessageDialog.warning(
                        self.parent(),
                        QCoreApplication.translate("Dialog", "警告"),
                        QCoreApplication.translate(
                            "Dialog", "混淆矩阵文件种类与当前种类不匹配",
                        ),
                    )
                    return
                pi = cls_names.index(pred_name)
                ti = cls_names.index(gt_name)
                self.matrix_data[pi][ti] = len(im_files or [])

        self.load_confusion_matrix(self.matrix_data, cls_names)

    def load_confusion_matrix(self, matrix_data, cls_names):
        """直接加载混淆矩阵数据。

        Args:
            matrix_data: ``[pred][gt]`` 方向的 N×N 数据（ultralytics 原始方向）。
            cls_names: 类别名列表，长度 = N（检测任务末位为背景类）。
        """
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

    def clear(self) -> None:
        """清空矩阵数据并重绘，避免仍显示上一轮热力图。"""
        self.nc = 0
        self.rects = None
        self.matrix_data = None
        self.select_rect = None
        self.pred_i = -1
        self.gt_i = -1
        self.cls_names = []
        self.max_value = 1
        self.min_value = 0
        self.setToolTip("")
        self.update()

    # ── 交互 ──────────────────────────────────────────────────

    def mouseMoveEvent(self, ev: QMouseEvent):
        self._set_rect_focus(ev.pos())
        self.update()

    def _set_rect_focus(self, pos):
        """设置当前悬停的单元格（行=预测，列=真实）。"""
        for pred_i in range(self.nc):
            for gt_i in range(self.nc):
                if (
                    self.rects[pred_i][gt_i]
                    and self.rects[pred_i][gt_i].contains(pos)
                ):
                    self.select_rect = self.rects[pred_i][gt_i]
                    self.pred_i = pred_i
                    self.gt_i = gt_i

                    value = (
                        self.matrix_data[self.pred_i][self.gt_i]
                        if self.matrix_data is not None
                        else 0
                    )
                    hover_info = (
                        f"Predicted: {self._tick_name(self.pred_i)}\n"
                        f"Actual: {self._tick_name(self.gt_i)}\n"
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

    def _tick_name(self, i: int) -> str:
        """第 i 个类别的完整显示名 —— 背景类显示 "背景"，缺失时回退索引号。"""
        if i < len(self.cls_names) and self.cls_names[i]:
            name = self.cls_names[i]
            if str(name).lower() in {"background", "null"}:
                return self.tr("背景")
            return name
        return str(i)

    @staticmethod
    def _short_label(name: str) -> str:
        """刻度短标签 —— 类别名最多显示 2 个字符，超出部分用 "..." 表示。"""
        return name[:2] + "..." if len(name) > 2 else name

    def _axis_left_margin(self, font: QFont) -> int:
        """左侧边距 —— 容纳旋转的 Y 轴标题与 Y 轴刻度短标签。"""
        fm = QFontMetrics(font)
        title_fm = QFontMetrics(
            QFont(font.family(), font.pointSize() + 1, QFont.Weight.Bold)
        )
        title_h = title_fm.height()
        labels = [self._tick_name(i) for i in range(self.nc)] or ["0"]
        longest = max(fm.horizontalAdvance(self._short_label(l)) for l in labels)
        return max(self.left_margin, longest + title_h + 18)

    def _axis_bottom_margin(self, font: QFont) -> int:
        """下边距 —— 容纳 X 轴横向刻度行与轴标题行。"""
        fm = QFontMetrics(font)
        title_fm = QFontMetrics(
            QFont(font.family(), font.pointSize() + 1, QFont.Weight.Bold)
        )
        return max(self.bottom_margin, fm.height() + title_fm.height() + 8)

    def _get_cls_rects(self, font: QFont) -> None:
        """计算所有单元格的矩形区域（行=预测类别，列=真实类别）。"""
        if self.nc == 0:
            return

        left = self._axis_left_margin(font)
        bottom = self._axis_bottom_margin(font)
        available_width = self.width() - left - self.right_margin
        available_height = self.height() - self.top_margin - bottom
        cell_width = available_width / self.nc
        cell_height = available_height / self.nc

        start_x = left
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
        if self.nc == 0:
            return

        base_font_size = max(
            8, min(self.width(), self.height()) // max(30, self.nc)
        )
        font = QFont("Arial", base_font_size)
        painter.setFont(font)
        self._get_cls_rects(font)

        # 绘制单元格（行=预测，列=真实，数据 [pred][gt] 同向直接读取）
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
        self._draw_axis_labels(painter, font)

    def _draw_axis_labels(self, painter, font: QFont) -> None:
        """绘制坐标轴刻度（类别名缩写）和轴标题。"""
        if self.matrix_data is None:
            return

        painter.setFont(font)
        text_color = self.palette().color(QPalette.ColorRole.Text)
        painter.setPen(text_color)

        left = self._axis_left_margin(font)
        bottom = self._axis_bottom_margin(font)
        available_width = self.width() - left - self.right_margin
        available_height = self.height() - self.top_margin - bottom
        cell_width = available_width / self.nc if self.nc > 0 else 0
        cell_height = available_height / self.nc if self.nc > 0 else 0

        start_x = left
        start_y = self.top_margin
        fm = painter.fontMetrics()
        tick_h = fm.height()

        # Y 轴标题（Predicted）—— 旋转 90° 置于左侧垂直居中
        title_font = QFont(font.family(), font.pointSize() + 1, QFont.Weight.Bold)
        title_fm = QFontMetrics(title_font)
        title_h = title_fm.height()
        title_w = title_fm.horizontalAdvance("Predicted")
        painter.save()
        painter.setFont(title_font)
        painter.translate(5 + title_h // 2, start_y + available_height / 2)
        painter.rotate(-90)
        painter.drawText(
            QRect(-title_w // 2, -title_h // 2, title_w, title_h),
            Qt.AlignmentFlag.AlignCenter,
            "Predicted",
        )
        painter.restore()
        painter.setFont(font)

        # X 轴（真实类别）—— 横向短标签，居中于列
        for gt_i in range(self.nc):
            x = start_x + gt_i * cell_width
            y = start_y + available_height
            painter.drawText(
                QRect(int(x), int(y), int(cell_width), tick_h),
                Qt.AlignmentFlag.AlignCenter,
                self._short_label(self._tick_name(gt_i)),
            )

        # Y 轴（预测类别）—— 右对齐短标签，位于旋转标题右侧
        for pred_i in range(self.nc):
            y = start_y + pred_i * cell_height + cell_height / 2
            painter.drawText(
                QRect(title_h + 8, int(y - tick_h / 2), left - title_h - 18, tick_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._short_label(self._tick_name(pred_i)),
            )

        # X 轴标题（Actual）
        painter.setFont(title_font)
        painter.drawText(
            QRect(
                start_x,
                start_y + available_height + tick_h + 2,
                int(available_width),
                title_h,
            ),
            Qt.AlignmentFlag.AlignCenter,
            "Actual",
        )
