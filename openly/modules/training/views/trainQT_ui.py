# -*- coding: utf-8 -*-
"""训练面板 UI 定义 —— 纯代码构建。

外层 content_f 内含 3 个 CollapsibleBox 折叠区（曲线/混淆矩阵/日志），
所有自定义控件直接实例化并放入 CollapsibleBox.content_layout，一步到位。
"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QSize
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSpacerItem, QStackedWidget,
    QVBoxLayout, QWidget,
)

from openly.modules.training.views.train_log_widget import TrainLogWidget
from openly.ui.charts.plot_widget import PgPlotWidget
from openly.ui.widgets.collapsible_box import CollapsibleBox
from openly.ui.widgets.labels.confusion_matrix_label import ConfusionMatrixLabel


class Ui_TrainPanel:
    """训练面板 UI 构建器。

    与 pyside6-uic 生成的类保持相同接口（setupUi + retranslateUi），
    供 TrainView 调用。
    """

    def setupUi(self, TrainPanel: QWidget) -> None:
        """构建完整的训练面板控件树并挂载到 TrainPanel。

        Args:
            TrainPanel: 顶层 QWidget 容器。
        """
        TrainPanel.setObjectName("TrainPanel")
        TrainPanel.resize(380, 620)
        TrainPanel.setWindowTitle("")

        # ── 主布局 ──
        self.main_layout = QVBoxLayout(TrainPanel)
        self.main_layout.setSpacing(2)
        self.main_layout.setContentsMargins(2, 2, 2, 2)
        self.main_layout.setObjectName("main_layout")

        # ═══════════════════════════════════════
        # 操作按钮栏
        # ═══════════════════════════════════════
        self._setup_actions_bar(TrainPanel)

        # ═══════════════════════════════════════
        # 训练进度条
        # ═══════════════════════════════════════
        self._setup_train_progress(TrainPanel)

        # ═══════════════════════════════════════
        # 验证进度条
        # ═══════════════════════════════════════
        self._setup_val_progress(TrainPanel)

        # ═══════════════════════════════════════
        # 验证结果卡片（固定，不滚动）
        # ═══════════════════════════════════════
        self._setup_val_result_card(TrainPanel)

        # ═══════════════════════════════════════
        # 内容区：Frame 内含 3 个 CollapsibleBox
        # ═══════════════════════════════════════
        self._setup_content_frame(TrainPanel)

        self.retranslateUi(TrainPanel)

    # ═════════════════════════════════════════════════
    # 各区域构建
    # ═════════════════════════════════════════════════

    def _setup_actions_bar(self, parent: QWidget) -> None:
        """操作按钮栏：Train | Val | Predict | Export。"""
        self.actions_f = QFrame(parent)
        self.actions_f.setObjectName("actions_f")
        self.actions_f.setMinimumSize(QSize(0, 34))
        self.actions_f.setMaximumSize(QSize(16777215, 34))
        self.actions_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.actions_f.setFrameShadow(QFrame.Shadow.Raised)

        self.actions_layout = QHBoxLayout(self.actions_f)
        self.actions_layout.setSpacing(0)
        self.actions_layout.setContentsMargins(4, 2, 4, 2)
        self.actions_layout.setObjectName("actions_layout")

        # 4 个按钮 + 3 个分隔符
        self.Train_pb = self._make_action_button("Train_pb", 72, self.actions_f)
        self.actions_layout.addWidget(self.Train_pb)

        self.ActionSep1_f = self._make_separator("ActionSep1_f", self.actions_f)
        self.actions_layout.addWidget(self.ActionSep1_f)

        self.Val_pb = self._make_action_button("Val_pb", 72, self.actions_f)
        self.actions_layout.addWidget(self.Val_pb)

        self.ActionSep2_f = self._make_separator("ActionSep2_f", self.actions_f)
        self.actions_layout.addWidget(self.ActionSep2_f)

        self.Predict_pb = self._make_action_button("Predict_pb", 72, self.actions_f)
        self.actions_layout.addWidget(self.Predict_pb)

        self.ActionSep3_f = self._make_separator("ActionSep3_f", self.actions_f)
        self.actions_layout.addWidget(self.ActionSep3_f)

        self.Export_pb = self._make_action_button("Export_pb", 72, self.actions_f)
        self.actions_layout.addWidget(self.Export_pb)

        self.actions_spacer = QSpacerItem(
            40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum,
        )
        self.actions_layout.addItem(self.actions_spacer)

        self.main_layout.addWidget(self.actions_f)

    def _setup_train_progress(self, parent: QWidget) -> None:
        """训练进度条区域：标签在左，进度条在右。"""
        self.train_progress_f = QFrame(parent)
        self.train_progress_f.setObjectName("train_progress_f")
        self.train_progress_f.setMinimumSize(QSize(0, 28))
        self.train_progress_f.setMaximumSize(QSize(16777215, 28))
        self.train_progress_f.setFrameShape(QFrame.Shape.NoFrame)

        self.train_progress_layout = QHBoxLayout(self.train_progress_f)
        self.train_progress_layout.setSpacing(6)
        self.train_progress_layout.setContentsMargins(8, 2, 8, 2)
        self.train_progress_layout.setObjectName("train_progress_layout")

        self.Train_progress_l = QLabel(self.train_progress_f)
        self.Train_progress_l.setObjectName("Train_progress_l")
        self.Train_progress_l.setMinimumWidth(40)
        self.train_progress_layout.addWidget(self.Train_progress_l)

        self.Train_progressbar = QProgressBar(self.train_progress_f)
        self.Train_progressbar.setObjectName("Train_progressbar")
        self.Train_progressbar.setValue(0)
        self.train_progress_layout.addWidget(self.Train_progressbar)

        self.main_layout.addWidget(self.train_progress_f)

    def _setup_val_progress(self, parent: QWidget) -> None:
        """验证进度条区域：标签在左，进度条在右。"""
        self.val_progress_f = QFrame(parent)
        self.val_progress_f.setObjectName("val_progress_f")
        self.val_progress_f.setMinimumSize(QSize(0, 28))
        self.val_progress_f.setMaximumSize(QSize(16777215, 28))
        self.val_progress_f.setFrameShape(QFrame.Shape.NoFrame)

        self.val_progress_layout = QHBoxLayout(self.val_progress_f)
        self.val_progress_layout.setSpacing(6)
        self.val_progress_layout.setContentsMargins(8, 2, 8, 2)
        self.val_progress_layout.setObjectName("val_progress_layout")

        self.Val_progress_l = QLabel(self.val_progress_f)
        self.Val_progress_l.setObjectName("Val_progress_l")
        self.Val_progress_l.setMinimumWidth(40)
        self.val_progress_layout.addWidget(self.Val_progress_l)

        self.Val_progressbar = QProgressBar(self.val_progress_f)
        self.Val_progressbar.setObjectName("Val_progressbar")
        self.Val_progressbar.setValue(0)
        self.val_progress_layout.addWidget(self.Val_progressbar)

        self.main_layout.addWidget(self.val_progress_f)

    def _setup_val_result_card(self, parent: QWidget) -> None:
        """验证结果卡片 —— 固定在进度条下方，默认显示占位符。

        独立验证完成后由 View 更新指标值。不折叠、不滚动。
        """
        self.val_result_f = QFrame(parent)
        self.val_result_f.setObjectName("val_result_f")
        self.val_result_f.setMinimumHeight(40)
        self.val_result_f.setMaximumHeight(52)
        self.val_result_f.setFrameShape(QFrame.Shape.NoFrame)

        val_layout = QVBoxLayout(self.val_result_f)
        val_layout.setSpacing(1)
        val_layout.setContentsMargins(8, 2, 8, 2)
        val_layout.setObjectName("val_layout")

        # 第一行：mAP / Precision / Recall（文案由 retranslateUi 填充）
        row1 = QHBoxLayout()
        row1.setSpacing(10)
        self.val_map_l = QLabel("")
        self.val_map_l.setObjectName("val_map_l")
        self.val_precision_l = QLabel("")
        self.val_precision_l.setObjectName("val_precision_l")
        self.val_recall_l = QLabel("")
        self.val_recall_l.setObjectName("val_recall_l")
        row1.addWidget(self.val_map_l)
        row1.addWidget(self.val_precision_l)
        row1.addWidget(self.val_recall_l)
        row1.addStretch()
        val_layout.addLayout(row1)

        # 第二行：F1 / 过杀率 / 漏检率（文案由 retranslateUi 填充）
        row2 = QHBoxLayout()
        row2.setSpacing(10)
        self.val_f1_l = QLabel("")
        self.val_f1_l.setObjectName("val_f1_l")
        self.val_overkill_l = QLabel("")
        self.val_overkill_l.setObjectName("val_overkill_l")
        self.val_miss_l = QLabel("")
        self.val_miss_l.setObjectName("val_miss_l")
        row2.addWidget(self.val_f1_l)
        row2.addWidget(self.val_overkill_l)
        row2.addWidget(self.val_miss_l)
        row2.addStretch()
        val_layout.addLayout(row2)

        self.main_layout.addWidget(self.val_result_f)

    def _setup_content_frame(self, parent: QWidget) -> None:
        """内容区：QScrollArea 内含 3 个 CollapsibleBox 折叠区。

        ┌─ QScrollArea ──────────────────────────┐
        │ ▾ 训练曲线                              │
        │   [QStackedWidget │ 切换按钮(loss...)     │
        │ ▾ 混淆矩阵                              │
        │   [导航按钮 + 卡片]                      │
        │ ▾ 训练日志                              │
        │   [TrainLogWidget]                      │
        └─────────────────────────────────────────┘
        """
        # ── 内容容器 ──
        self.content_f = QFrame()
        self.content_f.setObjectName("content_f")
        self.content_f.setFrameShape(QFrame.Shape.NoFrame)

        content_layout = QVBoxLayout(self.content_f)
        content_layout.setSpacing(0)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # ── 曲线区：QStackedWidget + 右侧切换按钮（标题文案由 retranslateUi 填充）──
        self.metrics_box = CollapsibleBox(title="", parent=self.content_f)
        self.metrics_box.setObjectName("metrics_box")

        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(2)
        metrics_row.setContentsMargins(0, 0, 0, 0)

        # QStackedWidget：loss / val_loss / P / R / mAP / rates / accuracy / mIoU
        self.metrics_stacked = QStackedWidget()
        self.metrics_stacked.setObjectName("metrics_stacked")
        self.metrics_stacked.setMinimumSize(QSize(0, 220))

        self.metrics_loss_plot = PgPlotWidget()
        self.metrics_loss_plot.setObjectName("metrics_loss_plot")
        self.metrics_stacked.addWidget(self.metrics_loss_plot)   # index 0

        self.metrics_val_loss_plot = PgPlotWidget()
        self.metrics_val_loss_plot.setObjectName("metrics_val_loss_plot")
        self.metrics_stacked.addWidget(self.metrics_val_loss_plot)  # index 1

        self.metrics_precision_plot = PgPlotWidget()
        self.metrics_precision_plot.setObjectName("metrics_precision_plot")
        self.metrics_stacked.addWidget(self.metrics_precision_plot)  # index 2

        self.metrics_recall_plot = PgPlotWidget()
        self.metrics_recall_plot.setObjectName("metrics_recall_plot")
        self.metrics_stacked.addWidget(self.metrics_recall_plot)  # index 3

        self.metrics_map_plot = PgPlotWidget()
        self.metrics_map_plot.setObjectName("metrics_map_plot")
        self.metrics_stacked.addWidget(self.metrics_map_plot)  # index 4

        self.metrics_rates_plot = PgPlotWidget()
        self.metrics_rates_plot.setObjectName("metrics_rates_plot")
        self.metrics_stacked.addWidget(self.metrics_rates_plot)  # index 5

        self.metrics_accuracy_plot = PgPlotWidget()
        self.metrics_accuracy_plot.setObjectName("metrics_accuracy_plot")
        self.metrics_stacked.addWidget(self.metrics_accuracy_plot)  # index 6

        self.metrics_miou_plot = PgPlotWidget()
        self.metrics_miou_plot.setObjectName("metrics_miou_plot")
        self.metrics_stacked.addWidget(self.metrics_miou_plot)  # index 7

        metrics_row.addWidget(self.metrics_stacked, 1)

        # 右侧切换按钮组（按任务在 View 层显隐）
        metrics_btn_layout = QVBoxLayout()
        metrics_btn_layout.setSpacing(2)
        metrics_btn_layout.setContentsMargins(2, 0, 0, 0)

        # 统一宽度，避免 TL/IoU 与 F 等视觉宽窄不一
        self.metrics_loss_pb = self._make_metric_toggle("metrics_loss_pb", "▼ TL", 52)
        self.metrics_loss_pb.setChecked(True)
        self.metrics_val_loss_pb = self._make_metric_toggle("metrics_val_loss_pb", "▽ VL", 52)
        self.metrics_precision_pb = self._make_metric_toggle("metrics_precision_pb", "◆ P", 52)
        self.metrics_recall_pb = self._make_metric_toggle("metrics_recall_pb", "◎ R", 52)
        self.metrics_map_pb = self._make_metric_toggle("metrics_map_pb", "⊞ M", 52)
        self.metrics_rates_pb = self._make_metric_toggle("metrics_rates_pb", "☒ F", 52)
        self.metrics_accuracy_pb = self._make_metric_toggle("metrics_accuracy_pb", "◆ Acc", 52)
        self.metrics_miou_pb = self._make_metric_toggle("metrics_miou_pb", "⊞ IoU", 52)

        metrics_btn_layout.addWidget(self.metrics_loss_pb)
        metrics_btn_layout.addWidget(self.metrics_val_loss_pb)
        metrics_btn_layout.addWidget(self.metrics_precision_pb)
        metrics_btn_layout.addWidget(self.metrics_recall_pb)
        metrics_btn_layout.addWidget(self.metrics_map_pb)
        metrics_btn_layout.addWidget(self.metrics_rates_pb)
        metrics_btn_layout.addWidget(self.metrics_accuracy_pb)
        metrics_btn_layout.addWidget(self.metrics_miou_pb)
        metrics_btn_layout.addStretch()

        metrics_row.addLayout(metrics_btn_layout)
        self.metrics_box.content_layout().addLayout(metrics_row)
        content_layout.addWidget(self.metrics_box)

        # ── 混淆矩阵区 ──
        self.confusion_box = CollapsibleBox(title="", parent=self.content_f)
        self.confusion_box.setObjectName("confusion_box")

        self.confusion_box_f = QFrame()
        self.confusion_box_f.setObjectName("confusion_box_f")
        self.confusion_box_f.setFrameShape(QFrame.Shape.NoFrame)

        self.confusion_box_layout = QVBoxLayout(self.confusion_box_f)
        self.confusion_box_layout.setSpacing(2)
        self.confusion_box_layout.setContentsMargins(0, 0, 0, 0)
        self.confusion_box_layout.setObjectName("confusion_box_layout")

        # ── 混淆矩阵行：左侧矩阵卡片 + 右侧切换按钮（与指标曲线布局一致） ──
        self.confusion_row = QHBoxLayout()
        self.confusion_row.setSpacing(2)
        self.confusion_row.setContentsMargins(0, 0, 0, 0)

        # 混淆矩阵卡片
        self.confusion_card_f = QFrame(self.confusion_box_f)
        self.confusion_card_f.setObjectName("confusion_card_f")
        self.confusion_card_f.setMinimumSize(QSize(0, 180))
        self.confusion_card_f.setFrameShape(QFrame.Shape.StyledPanel)

        self.confusion_card_layout = QVBoxLayout(self.confusion_card_f)
        self.confusion_card_layout.setSpacing(0)
        self.confusion_card_layout.setContentsMargins(0, 0, 0, 0)
        self.confusion_card_layout.setObjectName("confusion_card_layout")

        self.confusion_label = ConfusionMatrixLabel(self.confusion_card_f)
        self.confusion_label.setObjectName("confusion_label")
        self.confusion_card_layout.addWidget(self.confusion_label)

        self.confusion_row.addWidget(self.confusion_card_f, 1)

        # 右侧切换按钮组
        self.confusion_btn_layout = QVBoxLayout()
        self.confusion_btn_layout.setSpacing(2)
        self.confusion_btn_layout.setContentsMargins(2, 0, 0, 0)

        self.ConfTrain_pb = self._make_conf_toggle("ConfTrain_pb", "⚒ T", 48)
        self.ConfTrain_pb.setChecked(True)
        self.ConfVal_pb = self._make_conf_toggle("ConfVal_pb", "✓ V", 48)

        self.confusion_btn_layout.addWidget(self.ConfTrain_pb)
        self.confusion_btn_layout.addWidget(self.ConfVal_pb)
        self.confusion_btn_layout.addStretch()

        self.confusion_row.addLayout(self.confusion_btn_layout)
        self.confusion_box_layout.addLayout(self.confusion_row)

        self.confusion_box.content_layout().addWidget(self.confusion_box_f)
        content_layout.addWidget(self.confusion_box)

        # ── 日志区 ──
        self.log_box = CollapsibleBox(title="", parent=self.content_f)
        self.log_box.setObjectName("log_box")
        self.train_log_f = TrainLogWidget()
        self.train_log_f.setObjectName("train_log_f")
        self.train_log_f.setMinimumSize(QSize(0, 220))
        self.log_box.content_layout().addWidget(self.train_log_f)
        content_layout.addWidget(self.log_box)

        # ── 滚动区包裹 ──
        self.content_scroll = QScrollArea(parent)
        self.content_scroll.setObjectName("content_scroll")
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content_scroll.setWidget(self.content_f)

        self.main_layout.addWidget(self.content_scroll)

    # ═════════════════════════════════════════════════
    # 工具方法
    # ═════════════════════════════════════════════════

    @staticmethod
    def _make_action_button(name: str, min_width: int, parent: QWidget) -> QPushButton:
        """创建无边框操作按钮。

        Args:
            name: objectName。
            min_width: 固定宽度，同时作为最小和最大宽度。
            parent: 父控件。
        """
        btn = QPushButton(parent)
        btn.setObjectName(name)
        btn.setMinimumSize(QSize(min_width, 28))
        btn.setMaximumSize(QSize(min_width, 28))
        return btn

    @staticmethod
    def _make_separator(name: str, parent: QWidget) -> QFrame:
        """创建竖线分隔符。

        Args:
            name: objectName。
            parent: 父控件。
        """
        sep = QFrame(parent)
        sep.setObjectName(name)
        sep.setMinimumSize(QSize(1, 18))
        sep.setMaximumSize(QSize(2, 16777215))
        sep.setFrameShape(QFrame.Shape.VLine)
        return sep

    @staticmethod
    def _make_metric_toggle(name: str, label: str, width: int) -> QPushButton:
        """创建指标切换按钮（可选中）。

        Args:
            name: objectName。
            label: 按钮文本。
            width: 固定宽度。

        Returns:
            已配置的 QPushButton。
        """
        btn = QPushButton()
        btn.setObjectName(name)
        btn.setText(label)
        btn.setCheckable(True)
        btn.setFixedSize(QSize(width, 22))
        # 供 QSS 统一套用指标切换外观（含后增的 Acc / IoU）
        btn.setProperty("metricToggle", True)
        return btn

    @staticmethod
    def _make_conf_toggle(name: str, label: str, width: int) -> QPushButton:
        """创建混淆矩阵切换按钮（可选中）。

        Args:
            name: objectName。
            label: 按钮文本。
            width: 固定宽度。

        Returns:
            已配置的 QPushButton。
        """
        btn = QPushButton()
        btn.setObjectName(name)
        btn.setText(label)
        btn.setCheckable(True)
        btn.setFixedSize(QSize(width, 22))
        return btn

    # ═════════════════════════════════════════════════
    # 文本设置
    # ═════════════════════════════════════════════════

    def retranslateUi(self, TrainPanel: QWidget) -> None:
        """设置所有控件的显示文本。

        Args:
            TrainPanel: 顶层容器。
        """
        TrainPanel.setWindowTitle(QCoreApplication.translate("TrainPanel", "训练面板"))
        self.Train_pb.setText(QCoreApplication.translate("TrainPanel", "训练"))
        self.Val_pb.setText(QCoreApplication.translate("TrainPanel", "验证"))
        self.Predict_pb.setText(QCoreApplication.translate("TrainPanel", "预测"))
        self.Export_pb.setText(QCoreApplication.translate("TrainPanel", "导出"))
        self.Train_progress_l.setText(QCoreApplication.translate("TrainPanel", "训练"))
        self.Val_progress_l.setText(QCoreApplication.translate("TrainPanel", "验证"))
        self.val_map_l.setText(QCoreApplication.translate("TrainPanel", "mAP@0.5: -"))
        self.val_precision_l.setText(QCoreApplication.translate("TrainPanel", "Precision: -"))
        self.val_recall_l.setText(QCoreApplication.translate("TrainPanel", "Recall: -"))
        self.val_f1_l.setText(QCoreApplication.translate("TrainPanel", "F1: -"))
        self.val_overkill_l.setText(QCoreApplication.translate("TrainPanel", "过杀率: -"))
        self.val_miss_l.setText(QCoreApplication.translate("TrainPanel", "漏检率: -"))
        self.metrics_box.setTitle(QCoreApplication.translate("TrainPanel", "训练曲线"))
        self.confusion_box.setTitle(QCoreApplication.translate("TrainPanel", "混淆矩阵"))
        self.log_box.setTitle(QCoreApplication.translate("TrainPanel", "训练日志"))
        self.metrics_loss_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "训练损失"),
        )
        self.metrics_val_loss_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "验证损失"),
        )
        self.metrics_precision_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "precision"),
        )
        self.metrics_recall_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "recall"),
        )
        self.metrics_map_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "mAP"),
        )
        self.metrics_rates_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "过杀率/漏检率 (%)"),
        )
        self.metrics_accuracy_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "accuracy"),
        )
        self.metrics_miou_plot.getPlotItem().setTitle(
            QCoreApplication.translate("TrainPanel", "mIoU"),
        )
        self.ConfTrain_pb.setText("⚒ T")
        self.ConfVal_pb.setText("✓ V")
        self.confusion_label.setText("")
