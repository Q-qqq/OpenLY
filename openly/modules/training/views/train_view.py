"""指标面板 View —— 损失/PR/mAP 图表 + 混淆矩阵。

自包含的指标评估面板，通过 Qt Designer .ui 文件加载静态布局，
在 setupUi 之后动态创建 pyqtgraph 图表控件。
监听 ViewModel Signal 驱动图表更新，VM 不持有任何 widget 引用。
"""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGridLayout, QWidget

from openly.modules.training.views import trainQT_ui
from openly.modules.training.viewmodels.training_vm import TrainingViewModel
from openly.ui.charts.plot_widget import PgPlotWidget
from openly.ui.widgets.labels import ConfusionMatrixLabel


class TrainView(QWidget):
    """指标面板 View —— 自包含的损失/PR/mAP 图表和混淆矩阵面板。

    遵循 MVVM 原则：
    - View 持有所有图表控件（PgPlotWidget / ConfusionMatrixLabel）
    - ViewModel 通过 Signal 发射数据，View 在槽中更新控件
    - ViewModel 不持有任何 widget 引用
    """

    def __init__(self, view_model: TrainingViewModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vm: TrainingViewModel = view_model

        # 1. 加载 Designer UI
        self.ui = trainQT_ui.Ui_TrainPanel()
        self.ui.setupUi(self)

        # 2. 动态创建图表控件（View 持有）
        self._loss_plot: PgPlotWidget | None = None
        self._precision_plot: PgPlotWidget | None = None
        self._recall_plot: PgPlotWidget | None = None
        self._map_plot: PgPlotWidget | None = None
        self._confusion_label: ConfusionMatrixLabel | None = None
        self._create_charts()

        # 3. 连接信号
        self._connect()

    # ── 图表创建 ─────────────────────────────────────────

    def _create_charts(self) -> None:
        """在 Designer 提供的容器中创建 pyqtgraph 图表控件。"""
        ui = self.ui

        # ── Loss 图表 ──
        loss_layout = QGridLayout(ui.Loss_tab)
        loss_layout.setContentsMargins(0, 0, 0, 0)
        loss_layout.setSpacing(0)
        self._loss_plot = PgPlotWidget(ui.Loss_tab, background=QColor(255, 255, 243, 0))
        self._loss_plot.setObjectName("loss_plot")
        loss_layout.addWidget(self._loss_plot, 0, 0, 1, 1)

        # ── Precision 图表 ──
        precision_layout = QGridLayout(ui.Precision_tab)
        precision_layout.setContentsMargins(0, 0, 0, 0)
        precision_layout.setSpacing(0)
        self._precision_plot = PgPlotWidget(ui.Precision_tab, background=QColor(255, 255, 243, 0))
        self._precision_plot.setObjectName("precision_plot")
        precision_layout.addWidget(self._precision_plot, 0, 0, 1, 1)

        # ── Recall 图表 ──
        recall_layout = QGridLayout(ui.Recall_tab)
        recall_layout.setContentsMargins(0, 0, 0, 0)
        recall_layout.setSpacing(0)
        self._recall_plot = PgPlotWidget(ui.Recall_tab, background=QColor(255, 255, 243, 0))
        self._recall_plot.setObjectName("recall_plot")
        recall_layout.addWidget(self._recall_plot, 0, 0, 1, 1)

        # ── mAP 图表 ──
        map_layout = QGridLayout(ui.Map_tab)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.setSpacing(0)
        self._map_plot = PgPlotWidget(ui.Map_tab, background=QColor(255, 255, 243, 0))
        self._map_plot.setObjectName("map_plot")
        map_layout.addWidget(self._map_plot, 0, 0, 1, 1)

        # ── 混淆矩阵 ──
        confusion_layout = QGridLayout(ui.Show_confusion_f)
        confusion_layout.setContentsMargins(0, 0, 0, 0)
        confusion_layout.setSpacing(0)
        self._confusion_label = ConfusionMatrixLabel(ui.Show_confusion_f)
        self._confusion_label.setObjectName("confusion_label")
        confusion_layout.addWidget(self._confusion_label, 0, 0, 1, 1)

    # ── 信号连接 ─────────────────────────────────────────

    def _connect(self) -> None:
        """UI 控件 → View 逻辑；ViewModel Signal → View 更新。"""
        # ── UI 控件 ──
        self.ui.Train_pb.clicked.connect(self.vm.train)
        self.ui.Val_pb.clicked.connect(self.vm.val)
        self.ui.Predict_pb.clicked.connect(self.vm.predict)
        self.ui.Export_pb.clicked.connect(self.vm.export)

        # ── ViewModel Signal → 图表更新 ──
        vm = self.vm
        vm.metrics_init_requested.connect(self._on_metrics_init)
        vm.loss_updated.connect(self._on_loss_updated)
        vm.precision_updated.connect(self._on_precision_updated)
        vm.recall_updated.connect(self._on_recall_updated)
        vm.map_updated.connect(self._on_map_updated)
        vm.confusion_updated.connect(self._on_confusion_updated)

    # ── VM Signal 槽：图表更新 ───────────────────────────

    def _on_metrics_init(self, loss_data: dict, map_data: dict, precision_data: dict, recall_data: dict, confusion) -> None:
        """从 VM 获取历史指标并初始化图表。

        Args:
            loss_data: {epoch: {loss_name: value, ...}}
            map_data: {epoch: {map_name: value, ...}}
            precision_data: {epoch: {precision_name: value, ...}}
            recall_data: {epoch: {recall_name: value, ...}}
            confusion: 混淆矩阵数据或 None。
        """
        if self._loss_plot:
            self._loss_plot.load_data(loss_data)
        if self._precision_plot:
            self._precision_plot.load_data(precision_data)
        if self._recall_plot:
            self._recall_plot.load_data(recall_data)
        if self._map_plot:
            self._map_plot.load_data(map_data)
        if confusion is not None and self._confusion_label:
            matrix = confusion.get("matrix", [])
            names = confusion.get("names", [])
            self._confusion_label.load_confusion_matrix(matrix, names)

    def _on_loss_updated(self, epoch: int, loss: dict) -> None:
        """更新损失图表。"""
        if self._loss_plot is not None:
            self._loss_plot.addData(epoch, loss)

    def _on_precision_updated(self, epoch: int, precision: dict) -> None:
        """更新 precision 图表。"""
        if self._precision_plot is not None:
            self._precision_plot.addData(epoch, precision)

    def _on_recall_updated(self, epoch: int, recall: dict) -> None:
        """更新 recall 图表。"""
        if self._recall_plot is not None:
            self._recall_plot.addData(epoch, recall)

    def _on_map_updated(self, epoch: int, mAP: dict) -> None:
        """更新 mAP 图表。"""
        if self._map_plot is not None:
            self._map_plot.addData(epoch, mAP)

    def _on_confusion_updated(self, confusion: dict) -> None:
        """更新混淆矩阵显示。

        Args:
            confusion: {"names": [类别名称列表], "matrix": [[...], ...]}
        """
        if self._confusion_label:
            self._confusion_label.load_confusion_matrix(
                confusion.get("matrix", []),
                confusion.get("names", []),
            )
