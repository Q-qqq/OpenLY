"""指标面板 View —— 损失/PR/mAP 图表 + 混淆矩阵。

自包含的指标评估面板，通过 Qt Designer .ui 文件加载静态布局，
在 setupUi 之后动态创建 pyqtgraph 图表控件。
监听 ViewModel Signal 驱动图表更新，VM 不持有任何 widget 引用。
"""

from __future__ import annotations

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGridLayout, QWidget

from openly.modules.training.views import trainQT_ui
from openly.ui.charts.plot_widget import PgPlotWidget
from openly.ui.widgets.labels import ConfusionMatrixLabel


class TrainView(QWidget):
    """指标面板 View —— 自包含的损失/PR/mAP 图表和混淆矩阵面板。

    遵循 MVVM 原则：
    - View 持有所有图表控件（PgPlotWidget / ConfusionMatrixLabel）
    - ViewModel 通过 Signal 发射数据，View 在槽中更新控件
    - ViewModel 不持有任何 widget 引用
    """

    def __init__(self, view_model, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vm = view_model

        # 1. 加载 Designer UI
        self.ui = trainQT_ui.Ui_TrainPanel()
        self.ui.setupUi(self)

        # 2. 动态创建图表控件（View 持有）
        self._loss_plot: PgPlotWidget | None = None
        self._pr_plot: PgPlotWidget | None = None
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

        # ── PR 图表 ──
        pr_layout = QGridLayout(ui.PR_tab)
        pr_layout.setContentsMargins(0, 0, 0, 0)
        pr_layout.setSpacing(0)
        self._pr_plot = PgPlotWidget(ui.PR_tab, background=QColor(255, 255, 243, 0))
        self._pr_plot.setObjectName("pr_plot")
        pr_layout.addWidget(self._pr_plot, 0, 0, 1, 1)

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
        self.ui.Train_close_pb.clicked.connect(self.hide)

        # ── ViewModel Signal → 图表更新 ──
        vm = self.vm
        vm.metrics_init_requested.connect(self._on_metrics_init)
        vm.loss_updated.connect(self._on_loss_updated)
        vm.pr_updated.connect(self._on_pr_updated)
        vm.map_updated.connect(self._on_map_updated)
        vm.confusion_updated.connect(self._on_confusion_updated)

    # ── VM Signal 槽：图表更新 ───────────────────────────

    def _on_metrics_init(self) -> None:
        """从实验 CSV 文件加载历史指标并初始化图表。"""
        exp = self.vm.exp_settings
        if exp is None:
            return
        if self._loss_plot:
            self._loss_plot.load_initial_data(exp.loss_path)
        if self._pr_plot:
            self._pr_plot.load_initial_data(exp.pr_path)
        if self._map_plot:
            self._map_plot.load_initial_data(exp.map_path)

    def _on_loss_updated(self, epoch: int, loss: dict) -> None:
        """更新损失图表。"""
        if self._loss_plot is None:
            return
        if epoch == 1:
            self._loss_plot.load_initial_data(self.vm.exp_settings.loss_path)
        else:
            self._loss_plot.addData(epoch, loss)

    def _on_pr_updated(self, epoch: int, pr: dict) -> None:
        """更新 PR 图表。"""
        if self._pr_plot is None:
            return
        if epoch == 1:
            self._pr_plot.load_initial_data(self.vm.exp_settings.pr_path)
        else:
            self._pr_plot.addData(epoch, pr)

    def _on_map_updated(self, epoch: int, mAP: dict) -> None:
        """更新 mAP 图表。"""
        if self._map_plot is None:
            return
        if epoch == 1:
            self._map_plot.load_initial_data(self.vm.exp_settings.map_path)
        else:
            self._map_plot.addData(epoch, mAP)

    def _on_confusion_updated(self, matrix_data, classes: list[str]) -> None:
        """更新混淆矩阵显示。"""
        if self._confusion_label:
            self._confusion_label.load_confusion_matrix(matrix_data, classes)
