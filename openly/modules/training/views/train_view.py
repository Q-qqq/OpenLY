"""训练面板 View —— 科技感指标监控面板。

遵循 MVVM 原则：
- View 持有所有控件和图表
- ViewModel 通过 Signal 发射数据，View 在槽中更新控件
- ViewModel 不持有任何 widget 引用

UI 由 trainQT_ui.py 纯代码构建。
"""

from __future__ import annotations

from PySide6.QtWidgets import QButtonGroup, QPushButton, QWidget

from openly.modules.training.views import trainQT_ui
from openly.modules.training.viewmodels.training_vm import TrainingViewModel


class TrainView(QWidget):
    """训练面板 View —— 自包含的指标监控面板。

    指标区使用 QStackedWidget 容纳 4 个 PgPlotWidget（loss/precision/recall/mAP），
    通过右侧按钮切换显示，QButtonGroup 保证互斥。
    """

    def __init__(
        self,
        view_model: TrainingViewModel,
        parent: QWidget | None = None,
    ) -> None:
        """初始化训练面板 View。

        Args:
            view_model: 训练 ViewModel 实例。
            parent: 父控件。
        """
        super().__init__(parent)
        self.vm: TrainingViewModel = view_model

        # 1. 构建 UI
        self.ui = trainQT_ui.Ui_TrainPanel()
        self.ui.setupUi(self)

        # 2. 连接信号
        self._connect()

        # 3. 加载混淆矩阵初始状态
        self._on_conf_nav_toggled()

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """UI 控件 → View 逻辑；ViewModel Signal → View 更新。"""
        ui = self.ui
        vm = self.vm

        # ── 操作按钮 → VM ──
        ui.Train_pb.clicked.connect(vm.train)
        ui.Val_pb.clicked.connect(vm.val)
        ui.Predict_pb.clicked.connect(vm.predict)
        ui.Export_pb.clicked.connect(vm.export)

        # ── ViewModel Signal → 指标曲线更新 ──
        vm.metrics_init_requested.connect(self._on_metrics_init)
        vm.loss_updated.connect(self._on_loss_updated)
        vm.precision_updated.connect(self._on_precision_updated)
        vm.recall_updated.connect(self._on_recall_updated)
        vm.map_updated.connect(self._on_map_updated)

        # ── ViewModel Signal → 进度条 ──
        vm.progress_updated.connect(self._on_train_progress)
        if hasattr(vm, 'val_progress_updated'):
            vm.val_progress_updated.connect(self._on_val_progress)

        # ── ViewModel Signal → 混淆矩阵 ──
        vm.confusion_updated.connect(self._on_confusion_updated)

        # ── ViewModel Signal → 日志 ──
        if hasattr(vm, 'log_message'):
            vm.log_message.connect(self._on_log_message)

        # ── 混淆矩阵切换按钮 ──
        ui.ConfTrain_pb.toggled.connect(self._on_conf_nav_toggled)
        ui.ConfVal_pb.toggled.connect(self._on_conf_nav_toggled)

        # ── 指标切换按钮组（QButtonGroup 互斥） ──
        self._metrics_btn_group = QButtonGroup(self)
        self._metrics_btn_group.setExclusive(True)
        self._metrics_btn_group.addButton(ui.metrics_loss_pb, 0)
        self._metrics_btn_group.addButton(ui.metrics_precision_pb, 1)
        self._metrics_btn_group.addButton(ui.metrics_recall_pb, 2)
        self._metrics_btn_group.addButton(ui.metrics_map_pb, 3)
        self._metrics_btn_group.buttonClicked.connect(self._on_metric_switched)

    # ═══════════════════════════════════════════════════════
    # 指标切换
    # ═══════════════════════════════════════════════════════

    def _on_metric_switched(self, btn: QPushButton) -> None:
        """指标切换按钮点击 → QStackedWidget 切换页面。

        QButtonGroup 保证互斥，buttonClicked 仅在按钮被选中时触发。
        """
        self.ui.metrics_stacked.setCurrentIndex(
            self._metrics_btn_group.id(btn)
        )

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：指标初始化
    # ═══════════════════════════════════════════════════════

    def _on_metrics_init(
        self,
        loss_data: dict,
        map_data: dict,
        precision_data: dict,
        recall_data: dict,
        confusion: dict | None,
    ) -> None:
        """从 VM 获取历史指标并初始化各指标图表。"""
        self.ui.metrics_loss_plot.load_data(loss_data)
        self.ui.metrics_precision_plot.load_data(precision_data)
        self.ui.metrics_recall_plot.load_data(recall_data)
        self.ui.metrics_map_plot.load_data(map_data)

        if confusion is not None:
            self.ui.confusion_label.load_confusion_matrix(
                confusion.get("matrix", []),
                confusion.get("names", []),
            )

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：实时指标更新
    # ═══════════════════════════════════════════════════════

    def _on_loss_updated(self, epoch: int, loss: dict[str, float]) -> None:
        self.ui.metrics_loss_plot.add_data(epoch, loss)

    def _on_precision_updated(self, epoch: int, precision: dict[str, float]) -> None:
        self.ui.metrics_precision_plot.add_data(epoch, precision)

    def _on_recall_updated(self, epoch: int, recall: dict[str, float]) -> None:
        self.ui.metrics_recall_plot.add_data(epoch, recall)

    def _on_map_updated(self, epoch: int, mAP: dict[str, float]) -> None:
        self.ui.metrics_map_plot.add_data(epoch, mAP)

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：进度条
    # ═══════════════════════════════════════════════════════

    def _on_train_progress(
        self, current: int, total: int, remaining: str,
    ) -> None:
        """训练进度更新 → 训练进度条。"""
        bar = self.ui.Train_progressbar
        bar.setMaximum(max(total, 1))
        bar.setValue(current)

        suffix = f"  剩余 {remaining}" if remaining and remaining != "-:-:-" else ""
        bar.setFormat(f"{current}/{total}{suffix}  %p%")

    def _on_val_progress(self, current: int, total: int) -> None:
        """验证进度更新 → 验证进度条。"""
        bar = self.ui.Val_progressbar
        bar.setMaximum(max(total, 1))
        bar.setValue(current)
        bar.setFormat(f"{current}/{total}  %p%")

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：混淆矩阵
    # ═══════════════════════════════════════════════════════

    def _on_confusion_updated(self, confusion: dict) -> None:
        """更新混淆矩阵显示。

        Args:
            confusion: {"names": [类别名称列表], "matrix": [[...], ...]}
        """
        self.ui.confusion_label.load_confusion_matrix(
            confusion.get("matrix", []),
            confusion.get("names", []),
        )

    def _on_conf_nav_toggled(self) -> None:
        """混淆矩阵训练集/验证集切换按钮互斥。"""
        ui = self.ui
        if ui.ConfTrain_pb.isChecked():
            ui.ConfVal_pb.setChecked(False)
        elif ui.ConfVal_pb.isChecked():
            ui.ConfTrain_pb.setChecked(False)
        if not ui.ConfTrain_pb.isChecked() and not ui.ConfVal_pb.isChecked():
            ui.ConfTrain_pb.setChecked(True)

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：日志
    # ═══════════════════════════════════════════════════════

    def _on_log_message(self, level: str, message: str) -> None:
        """日志消息 → 终端日志控件。"""
        self.ui.train_log_f.append(level, message)
