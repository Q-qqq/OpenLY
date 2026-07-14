"""指标 ViewModel —— 损失/PR/mAP 图表和混淆矩阵显示。

从 ``APP.Ops.plot_metrics.PlotMetrics(QObject)`` 迁移。
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QGridLayout

from ultralytics_old.utils import threaded

from openly.core.observable import Observable
from openly.core.settings import ExperimentSettings
from openly.ui.charts.plot_widget import PgPlotWidget
from openly.ui.widgets.labels import ConfusionMatrixLabel


class MetricsViewModel(Observable):
    """指标 ViewModel —— 管理所有指标图表的更新和持久化。

    每个实验的指标（loss / PR / mAP / confusion matrix）在此统一管理。
    """

    def __init__(
        self,
        exp_settings: ExperimentSettings,
        loss_tab,
        pr_tab,
        map_tab,
        confusion_f,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.exp_settings = exp_settings
        self._lock = threading.Lock()

        # ── 损失图表 ──
        self._loss_layout = QGridLayout(loss_tab)
        self._loss_layout.setObjectName("show_loss_gl")
        self._loss_layout.setSpacing(0)
        self.loss_plot = PgPlotWidget(loss_tab, background=QColor(255, 255, 243, 0))
        self.loss_plot.setObjectName("loss_plot")
        self._loss_layout.addWidget(self.loss_plot, 0, 0, 1, 1)

        # ── PR 图表 ──
        self._pr_layout = QGridLayout(pr_tab)
        self._pr_layout.setObjectName("show_pr_gl")
        self._pr_layout.setSpacing(0)
        self.pr_plot = PgPlotWidget(pr_tab, background=QColor(255, 255, 243, 0))
        self.pr_plot.setObjectName("pr_plot")
        self._pr_layout.addWidget(self.pr_plot, 0, 0, 1, 1)

        # ── mAP 图表 ──
        self._map_layout = QGridLayout(map_tab)
        self._map_layout.setObjectName("show_map_gl")
        self._map_layout.setSpacing(0)
        self.map_plot = PgPlotWidget(map_tab, background=QColor(255, 255, 243, 0))
        self.map_plot.setObjectName("map_plot")
        self._map_layout.addWidget(self.map_plot, 0, 0, 1, 1)

        # ── 混淆矩阵 ──
        self._confusion_layout = QGridLayout(confusion_f)
        self._confusion_layout.setObjectName("show_confusion_gl")
        self._confusion_layout.setSpacing(0)
        self.confusion_label = ConfusionMatrixLabel(confusion_f)
        self.confusion_label.setObjectName("confusion_label")
        self._confusion_layout.addWidget(self.confusion_label, 0, 0, 1, 1)

    # ── 初始化 ──

    def init_metrics(self, confusion_data: list | None = None) -> None:
        """从实验 CSV 文件加载历史指标并初始化图表。

        Args:
            confusion_data: 混淆矩阵数据（可选）。
        """
        self.loss_plot.load_initial_data(self.exp_settings.loss_path)
        self.pr_plot.load_initial_data(self.exp_settings.pr_path)
        self.map_plot.load_initial_data(self.exp_settings.map_path)
        if confusion_data is not None:
            self.update_confusion(confusion_data, [])

    # ── 指标更新 ──

    def update_loss(self, epoch: int, loss: dict) -> None:
        """追加损失数据点。"""
        self._save_metrics(epoch, loss, self.exp_settings.loss_path)
        if epoch == 1:
            self.loss_plot.load_initial_data(self.exp_settings.loss_path)
        else:
            self.loss_plot.addData(epoch, loss)

    def update_pr(self, epoch: int, pr: dict) -> None:
        """追加 PR 曲线数据点。"""
        self._save_metrics(epoch, pr, self.exp_settings.pr_path)
        if epoch == 1:
            self.pr_plot.load_initial_data(self.exp_settings.pr_path)
        else:
            self.pr_plot.addData(epoch, pr)

    def update_map(self, epoch: int, mAP: dict) -> None:
        """追加 mAP 数据点。"""
        self._save_metrics(epoch, mAP, self.exp_settings.map_path)
        if epoch == 1:
            self.map_plot.load_initial_data(self.exp_settings.map_path)
        else:
            self.map_plot.addData(epoch, mAP)

    @threaded
    def update_confusion(self, confusion_matrix, classes: list[str]) -> None:
        """更新混淆矩阵显示（线程安全）。

        Args:
            confusion_matrix: 混淆矩阵数据（list/np.ndarray）。
            classes: 类别名称列表。
        """
        with self._lock:
            if not classes:
                classes_list = list(classes)
            else:
                classes_list = list(classes)

            if not confusion_matrix:
                matrix_data = np.zeros((len(classes_list), len(classes_list))).tolist()
            elif isinstance(confusion_matrix, (list, np.ndarray)):
                matrix_data = self._normalize_confusion(confusion_matrix)

            self.confusion_label.load_confusion_matrix(matrix_data, classes_list)

    def _normalize_confusion(self, confusion_matrix) -> list:
        """规范化混淆矩阵数据。"""
        if isinstance(confusion_matrix, np.ndarray):
            confusion_matrix = confusion_matrix.tolist()
        if isinstance(confusion_matrix[0][0], list):
            # 嵌套列表 = 需要保存到每个图像
            # 此逻辑需要 dataset.saveConfusion，由调用者预处理
            pass
        else:
            self.exp_settings["confusion"] = confusion_matrix
        return confusion_matrix

    # ── 持久化 ──

    @staticmethod
    def _save_metrics(epoch: int, metrics: dict, metrics_path: Path) -> None:
        """将指标数据追加到 CSV 文件。

        Args:
            epoch: 当前 epoch。
            metrics: 指标名 → 值的字典。
            metrics_path: CSV 文件路径。
        """
        keys = list(metrics.keys())
        vals = list(metrics.values())
        n = len(metrics) + 1

        if epoch == 1:
            header = ("%s," * n % tuple(["epoch"] + keys)).rstrip(",") + "\n"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with open(metrics_path, "w") as f:
                f.write(header)

        with open(metrics_path, "a") as f:
            f.write(("%.6g," * n % tuple([epoch] + vals)).rstrip(",") + "\n")
