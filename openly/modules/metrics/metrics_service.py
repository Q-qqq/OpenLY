"""指标模块服务 —— 封装指标数据 I/O 和图表视图。

对外唯一接口。外部代码只与 ``MetricsService`` 交互。
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.settings import ExperimentSettings
from openly.modules.metrics.viewmodels.metrics_vm import MetricsViewModel
from openly.modules.metrics.views.metrics_view import MetricsView


class MetricsService(QObject):
    """指标模块对外接口。

    封装指标图表的创建、数据加载、更新和持久化。
    ViewModel 的控件创建逻辑已移至 View 层。
    """

    # ── 对外信号 ──
    metrics_updated = Signal(str, int)  # metric_type, epoch

    def __init__(
        self,
        exp_settings: ExperimentSettings | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._exp_settings = exp_settings
        self._lock = threading.Lock()

        self._vm: MetricsViewModel | None = None
        self._view: MetricsView | None = None

    # ── View 创建 ──

    def create_view(
        self,
        loss_tab,
        pr_tab,
        map_tab,
        confusion_f,
        parent=None,
    ) -> MetricsView:
        """创建指标视图面板。

        Args:
            loss_tab: 损失图表容器 (QWidget)。
            pr_tab: PR 曲线容器。
            map_tab: mAP 图表容器。
            confusion_f: 混淆矩阵容器。
            parent: 父对象。

        Returns:
            MetricsView 实例，可通过 .widget 获取根控件。
        """
        self._vm = MetricsViewModel(
            self._exp_settings,
            loss_tab,
            pr_tab,
            map_tab,
            confusion_f,
            parent,
        )
        self._view = MetricsView(self._vm, parent)
        return self._view

    # ── 数据操作 ──

    def init_metrics(self, confusion_data: list | None = None) -> None:
        if self._vm:
            self._vm.init_metrics(confusion_data)

    def update_loss(self, epoch: int, loss: dict) -> None:
        if self._vm:
            self._vm.update_loss(epoch, loss)
            self.metrics_updated.emit("loss", epoch)

    def update_pr(self, epoch: int, pr: dict) -> None:
        if self._vm:
            self._vm.update_pr(epoch, pr)
            self.metrics_updated.emit("pr", epoch)

    def update_map(self, epoch: int, mAP: dict) -> None:
        if self._vm:
            self._vm.update_map(epoch, mAP)
            self.metrics_updated.emit("map", epoch)

    def update_confusion(self, confusion_matrix, classes: list[str]) -> None:
        if self._vm:
            self._vm.update_confusion(confusion_matrix, classes)

    def update_settings(self, exp_settings: ExperimentSettings) -> None:
        """更新实验设置引用。"""
        self._exp_settings = exp_settings
        if self._vm:
            self._vm.exp_settings = exp_settings

    # ── 持久化（静态方法委托） ──

    @staticmethod
    def save_metrics(epoch: int, metrics: dict, metrics_path: Path) -> None:
        MetricsViewModel._save_metrics(epoch, metrics, metrics_path)
