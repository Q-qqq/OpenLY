"""训练 ViewModel —— 将 TrainModel 事件桥接到 Qt，管理指标数据。

监听 ``TrainModel`` 信号，桥接到 Qt 控件。
管理指标数据（loss / PR / mAP / confusion matrix）的 CSV 持久化和 Signal 通知。
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal
from ultralytics_old.utils import threaded

from openly.core.observable import Observable
from openly.modules.training.models.train_model import TrainModel


class TrainingViewModel(Observable):
    """训练/验证/预测/导出的 ViewModel。

    桥接 ``TrainModel`` 信号到 Qt 信号，
    管理指标数据的 CSV 持久化，通过 Signal 通知 View 更新图表。

    项目路径和实验名称通过 ``set_project`` / ``set_experiment`` 注入，
    与 ``TrainModel`` 保持一致的接口风格。
    """

    # ── 训练进度信号 ──
    progress_updated = Signal(int, str)
    training_finished = Signal()
    error_occurred = Signal(str)

    # ── 指标数据信号（View 监听以更新图表控件） ──
    loss_updated = Signal(int, object)       # epoch, loss_dict
    pr_updated = Signal(int, object)         # epoch, pr_dict
    map_updated = Signal(int, object)        # epoch, map_dict
    confusion_updated = Signal(object, list)  # matrix, classes
    metrics_init_requested = Signal()         # 请求 View 从 CSV 加载历史数据

    def __init__(
        self,
        train_model: TrainModel | None = None,
        parent: QObject | None = None,
    ) -> None:
        """初始化训练 ViewModel。

        Args:
            train_model: TrainModel 子类实例（如 YoloModel）。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._model = train_model
        self._lock = threading.Lock()

        # 内部状态（由 set_project / set_experiment 注入）
        self._proj_path: str = ""
        self._exp_name: str = ""

    # ═══════════════════════════════════════════════════════
    # 依赖注入
    # ═══════════════════════════════════════════════════════

    def set_project(self, proj_path: str, task: str = "detect") -> None:
        """注入项目路径和任务类型，计算项目相关派生路径。

        Args:
            proj_path: 项目根目录路径。
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。
        """
        self._proj_path = proj_path
        self._task = task

    def set_experiment(self, exp_name: str) -> None:
        """注入实验名称，计算实验相关派生路径。

        Args:
            exp_name: 实验名称。
        """
        self._exp_name = exp_name

    # ═══════════════════════════════════════════════════════
    # 路径属性
    # ═══════════════════════════════════════════════════════

    @property
    def _exp_dir(self) -> Path:
        """实验目录路径。"""
        return Path(self._proj_path) / "experiments" / self._exp_name

    @property
    def _loss_path(self) -> Path:
        """损失 CSV 路径。"""
        return self._exp_dir / "metrics" / "loss.csv"

    @property
    def _pr_path(self) -> Path:
        """PR 曲线 CSV 路径。"""
        return self._exp_dir / "metrics" / "PR.csv"

    @property
    def _map_path(self) -> Path:
        """mAP CSV 路径。"""
        return self._exp_dir / "metrics" / "map.csv"

    # ═══════════════════════════════════════════════════════
    # Model 信号接线
    # ═══════════════════════════════════════════════════════

    def connect_model(self) -> None:
        """连接 ``TrainModel`` 信号到内部指标更新方法。

        应在 ``set_project`` / ``set_experiment`` 之后调用。
        将 Model 的训练/验证信号桥接到 ViewModel 的指标持久化和通知逻辑。
        """
        if self._model is None:
            return

        model = self._model

        # epoch 完成 → 持久化 loss / mAP 并发射信号
        model.training_epoch_finished.connect(self._on_epoch_finished)

        # 训练结束 → 提取混淆矩阵
        model.training_finished.connect(self._on_training_finished)

        # 验证结束 → 提取 PR 分量
        model.val_finished.connect(self._on_val_finished)

        # 转发进度信号
        model.progress_updated.connect(self.progress_updated)

        # 从历史 CSV 加载初始化图表
        self.init_metrics()

    # ═══════════════════════════════════════════════════════
    # Model 信号槽（指标分发）
    # ═══════════════════════════════════════════════════════

    def _on_epoch_finished(self, epoch: int, metrics: dict) -> None:
        """epoch 完成 → 提取 loss / mAP / PR 并分发到对应更新方法。

        Args:
            epoch: 当前 epoch 编号。
            metrics: Model 返回的指标字典。
        """
        # 提取 loss 分量（key 含 'loss' 的项）
        loss_data = {k: v for k, v in metrics.items()
                     if "loss" in k.lower()}
        if loss_data:
            self.update_loss(epoch, loss_data)

        # 提取 mAP 分量（key 含 'map' 的项）
        map_data = {k: v for k, v in metrics.items()
                    if "map" in k.lower()}
        if map_data:
            self.update_map(epoch, map_data)

        # 提取 PR 分量（precision / recall / mAP）
        pr_data = {k: v for k, v in metrics.items()
                   if any(kw in k.lower() for kw in
                          ("precision", "recall", "map"))}
        if pr_data:
            self.update_pr(epoch, pr_data)

    def _on_val_finished(self, metrics: dict) -> None:
        """验证完成 → 提取 PR 相关指标并更新图表。

        Args:
            metrics: Model 返回的验证指标字典。
        """
        pr_data = {k: v for k, v in metrics.items()
                   if any(kw in k.lower() for kw in
                          ("precision", "recall", "map"))}
        if pr_data:
            self.update_pr(0, pr_data)

    def _on_training_finished(self, metrics: dict) -> None:
        """训练完成 → 提取混淆矩阵并发射训练结束信号。

        Args:
            metrics: Model 返回的最终指标字典。
        """
        confusion = metrics.get("confusion_matrix")
        if confusion is not None:
            self.update_confusion(confusion, [])
        self.training_finished.emit()

    # ═══════════════════════════════════════════════════════
    # 指标初始化
    # ═══════════════════════════════════════════════════════

    def init_metrics(self, confusion_data: list | None = None) -> None:
        """通知 View 从 CSV 加载历史指标并初始化图表。

        Args:
            confusion_data: 混淆矩阵数据（可选）。
        """
        if not self._exp_name:
            return
        self.metrics_init_requested.emit()
        if confusion_data is not None:
            self.update_confusion(confusion_data, [])

    # ═══════════════════════════════════════════════════════
    # 指标更新（持久化 → 发射 Signal 通知 View）
    # ═══════════════════════════════════════════════════════

    def update_loss(self, epoch: int, loss: dict) -> None:
        """持久化损失数据并通知 View 更新图表。

        Args:
            epoch: 当前 epoch。
            loss: 损失名 → 值的字典。
        """
        if not self._exp_name:
            return
        self._save_metrics(epoch, loss, self._loss_path)
        self.loss_updated.emit(epoch, loss)

    def update_pr(self, epoch: int, pr: dict) -> None:
        """持久化 PR 数据并通知 View 更新图表。

        Args:
            epoch: 当前 epoch。
            pr: PR 指标名 → 值的字典。
        """
        if not self._exp_name:
            return
        self._save_metrics(epoch, pr, self._pr_path)
        self.pr_updated.emit(epoch, pr)

    def update_map(self, epoch: int, mAP: dict) -> None:
        """持久化 mAP 数据并通知 View 更新图表。

        Args:
            epoch: 当前 epoch。
            mAP: mAP 指标名 → 值的字典。
        """
        if not self._exp_name:
            return
        self._save_metrics(epoch, mAP, self._map_path)
        self.map_updated.emit(epoch, mAP)

    @threaded
    def update_confusion(self, confusion_matrix, classes: list[str]) -> None:
        """规范化混淆矩阵数据并通知 View 更新显示（线程安全）。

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

            self.confusion_updated.emit(matrix_data, classes_list)

    # ═══════════════════════════════════════════════════════
    # 工具方法
    # ═══════════════════════════════════════════════════════

    def _normalize_confusion(self, confusion_matrix) -> list:
        """规范化混淆矩阵数据。"""
        if isinstance(confusion_matrix, np.ndarray):
            confusion_matrix = confusion_matrix.tolist()
        if isinstance(confusion_matrix[0][0], list):
            # 嵌套列表 = 需要保存到每个图像
            # 此逻辑需要 dataset.saveConfusion，由调用者预处理
            pass
        else:
            self._confusion = confusion_matrix
        return confusion_matrix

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
