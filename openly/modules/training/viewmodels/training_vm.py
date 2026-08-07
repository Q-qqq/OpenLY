"""训练 ViewModel —— 将 TrainModel 事件桥接到 Qt，管理指标数据。

监听 ``TrainModel`` 信号，桥接到 Qt 控件。
管理指标数据（loss / PR / mAP / confusion matrix）的 CSV 持久化和 Signal 通知。
"""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QObject, Signal
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.yolo.ultralytics.utils import threaded

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.ui.framework.dialogs import MessageDialog
from openly.modules.training.models import YoloModel, create_yolo_trainer
from openly.share.enums.models import ModelType


class TrainingViewModel(Observable):
    """训练/验证/预测/导出的 ViewModel。

    桥接 ``TrainModel`` 信号到 Qt 信号，
    管理指标数据的 CSV 持久化，通过 Signal 通知 View 更新图表。

    在 ``on_project_loaded`` 中根据任务类型创建对应的 ``YoloModel`` 子类实例，
    与 ``TrainModel`` 保持一致的接口风格。
    """

    # ── 训练进度信号 ──
    progress_updated = Signal(int, int, str)  # current, total, remaining_time (H:M:S)
    training_finished = Signal()
    error_occurred = Signal(str)

    # ── 等级变化信号 ──
    level_changed = Signal(str)

    # ── 指标数据信号（View 监听以更新图表控件） ──
    loss_updated = Signal(int, dict)                # epoch, loss_dict
    precision_updated = Signal(int, dict)           # epoch, precision_dict
    recall_updated = Signal(int, dict)              # epoch, recall_dict
    map_updated = Signal(int, dict)                 # epoch, map_dict
    confusion_updated = Signal(dict)                # {"names": [...], "matrix": [[...]]}
    metrics_init_requested = Signal(dict, dict, dict, dict, dict)  # loss, map, precision, recall, confusion

    # ── 验证进度信号 ──
    val_progress_updated = Signal(int, int)  # current, total

    # ── 日志信号 ──
    log_message = Signal(str, str)  # level, message

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化训练 ViewModel。

        ``TrainModel`` 实例在 ``set_project`` 中根据任务类型延迟创建。

        Args:
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._model: TrainModel  = None
        self._task: str = "detect"
        self._level: str = ""

        # 进度跟踪状态
        self._epoch_num: int = 0
        self._batches_per_epoch: int = 0
        self._val_batch_num: int = 0
        self._predict_total: int = 0

        # 剩余时间跟踪状态
        self._current_epoch: int = 0
        self._cycle_start_time: float = 0.0  # 当前周期起始时间
        self._train_time: float = 0.0        # 当前周期训练阶段耗时（秒）
        self._last_cycle_time: float = 0.0   # 上一完整周期耗时（训练+验证，若无验证则为纯训练）
        self._left_time: str = "-:-:-"
        self._is_training: bool = False

        # 混淆矩阵存储（训练集/验证集，按 epoch 索引）
        self._confusions: dict[str, dict] = {}

    # ═══════════════════════════════════════════════════════
    # 依赖注入
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(
        self,
        task: str = "detect",
        model: ModelType = ModelType.YOLO,
    ) -> None:
        """根据任务类型创建对应的 ``YoloModel`` 子类实例。

        根据 ``model`` 参数选择模型系列，根据 ``task`` 参数选择任务训练器。

        Args:
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。
            model: 模型系列类型（默认 YOLO）。
        """
        if model == ModelType.YOLO:
            self._model = create_yolo_trainer(task)
        self._task = task
        self.connect_model()  # 连接 Model 信号到 ViewModel

    def on_experiment_loaded(self, level: str = "") -> None:
        """注入经验等级 → 透传至 TrainModel 并加载历史指标。

        Args:
            level: 初始经验等级（初级/中级/高级）。
        """
        if self._model is not None:
            self._level = level
            self._model.on_experiment_loaded()

    # ═══════════════════════════════════════════════════════
    # 训练/验证/预测/导出操作
    # ═══════════════════════════════════════════════════════

    # ── 参数配置对话框辅助方法 ──

    def _show_param_dialog(self, param_group: str) -> bool:
        """弹出参数配置对话框，确认后保存参数。

        Args:
            param_group: 参数分组（train/val/predict/export）。

        Returns:
            True 表示用户确认，False 表示取消。
        """
        from openly.modules.training.viewmodels.param_schema_vm import ParamSchemaViewModel
        from openly.modules.training.views.ParameSchemaDialog import ParamSchemaDialog

        vm = ParamSchemaViewModel(
            self._model.param_schema,
            param_group=param_group,
            task=self._task,
            level=self._level,
        )
        dialog = ParamSchemaDialog(vm)
        if dialog.exec():
            if vm.level != self._level:
                self._level = vm.level
                self.level_changed.emit(self._level)
            self._model.save_params()
            return True
        return False

    def train(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行训练。"""
        if self._model is None:
            return
        if self._is_training:
            LOGGER.warning("训练已在运行中，忽略重复点击")
            MessageDialog.warning(self.parent(), "操作失败", "训练已在运行中，请等待当前训练完成")
            return
        if self._show_param_dialog("train"):
            LOGGER.info(f"开始训练 task={self._task} level={self._level}")
            self._model.train()

    def val(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行验证。"""
        if self._model is None:
            return
        if self._show_param_dialog("val"):
            LOGGER.info(f"开始验证 task={self._task}")
            self._model.val()

    def predict(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行预测。"""
        if self._model is None:
            return
        if self._show_param_dialog("predict"):
            LOGGER.info(f"开始预测 task={self._task}")
            self._model.predict()

    def export(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行导出。"""
        if self._model is None:
            return
        if self._show_param_dialog("export"):
            LOGGER.info(f"开始导出 task={self._task}")
            self._model.export()

    # ═══════════════════════════════════════════════════════
    # Model 信号接线
    # ═══════════════════════════════════════════════════════

    def connect_model(self) -> None:
        """连接 ``TrainModel`` 信号到内部指标更新方法。

        应在 ``on_project_loaded`` / ``on_experiment_loaded`` 之后调用。
        将 Model 的训练/验证信号桥接到 ViewModel 的指标持久化和通知逻辑。
        """
        if self._model is None:
            return

        model = self._model

        # 训练生命周期
        model.training_started.connect(self._on_training_started)
        model.training_batch_finished.connect(self._on_training_batch_finished)
        model.training_epoch_finished.connect(self._on_train_epoch_finished)
        model.training_finished.connect(self._on_training_finished)
        model.training_interrupted.connect(self._on_training_interrupted)

        # 验证生命周期
        model.val_started.connect(self._on_val_started)
        model.val_batch_finished.connect(self._on_val_batch_finished)
        model.val_finished.connect(self._on_val_finished)
        model.val_interrupted.connect(self._on_val_interrupted)

        # 预测生命周期
        model.predict_started.connect(self._on_predict_started)
        model.predict_image_finished.connect(self._on_predict_image_finished)
        model.predict_interrupted.connect(self._on_predict_interrupted)

        # 导出生命周期
        model.export_interrupted.connect(self._on_export_interrupted)

        # 从历史 CSV 加载初始化图表
        self.init_metrics()

        # ── 日志桥接：SignalLogHandler → log_message 信号 ──
        from openly.share import signal_log_handler
        signal_log_handler.log_emitted.connect(
            lambda level, msg, _ts: self.log_message.emit(level, msg)
        )

    # ═══════════════════════════════════════════════════════
    # 指标初始化
    # ═══════════════════════════════════════════════════════

    def init_metrics(self) -> None:
        """从 Model 读取历史指标并通知 View 初始化图表。

        Args:
            confusion_data: 混淆矩阵数据（可选）。
        """
        self.metrics_init_requested.emit(
            self._model.loss,
            self._model.metrics.get("map", {}),
            self._model.metrics.get("precision", {}),
            self._model.metrics.get("recall", {}),
            self._model.confusion,
        )

    # ═══════════════════════════════════════════════════════
    # Model 信号槽
    # ═══════════════════════════════════════════════════════

    # ── 训练信号槽 ──
    def _on_training_started(self, epoch_num: int) -> None:
        """训练开始 → 记录总 epoch 数并初始化时间跟踪。"""
        self._epoch_num = epoch_num
        self._batches_per_epoch = 0
        self._current_epoch = 0
        self._cycle_start_time = time.time()
        self._left_time = "-:-:-"
        self._is_training = True

    def _on_training_batch_finished(self, epoch_index: int, batch_index: int, losses: dict) -> None:
        """每个 batch 完成 → 发射进度。

        进度计算：当前 batch（跨 epoch 累积） / 总 batch 数。
        剩余时间基于每个 epoch 的实际耗时估算。
        """
        # 动态跟踪每个 epoch 的 batch 数
        batches = batch_index + 1
        if batches > self._batches_per_epoch:
            self._batches_per_epoch = batches

        if self._batches_per_epoch > 0 and self._epoch_num > 0:
            current = epoch_index * self._batches_per_epoch + batches
            total = self._epoch_num * self._batches_per_epoch
            self.progress_updated.emit(current, total, self._left_time)
            
    def _on_train_epoch_finished(self, epoch: int) -> None:
        """训练 epoch 完成 → 记录训练耗时、更新剩余时间、读取 loss。

        记录训练阶段的耗时并重置时钟，以开始测量验证阶段。
        剩余时间使用上一周期的完整耗时（含验证）估算；
        若为首个 epoch 则使用当前训练耗时。

        若本轮未执行验证，下一轮 ``_on_train_epoch_finished``
        将使用纯训练耗时作为周期时间。

        Args:
            epoch: 当前 epoch 编号。
        """
        if self._model is None:
            return

        # ── 记录训练阶段耗时，重置时钟开始测量验证 ──
        t = time.time()
        self._train_time = t - self._cycle_start_time
        self._cycle_start_time = t
        self._current_epoch = epoch

        # 首个 epoch 用训练耗时初始化；后续用上一完整周期耗时
        if self._last_cycle_time == 0.0:
            self._last_cycle_time = self._train_time

        self._update_left_time()

        loss_data = self._model.loss.get(epoch, {})
        if loss_data:
            self.loss_updated.emit(epoch, loss_data)

    def _on_training_finished(self) -> None:
        """训练完成。"""
        if self._model is None:
            return
        self._is_training = False
        LOGGER.info(f"训练完成 task={self._task} epochs={self._current_epoch}")
        self.training_finished.emit()

    # ── 验证信号槽 ──
    def _on_val_started(self, batch_num: int) -> None:
        """验证开始 → 记录总 batch 数。"""
        self._val_batch_num = batch_num

    def _on_val_batch_finished(self, batch_index: int, metrics: dict) -> None:
        """验证 batch 完成 → 发射进度。"""
        if self._val_batch_num > 0:
            suffix = self._left_time if self._is_training else ""
            self.progress_updated.emit(batch_index + 1, self._val_batch_num, suffix)
            self.val_progress_updated.emit(batch_index + 1, self._val_batch_num)

    def _on_val_finished(self) -> None:
        """验证完成 → 合并训练+验证为完整周期、读取 mAP / PR 并通知 View。

        将验证阶段耗时合并到训练耗时中，形成完整周期时间。
        若本轮未执行验证，此方法不会被调用，
        ``_last_cycle_time`` 保持为 ``_on_train_epoch_finished`` 中设置的纯训练时间。
        """
        if self._model is None:
            return

        # ── 合并验证耗时，形成完整周期（训练 + 验证） ──
        t = time.time()
        self._last_cycle_time = self._train_time + (t - self._cycle_start_time)
        self._cycle_start_time = t
        self._update_left_time()

        epoch = self._current_epoch
        m = self._model.metrics
        map_data = m.get("map", {}).get(epoch, {})
        if map_data:
            self.map_updated.emit(epoch, map_data)
        precision_data = m.get("precision", {}).get(epoch, {})
        if precision_data:
            self.precision_updated.emit(epoch, precision_data)
        recall_data = m.get("recall", {}).get(epoch, {})
        if recall_data:
            self.recall_updated.emit(epoch, recall_data)

        # ── 存储混淆矩阵（验证集） ──
        if self._model.confusion:
            key = f"val_{epoch}"
            self._confusions[key] = self._model.confusion
            self.confusion_updated.emit(self._model.confusion)

    # ── 剩余时间计算 ──

    def _update_left_time(self) -> None:
        """根据上一完整周期耗时更新剩余时间字符串。

        剩余时间 = 剩余 epoch 数 × 上一完整周期耗时。
        首个 epoch 完成前 ``_last_cycle_time`` 为 0，显示 "-:-:-"。
        """
        if self._last_cycle_time <= 0:
            return
        left_epochs = self._epoch_num - self._current_epoch
        total_seconds = left_epochs * self._last_cycle_time
        h = math.floor(total_seconds / 3600)
        m = math.floor((total_seconds - h * 3600) / 60)
        s = math.floor(total_seconds - h * 3600 - m * 60)
        self._left_time = f"{h}:{m}:{s}"

    # ── 中断槽（日志 + 弹窗 + 信号） ──

    def _on_training_interrupted(self, msg: str) -> None:
        LOGGER.error(f"训练中断: {msg}")
        self.error_occurred.emit(msg)
        MessageDialog.critical(self.parent(), "训练中断", msg)

    def _on_val_interrupted(self, msg: str) -> None:
        LOGGER.error(f"验证中断: {msg}")
        self.error_occurred.emit(msg)
        MessageDialog.critical(self.parent(), "验证中断", msg)

    def _on_predict_interrupted(self, msg: str) -> None:
        LOGGER.error(f"预测中断: {msg}")
        self.error_occurred.emit(msg)
        MessageDialog.critical(self.parent(), "预测中断", msg)

    def _on_export_interrupted(self, msg: str) -> None:
        LOGGER.error(f"导出中断: {msg}")
        self.error_occurred.emit(msg)
        MessageDialog.critical(self.parent(), "导出中断", msg)

    # ── 预测信号槽 ──
    def _on_predict_started(self, total_num: int) -> None:
        """预测开始 → 记录总图像数。"""
        self._predict_total = total_num

    def _on_predict_image_finished(self, image_index: int, image_path: str, result: object) -> None:
        """每张图像预测完成 → 发射进度。"""
        if self._predict_total > 0:
            self.progress_updated.emit(image_index + 1, self._predict_total, "")

