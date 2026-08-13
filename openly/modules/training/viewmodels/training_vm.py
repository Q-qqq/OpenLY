"""训练 ViewModel —— 将 TrainModel 事件桥接到 Qt，管理指标数据。

监听 ``TrainModel`` 信号，桥接到 Qt 控件。
管理指标数据（loss / PR / mAP / confusion matrix）的 CSV 持久化和 Signal 通知。
"""

from __future__ import annotations

import math
import re
import time

import numpy as np
from PySide6.QtCore import QObject, Signal
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.yolo.ultralytics.utils import threaded

from openly.core.observable import Observable
from openly.share import LOGGER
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
    training_active = Signal(bool)  # 训练进行中 → View 切换按钮文本
    busy_changed = Signal(bool)  # 操作进行中 → 禁用按钮

    # ── 等级变化信号 ──
    level_changed = Signal(str)

    # ── 统一指标信号（验证完成后一次性发射，训练和独立验证均触发） ──
    # dict 字段: epoch, is_training, split, map, precision, recall,
    #            f1, overkill_rate, miss_rate, confusion, raw
    metrics_updated = Signal(dict)

    # ── 训练损失信号（每个 epoch 结束即时发射，不含验证指标） ──
    training_loss_updated = Signal(dict)  # {epoch: int, loss: {loss_name: value}}

    # ── 验证损失信号（训练中验证完成时发射，独立于训练损失曲线） ──
    validation_loss_updated = Signal(dict)  # {epoch: int, loss: {val/loss_name: value}}

    # ── 历史指标初始化信号（启动时加载 train_loss.csv + val_metrics.json） ──
    metrics_init_requested = Signal(dict)  # {"train_loss": {epoch: {loss}}, "val_metrics": {epoch_str 或 split: {...}}}

    # ── 验证进度信号 ──
    val_progress_updated = Signal(int, int)  # current, total

    # ── 日志信号 ──
    log_message = Signal(str, str)  # level, message

    # ── per-image TP/FP/FN（从 Model 转发，供外部 VM 连接） ──
    image_metrics_updated = Signal(dict)  # {filename: {tp, fp, fn}}

    # ── 预测完成 → 数据集更新预测标签及 pred_cls ──
    predicted_images_updated = Signal(dict)  # {filename: {pred_cls}}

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
        try:
            if model == ModelType.YOLO:
                self._model = create_yolo_trainer(task)
            self._task = task
            self.connect_model()  # 连接 Model 信号到 ViewModel
        except Exception:
            LOGGER.exception(f"训练模块项目加载失败 task={task}")

    def on_experiment_loaded(self, level: str = "") -> None:
        """注入经验等级 → 透传至 TrainModel 并加载历史指标。

        Args:
            level: 初始经验等级（初级/中级/高级）。
        """
        if self._model is None:
            return
        try:
            self._level = level
            self._model.on_experiment_loaded()  # 先让 Model 从 CSV/JSON 加载历史数据
            self.init_metrics()  # 再从 Model 内存 dict 取数据初始化图表
        except Exception:
            LOGGER.exception(f"训练模块实验加载失败 level={level}")

    # ═══════════════════════════════════════════════════════
    # 训练/验证/预测/导出操作
    # ═══════════════════════════════════════════════════════

    # ── 参数配置对话框辅助方法 ──

    def _show_param_dialog(self, param_group: str) -> bool:
        """弹出参数配置对话框，确认后保存参数到对应操作文件。

        打开对话框前先加载该操作的参数文件：
        - 若文件存在则直接加载
        - 若文件不存在且非 train，则从训练参数文件复制

        Args:
            param_group: 参数分组（train/val/predict/export）。

        Returns:
            True 表示用户确认，False 表示取消。
        """
        from openly.modules.training.viewmodels.param_schema_vm import ParamSchemaViewModel
        from openly.modules.training.views.ParameSchemaDialog import ParamSchemaDialog

        # 加载当前操作的参数（文件不存在时自动从训练参数复制）
        self._model.load_params(param_group)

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
            self._model.save_params(param_group)
            return True
        # 取消但用户选择保存：仅持久化参数，不执行后续操作
        if dialog.save_on_cancel:
            self._model.save_params(param_group)
        return False

    def train(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行训练。"""
        if self._model is None:
            return
        if self._is_training:
            return  # 由 View 层 click handler 分派到 stop_training
        if self._show_param_dialog("train"):
            self._is_training = True
            self.busy_changed.emit(True)
            self.training_active.emit(True)
            LOGGER.info(f"开始训练 task={self._task} level={self._level}")
            self._model.train()

    def stop_training(self) -> None:
        """停止当前训练，由 View 层「停止」按钮触发。"""
        if self._model is None:
            LOGGER.warning("stop_training 调用时 model 为空，跳过")
            return
        LOGGER.info("用户请求停止训练")
        self._model.interrupt()

    def val(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行验证。"""
        if self._model is None:
            LOGGER.warning("val 调用时 model 为空，跳过")
            return
        if self._show_param_dialog("val"):
            self.busy_changed.emit(True)
            LOGGER.info(f"开始验证 task={self._task}")
            self._model.val()

    def predict(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行预测。"""
        if self._model is None:
            LOGGER.warning("predict 调用时 model 为空，跳过")
            return
        if self._show_param_dialog("predict"):
            self.busy_changed.emit(True)
            LOGGER.info(f"开始预测 task={self._task}")
            self._model.predict()

    def export(self) -> None:
        """弹出参数配置对话框，确认后保存参数并执行导出。"""
        if self._model is None:
            LOGGER.warning("export 调用时 model 为空，跳过")
            return
        if self._show_param_dialog("export"):
            self.busy_changed.emit(True)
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
        model.predict_finished.connect(self._on_predict_finished)
        model.predict_interrupted.connect(self._on_predict_interrupted)

        # 导出生命周期
        model.export_finished.connect(self._on_export_finished)
        model.export_interrupted.connect(self._on_export_interrupted)

        # ── 统一指标由 val_finished 携带，在此处追加 is_training 后转发给 View ──

        # ── 训练损失 → 直接转发给 View ──
        model.training_loss_updated.connect(self.training_loss_updated.emit)

        # ── 验证损失 → 直接转发给 View ──
        model.validation_loss_updated.connect(self.validation_loss_updated.emit)

        # ── per-image TP/FP/FN → 转发给外部 VM（DB 存储） ──
        model.image_metrics_updated.connect(self._on_image_metrics_updated)

        # ── 日志桥接：SignalLogHandler → log_message 信号 ──
        from openly.share import signal_log_handler
        # 去掉 formatter 前缀 "YYYY-MM-DD HH:MM:SS [name] LEVEL: "，
        # 日志控件会自行添加时间戳和级别标签。
        # [\w.]+ 匹配任意 logger 名（openly.share / ultralytics 等）
        signal_log_handler.log_emitted.connect(
            lambda level, msg, _ts: self.log_message.emit(
                level,
                re.sub(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \[[\w.]+\] \w+: ',
                       '', msg),
            )
        )

    # ═══════════════════════════════════════════════════════
    # 指标初始化
    # ═══════════════════════════════════════════════════════

    def init_metrics(self) -> None:
        """从实验路径加载历史指标并通知 View 初始化图表。

        train_loss 从 Model 内存 dict 读取（已由 ``_init_loss`` 从 CSV 加载），
        val_metrics 直接从 JSON 文件读取以保留完整结构。
        """
        from openly.share.file_io.json_io import read_json
        from openly.share.Pathes import PATHES

        train_loss = self._model.loss if self._model is not None else {}
        val_loss = self._model.val_loss if self._model is not None else {}

        val_metrics: dict[str, dict] = {}
        path = PATHES.get_val_metrics_path()
        if path.exists():
            try:
                loaded = read_json(path)
                if isinstance(loaded, dict):
                    val_metrics = loaded
            except Exception:
                LOGGER.exception(f"加载 val_metrics.json 失败 path={path}")

        LOGGER.info(
            f"发射指标初始化信号 train_loss_epochs={len(train_loss)} "
            f"val_loss_epochs={len(val_loss)} "
            f"val_metrics_epochs={len(val_metrics)}"
        )
        self.metrics_init_requested.emit({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_metrics": val_metrics,
        })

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
        # 发射初始进度，View 层据此清空旧图表
        self.progress_updated.emit(0, epoch_num, "-:-:-")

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
        """训练 epoch 完成 → 记录训练耗时、更新剩余时间。

        记录训练阶段的耗时并重置时钟，以开始测量验证阶段。
        剩余时间使用上一周期的完整耗时（含验证）估算；
        若为首个 epoch 则使用当前训练耗时。

        指标数据统一由 ``_on_val_finished`` 发射，此处仅做状态跟踪。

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

    def _on_training_finished(self) -> None:
        """训练完成。"""
        if self._model is None:
            return
        self._is_training = False
        self.training_active.emit(False)
        self.busy_changed.emit(False)
        LOGGER.info(f"训练完成 task={self._task} epochs={self._current_epoch}")
        self.training_finished.emit()

    # ── 验证信号槽 ──
    def _on_val_started(self, batch_num: int) -> None:
        """验证开始 → 记录总 batch 数。"""
        self._val_batch_num = batch_num

    def _on_val_batch_finished(self, batch_index: int, metrics: dict) -> None:
        """验证 batch 完成 → 发射验证进度。"""
        if self._val_batch_num > 0:
            self.val_progress_updated.emit(batch_index + 1, self._val_batch_num)

    def _on_val_finished(self, data: dict) -> None:
        """验证完成 → 时间跟踪 + 追加 is_training 后转发给 View。

        指标数据由 Model 层通过 ``val_finished`` 信号统一携带。

        Args:
            data: ``_build_val_metrics_dict`` 返回的统一指标字典。
        """
        if self._model is None:
            return

        # ── 独立验证完成 → 解锁按钮（训练中的验证不触发） ──
        if not self._is_training:
            self.busy_changed.emit(False)

        # ── 训练时：合并验证耗时并更新剩余时间 ──
        if self._is_training:
            t = time.time()
            self._last_cycle_time = self._train_time + (t - self._cycle_start_time)
            self._cycle_start_time = t
            self._update_left_time()

        # ── 追加 is_training 后转发给 View ──
        data["is_training"] = self._is_training
        self.metrics_updated.emit(data)
        if not self._is_training:
            LOGGER.info(f"验证完成 task={self._task}")

    def _on_image_metrics_updated(self, metrics: dict[str, dict[str, int]]) -> None:
        """per-image TP/FP/FN → 转发给外部 VM（DB 存储）。

        仅在独立验证或最后一个训练 epoch 时转发，避免大量写入。

        Args:
            metrics: {filename: {tp, fp, fn}} 映射。
        """
        if not metrics:
            return
        # DB 写入仅在独立验证或最后一个 epoch 时执行
        if not self._is_training or self._current_epoch >= self._epoch_num - 1:
            self.image_metrics_updated.emit(metrics)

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
        self._is_training = False
        self.training_active.emit(False)
        self.busy_changed.emit(False)
        if "用户中断" in msg:
            LOGGER.info(f"训练已停止: {msg}", show_popups=True)
        else:
            LOGGER.critical(f"训练中断: {msg}")

    def _on_val_interrupted(self, msg: str) -> None:
        self.busy_changed.emit(False)
        LOGGER.critical(f"验证中断: {msg}")

    def _on_predict_interrupted(self, msg: str) -> None:
        self.busy_changed.emit(False)
        LOGGER.critical(f"预测中断: {msg}")

    def _on_export_interrupted(self, msg: str) -> None:
        self.busy_changed.emit(False)
        LOGGER.critical(f"导出中断: {msg}")

    # ── 预测信号槽 ──
    def _on_predict_started(self, total_num: int) -> None:
        """预测开始 → 记录总图像数。"""
        self._predict_total = total_num

    def _on_predict_image_finished(self, image_index: int, image_path: str, result: object) -> None:
        """每张图像预测完成 → 发射进度。"""
        if self._predict_total > 0:
            self.progress_updated.emit(image_index + 1, self._predict_total, "")

    def _on_predict_finished(self, pred_labels: dict) -> None:
        """预测完成 → 解锁按钮 + 通知数据集更新预测标签及 pred_cls。

        Args:
            pred_labels: {filename: {pred_cls}} 映射。
        """
        self.busy_changed.emit(False)
        LOGGER.info(f"预测完成 task={self._task} count={len(pred_labels)}")
        if pred_labels:
            self.predicted_images_updated.emit(pred_labels)

    def _on_export_finished(self) -> None:
        """导出完成 → 解锁按钮。"""
        self.busy_changed.emit(False)
        LOGGER.info(f"导出完成 task={self._task}")

