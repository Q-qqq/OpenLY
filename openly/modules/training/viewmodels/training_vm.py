"""训练 ViewModel —— 将 TrainModel 事件桥接到 Qt，管理指标数据。

监听 ``TrainModel`` 信号，桥接到 Qt 控件。
管理指标数据（loss / PR / mAP / confusion matrix）的 CSV 持久化和 Signal 通知。
不弹出参数对话框、不 import View / ultralytics。
"""

from __future__ import annotations

import asyncio
import math
import re
import time

from PySide6.QtCore import QCoreApplication, QObject, Qt, Signal

from openly.core.observable import Observable
from openly.share import LOGGER, signal_log_handler
from openly.share.enums.models import ModelType
from openly.ui.framework.dialogs import MessageDialog
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.training_session import TrainingRunSession

# 去掉 formatter 前缀 "YYYY-MM-DD HH:MM:SS [name] LEVEL: "
_LOG_PREFIX_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \[[\w.]+\] \w+: ",
)

_UNIQUE = Qt.ConnectionType.UniqueConnection


class TrainingViewModel(Observable):
    """训练/验证/预测/导出的 ViewModel。

    桥接 ``TrainModel`` 信号到 Qt 信号，
    管理指标数据的 CSV 持久化，通过 Signal 通知 View 更新图表。

    在 ``on_project_loaded`` 中根据任务类型创建对应的 ``YoloModel`` 子类实例，
    与 ``TrainModel`` 保持一致的接口风格。
    """

    # ── 训练进度信号（dict 避免多个 int 参数互相覆盖）──
    # current, total, remaining, epoch, epoch_num
    progress_updated = Signal(dict)
    training_finished = Signal()
    training_active = Signal(bool)  # 训练进行中 → View 切换按钮文本
    val_active = Signal(bool)  # 独立验证进行中 → View 切换 Val 按钮为「停止」
    predict_active = Signal(bool)  # 预测进行中 → View 切换 Predict 按钮为「停止」
    busy_changed = Signal(bool)  # 操作进行中 → 禁用按钮

    # ── 等级变化信号 ──
    level_changed = Signal(str)

    # ── 任务变化（切换项目）→ View 按任务显隐曲线按钮 ──
    task_changed = Signal(str)

    # ── 统一指标信号（验证完成后一次性发射，训练和独立验证均触发） ──
    # dict 字段: epoch, is_training, split, map/precision/recall/f1（检测系）,
    #            accuracy/accuracy_top1/top5（classify）,
    #            miou/miou_scalar/pixel_acc_scalar（semantic）,
    #            overkill_rate, miss_rate, confusion, raw
    metrics_updated = Signal(dict)

    # ── 训练损失信号（每个 epoch 结束即时发射，不含验证指标） ──
    training_loss_updated = Signal(dict)  # {epoch: int, loss: {loss_name: value}}

    # ── 验证损失信号（训练中验证完成时发射，独立于训练损失曲线） ──
    validation_loss_updated = Signal(dict)  # {epoch: int, loss: {val/loss_name: value}}

    # ── 历史指标初始化信号（数据来自 Model 内存，VM/View 不直接读文件） ──
    metrics_init_requested = Signal(dict)  # {"train_loss": ..., "val_loss": ..., "metrics": 曲线有序列表, "summary": 摘要}

    # ── 验证进度信号 ──
    val_progress_updated = Signal(int, int)  # current, total

    # ── 日志信号 ──
    log_message = Signal(str, str)  # level, message

    # ── per-image TP/FP/FN（从 Model 转发，供外部 VM 连接） ──
    image_metrics_updated = Signal(dict)  # {filename: {tp, fp, fn}}

    # ── 预测完成 → 数据集更新预测标签及 pred_cls ──
    # {filename: {task, yolo_lines, classify, pred_cls}}
    predicted_images_updated = Signal(dict)

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化训练 ViewModel。

        ``TrainModel`` 实例在 ``on_project_loaded`` 中根据任务类型延迟创建。

        Args:
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._model: TrainModel | None = None
        self._run = TrainingRunSession()
        self._log_bridged = False
        # 预测中断后 finally 仍会发射 predict_finished，用此标记避免再弹成功窗
        self._predict_aborted = False

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def param_schema(self):
        """当前训练器的参数 schema，供 View 构建参数对话框。"""
        if self._model is None:
            return None
        return self._model.param_schema

    @property
    def task(self) -> str:
        """当前项目任务类型。"""
        return self._run.task

    @property
    def level(self) -> str:
        """当前经验等级。"""
        return self._run.level

    @property
    def run_session(self) -> TrainingRunSession:
        """当前运行会话。"""
        return self._run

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
        任务写入会话后发射 ``task_changed``，供 View 立即按任务显隐曲线按钮。
        实验指标加载是异步的，不能等 ``metrics_init_requested`` 才改按钮。

        Args:
            task: 任务类型（detect / classify / segment / pose / obb 等）。
            model: 模型系列类型（默认 YOLO）。
        """
        try:
            old = self._model
            if model == ModelType.YOLO:
                from openly.modules.training.models import create_yolo_trainer
                self._model = create_yolo_trainer(task)
            self._run.task = task
            if old is not None:
                self._disconnect_model(old)
            self.connect_model()
            self.task_changed.emit(task)
        except Exception:
            LOGGER.exception(f"训练模块项目加载失败 task={task}")

    async def on_experiment_loaded(self, level: str = "") -> None:
        """注入经验等级 → 透传至 TrainModel 并加载历史指标。

        耗时 CSV/JSON 读取在线程池执行，图表初始化信号在主线程发射。

        Args:
            level: 初始经验等级（初级/中级/高级）。
        """
        if self._model is None:
            LOGGER.warning(f"on_experiment_loaded 调用时 model 为空 level={level}")
            return
        try:
            self._run.level = level
            await asyncio.to_thread(self._model.on_experiment_loaded)
            self.init_metrics()
        except Exception:
            LOGGER.exception(f"训练模块实验加载失败 level={level}")

    # ═══════════════════════════════════════════════════════
    # 训练/验证/预测/导出操作
    # ═══════════════════════════════════════════════════════

    def prepare_param_dialog(self, param_group: str) -> bool:
        """加载指定操作的参数，供 View 弹出配置对话框。

        Args:
            param_group: 参数分组（train/val/predict/export）。

        Returns:
            True 表示可以弹出对话框；False 表示 model 未就绪。
        """
        if self._model is None:
            LOGGER.warning(f"prepare_param_dialog 调用时 model 为空 group={param_group}")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return False
        self._model.load_params(param_group)
        return True

    def on_params_confirmed(
        self, param_group: str, level: str, *, save_only: bool,
    ) -> None:
        """View 参数对话框关闭后：持久化参数，必要时启动对应操作。

        仅在用户确认（非 ``save_only``）时同步等级并发射 ``level_changed``，
        与改前「取消但保存」不更新实验等级的行为一致。

        Args:
            param_group: 参数分组（train/val/predict/export）。
            level: 对话框确认时的经验等级。
            save_only: True 表示仅保存参数、不启动操作。
        """
        if self._model is None:
            LOGGER.warning(
                f"on_params_confirmed 调用时 model 为空 group={param_group}"
            )
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        if not save_only and level != self._run.level:
            self._run.level = level
            self.level_changed.emit(level)
        self._model.save_params(param_group)
        if save_only:
            return
        self._start_operation(param_group)

    def _start_operation(self, param_group: str) -> None:
        """按分组启动 train / val / predict / export。"""
        if param_group == "train":
            self.train()
        elif param_group == "val":
            self.val()
        elif param_group == "predict":
            self.predict()
        elif param_group == "export":
            self.export()

    def train(self) -> None:
        """保存参数后执行训练（不再弹对话框）。"""
        if self._model is None:
            LOGGER.warning("train 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        if self._run.is_training:
            LOGGER.warning("train 调用时训练已在进行")
            return
        self._run.is_training = True
        self._run.epoch_num = 0
        self._run.current_epoch = 0
        self._run.batches_per_epoch = 0
        self._run.left_time = "-:-:-"
        self.busy_changed.emit(True)
        self.training_active.emit(True)
        self._emit_train_progress(0, 0, epoch=0)
        self.val_progress_updated.emit(0, 0)
        LOGGER.info(f"开始训练 task={self._run.task} level={self._run.level}")
        self._model.train()

    def stop_training(self) -> None:
        """停止当前训练，由 View 层「停止」按钮触发。"""
        if self._model is None:
            LOGGER.warning("stop_training 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        LOGGER.info("用户请求停止训练")
        self._model.interrupt()

    def stop_validation(self) -> None:
        """停止当前独立验证，由 View 层 Val「停止」按钮触发。"""
        if self._model is None:
            LOGGER.warning("stop_validation 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        LOGGER.info("用户请求停止验证")
        self._model.interrupt()

    def val(self) -> None:
        """保存参数后执行验证（不再弹对话框）。"""
        if self._model is None:
            LOGGER.warning("val 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        self.busy_changed.emit(True)
        self.val_active.emit(True)
        self.val_progress_updated.emit(0, 0)
        LOGGER.info(f"开始验证 task={self._run.task}")
        self._model.val()

    def stop_prediction(self) -> None:
        """停止当前预测，由 View 层 Predict「停止」按钮触发。"""
        if self._model is None:
            LOGGER.warning("stop_prediction 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        LOGGER.info("用户请求停止预测")
        self._model.interrupt()

    def set_yoloe_prompt(self, mode: str, paths: list[str] | None = None) -> None:
        """记录本次 YOLOE 示例方式与视觉示例图像。不写入训练参数文件。

        Args:
            mode: ``text`` 或 ``visual``。
            paths: visual 模式下选中的图像路径；text 时可为空。
        """
        if self._model is None:
            LOGGER.warning("set_yoloe_prompt 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        self._model.yoloe_prompt_mode = (
            "visual" if str(mode or "").strip().lower() == "visual" else "text"
        )
        self._model.yoloe_refer_images = list(paths or [])

    def set_yoloe_refer_images(self, paths: list[str]) -> None:
        """记录本次 YOLOE 视觉示例图像（兼容旧调用）。

        Args:
            paths: 用户在选图对话框中确定的图像路径。
        """
        self.set_yoloe_prompt("visual", paths)

    def predict(self) -> None:
        """保存参数后执行预测（不再弹对话框）。"""
        if self._model is None:
            LOGGER.warning("predict 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        self._predict_aborted = False
        self.busy_changed.emit(True)
        self.predict_active.emit(True)
        self.val_progress_updated.emit(0, 0)
        LOGGER.info(f"开始预测 task={self._run.task}")
        self._model.predict()

    def export(self) -> None:
        """保存参数后执行导出（不再弹对话框）。"""
        if self._model is None:
            LOGGER.warning("export 调用时 model 为空")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请先打开项目"))
            return
        self.busy_changed.emit(True)
        LOGGER.info(f"开始导出 task={self._run.task}")
        self._model.export()

    # ═══════════════════════════════════════════════════════
    # Model 信号接线
    # ═══════════════════════════════════════════════════════

    def connect_model(self) -> None:
        """连接 ``TrainModel`` 信号到内部指标更新方法。

        应在 ``on_project_loaded`` 之后调用。
        使用 ``UniqueConnection``，避免项目重开时重复接线。
        """
        if self._model is None:
            LOGGER.warning("connect_model 调用时 model 为空")
            return

        model = self._model

        # 训练生命周期
        model.training_started.connect(self._on_training_started, _UNIQUE)
        model.training_batch_finished.connect(self._on_training_batch_finished, _UNIQUE)
        model.training_epoch_finished.connect(self._on_train_epoch_finished, _UNIQUE)
        model.training_finished.connect(self._on_training_finished, _UNIQUE)
        model.training_interrupted.connect(self._on_training_interrupted, _UNIQUE)

        # 验证生命周期
        model.val_started.connect(self._on_val_started, _UNIQUE)
        model.val_batch_finished.connect(self._on_val_batch_finished, _UNIQUE)
        model.val_finished.connect(self._on_val_finished, _UNIQUE)
        model.val_interrupted.connect(self._on_val_interrupted, _UNIQUE)

        # 预测生命周期
        model.predict_started.connect(self._on_predict_started, _UNIQUE)
        model.predict_image_finished.connect(self._on_predict_image_finished, _UNIQUE)
        model.predict_finished.connect(self._on_predict_finished, _UNIQUE)
        model.predict_interrupted.connect(self._on_predict_interrupted, _UNIQUE)

        # 导出生命周期
        model.export_finished.connect(self._on_export_finished, _UNIQUE)
        model.export_interrupted.connect(self._on_export_interrupted, _UNIQUE)

        model.training_loss_updated.connect(self._on_training_loss_from_model, _UNIQUE)
        model.validation_loss_updated.connect(self._on_validation_loss_from_model, _UNIQUE)
        model.image_metrics_updated.connect(self._on_image_metrics_updated, _UNIQUE)

        if not self._log_bridged:
            signal_log_handler.log_emitted.connect(self._on_log_emitted, _UNIQUE)
            self._log_bridged = True

    def _disconnect_model(self, model: TrainModel) -> None:
        """断开旧 Model 的信号，避免换项目后旧训练器仍向 VM 发事件。"""
        pairs = (
            (model.training_started, self._on_training_started),
            (model.training_batch_finished, self._on_training_batch_finished),
            (model.training_epoch_finished, self._on_train_epoch_finished),
            (model.training_finished, self._on_training_finished),
            (model.training_interrupted, self._on_training_interrupted),
            (model.val_started, self._on_val_started),
            (model.val_batch_finished, self._on_val_batch_finished),
            (model.val_finished, self._on_val_finished),
            (model.val_interrupted, self._on_val_interrupted),
            (model.predict_started, self._on_predict_started),
            (model.predict_image_finished, self._on_predict_image_finished),
            (model.predict_finished, self._on_predict_finished),
            (model.predict_interrupted, self._on_predict_interrupted),
            (model.export_finished, self._on_export_finished),
            (model.export_interrupted, self._on_export_interrupted),
            (model.training_loss_updated, self._on_training_loss_from_model),
            (model.validation_loss_updated, self._on_validation_loss_from_model),
            (model.image_metrics_updated, self._on_image_metrics_updated),
        )
        for signal, slot in pairs:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _on_log_emitted(
        self, level: str, msg: str, _ts: str, _show_popups,
    ) -> None:
        """SignalLogHandler → 训练日志控件。"""
        self.log_message.emit(level, _LOG_PREFIX_RE.sub("", msg))

    def _on_training_loss_from_model(self, data: dict) -> None:
        self.training_loss_updated.emit(data)

    def _on_validation_loss_from_model(self, data: dict) -> None:
        self.validation_loss_updated.emit(data)

    # ═══════════════════════════════════════════════════════
    # 指标初始化
    # ═══════════════════════════════════════════════════════

    def init_metrics(self) -> None:
        """从 Model 内存加载历史指标并通知 View 初始化图表。

        train_loss / val_loss / 曲线数据 / 摘要均直接从 Model 获取，
        VM/View 层不直接读取 CSV/JSON 文件（Model 的
        ``on_experiment_loaded`` 已完成加载）。
        """
        if self._model is None:
            LOGGER.warning("init_metrics 调用时 model 为空")
            return

        train_loss = self._model.loss
        val_loss = self._model.val_loss
        metrics = self._model.metrics
        summary = self._model.val_metrics_summary

        LOGGER.info(
            f"发射指标初始化信号 train_loss_epochs={len(train_loss)} "
            f"val_loss_epochs={len(val_loss)} "
            f"curve_points={self._model.curve_points} "
            f"summary_entries={len(summary)}"
        )
        self.metrics_init_requested.emit({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "metrics": metrics,
            "summary": summary,
        })

    # ═══════════════════════════════════════════════════════
    # Model 信号槽
    # ═══════════════════════════════════════════════════════

    def _on_training_started(self, epoch_num: int) -> None:
        """训练开始 → 记录总 epoch 数并初始化时间跟踪。"""
        run = self._run
        run.epoch_num = epoch_num
        run.batches_per_epoch = 0
        run.current_epoch = 0
        run.cycle_start_time = time.time()
        run.left_time = "-:-:-"
        self._emit_train_progress(0, 0, epoch=0)

    def _on_training_batch_finished(
        self, epoch_index: int, batch_index: int, losses: dict,
    ) -> None:
        """每个 batch 完成 → 发射进度。

        进度计算：当前 batch（跨 epoch 累积） / 总 batch 数。
        剩余时间基于每个 epoch 的实际耗时估算。
        """
        run = self._run
        batches = batch_index + 1
        if batches > run.batches_per_epoch:
            run.batches_per_epoch = batches

        if run.batches_per_epoch > 0 and run.epoch_num > 0:
            current = epoch_index * run.batches_per_epoch + batches
            total = run.epoch_num * run.batches_per_epoch
            self._emit_train_progress(current, total, epoch=epoch_index)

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

        run = self._run
        t = time.time()
        run.train_time = t - run.cycle_start_time
        run.cycle_start_time = t
        run.current_epoch = epoch

        if run.last_cycle_time == 0.0:
            run.last_cycle_time = run.train_time

        self._update_left_time()

    def _on_training_finished(self) -> None:
        """训练完成。

        早停时实际 epoch 可能未达配置总数，进度条会停在中间；
        此处直接拉满，避免 UI 卡在未完成状态。
        """
        if self._model is None:
            return
        run = self._run
        if run.epoch_num > 0 and run.batches_per_epoch > 0:
            total = run.epoch_num * run.batches_per_epoch
            run.left_time = "0:0:0"
            self._emit_train_progress(total, total, epoch=run.current_epoch)
        run.is_training = False
        self.training_active.emit(False)
        self.busy_changed.emit(False)
        LOGGER.info(
            f"训练完成 task={run.task} epochs={run.current_epoch}"
        )
        self.training_finished.emit()
        MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "训练完成"), QCoreApplication.translate("Dialog", "训练已成功完成。"))

    def _on_val_started(self, batch_num: int) -> None:
        """验证开始 → 记录总 batch 数并归零验证进度条。"""
        self._run.val_batch_num = batch_num
        self.val_progress_updated.emit(0, max(batch_num, 1))

    def _on_val_batch_finished(self, batch_index: int, metrics: dict) -> None:
        """验证 batch 完成 → 发射验证进度。"""
        if self._run.val_batch_num > 0:
            self.val_progress_updated.emit(
                batch_index + 1, self._run.val_batch_num,
            )

    def _on_val_finished(self, data: dict) -> None:
        """验证完成 → 时间跟踪 + 追加 is_training 后转发给 View。

        指标数据由 Model 层通过 ``val_finished`` 信号统一携带。

        Args:
            data: ``MetricsModel.build_val_metrics_dict`` 返回的统一指标字典。
        """
        if self._model is None:
            return

        run = self._run
        if not run.is_training:
            self.val_active.emit(False)
            self.busy_changed.emit(False)

        if run.is_training:
            t = time.time()
            run.last_cycle_time = run.train_time + (t - run.cycle_start_time)
            run.cycle_start_time = t
            self._update_left_time()

        data["is_training"] = run.is_training
        self.metrics_updated.emit(data)
        # 训练过程中的 epoch 验证不弹窗，只提示用户主动发起的独立验证
        if not run.is_training:
            LOGGER.info(f"验证完成 task={run.task}")
            MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "验证完成"), QCoreApplication.translate("Dialog", "验证已成功完成。"))

    def _on_image_metrics_updated(self, metrics: dict[str, dict[str, int]]) -> None:
        """per-image TP/FP/FN → 转发给外部 VM（DB 存储）。

        仅在独立验证或最后一个训练 epoch 时转发，避免大量写入。

        Args:
            metrics: {filename: {tp, fp, fn}} 映射。
        """
        if not metrics:
            return
        run = self._run
        if not run.is_training or run.current_epoch >= run.epoch_num - 1:
            self.image_metrics_updated.emit(metrics)

    def _update_left_time(self) -> None:
        """根据上一完整周期耗时更新剩余时间字符串。

        剩余时间 = 剩余 epoch 数 × 上一完整周期耗时。
        首个 epoch 完成前 ``last_cycle_time`` 为 0，显示 "-:-:-"。
        """
        run = self._run
        if run.last_cycle_time <= 0:
            return
        left_epochs = run.epoch_num - run.current_epoch
        total_seconds = left_epochs * run.last_cycle_time
        h = math.floor(total_seconds / 3600)
        m = math.floor((total_seconds - h * 3600) / 60)
        s = math.floor(total_seconds - h * 3600 - m * 60)
        run.left_time = f"{h}:{m}:{s}"

    def _emit_train_progress(
        self, current: int, total: int, *, epoch: int,
    ) -> None:
        """打包训练进度后发射，避免多个 int 信号参数互相覆盖。"""
        run = self._run
        self.progress_updated.emit({
            "current": current,
            "total": total,
            "remaining": run.left_time,
            "epoch": epoch,
            "epoch_num": run.epoch_num,
        })

    def _on_training_interrupted(self, msg: str) -> None:
        self._run.is_training = False
        self.training_active.emit(False)
        self.busy_changed.emit(False)
        if "用户中断" in msg:
            LOGGER.info(f"训练已停止: {msg}")
            MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "训练已停止"), msg)
        else:
            LOGGER.critical(f"训练中断: {msg}", show_popups=False)
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "训练失败"), msg)

    def _on_val_interrupted(self, msg: str) -> None:
        self.val_active.emit(False)
        self.busy_changed.emit(False)
        if "用户中断" in msg:
            LOGGER.info(f"验证已停止: {msg}")
            MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "验证已停止"), msg)
        elif self._is_empty_dataset_msg(msg):
            LOGGER.warning(msg)
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "无法验证"), msg)
        else:
            LOGGER.critical(f"验证中断: {msg}", show_popups=False)
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "验证失败"), msg)

    def _on_predict_interrupted(self, msg: str) -> None:
        # 须在弹窗之前置位：模态框会泵事件，predict_finished 可能嵌套进来
        self._predict_aborted = True
        self.predict_active.emit(False)
        self.busy_changed.emit(False)
        if "用户中断" in msg:
            LOGGER.info(f"预测已停止: {msg}")
            MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "预测已停止"), msg)
        elif self._is_empty_dataset_msg(msg):
            LOGGER.warning(msg)
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "无法预测"), msg)
        else:
            LOGGER.critical(f"预测中断: {msg}", show_popups=False)
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "预测失败"), msg)

    @staticmethod
    def _is_empty_dataset_msg(msg: str) -> bool:
        """是否为所选数据集为空的业务校验提示。"""
        return any(token in msg for token in ("为空", "不存在", "请至少添加"))

    def _on_export_interrupted(self, msg: str) -> None:
        """导出中断 → 解锁按钮。示例为空时按警告提示。"""
        self.busy_changed.emit(False)
        if self._is_empty_dataset_msg(msg):
            LOGGER.warning(msg)
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "无法导出"), msg)
            return
        LOGGER.critical(f"导出中断: {msg}", show_popups=False)
        MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "导出失败"), msg)

    def _on_predict_started(self, total_num: int) -> None:
        """预测开始 → 记录总图像数，并重置验证进度条。"""
        self._run.predict_total = total_num
        self.val_progress_updated.emit(0, max(total_num, 1))

    def _on_predict_image_finished(
        self, image_index: int, image_path: str, result: object,
    ) -> None:
        """每张图像预测完成 → 更新验证进度条。"""
        if self._run.predict_total > 0:
            self.val_progress_updated.emit(
                image_index + 1, self._run.predict_total,
            )

    def _on_predict_finished(self, pred_labels: dict) -> None:
        """预测完成 → 解锁按钮 + 通知数据集写入实验预测库。

        用户中断或失败时也会走到此处（带上已完成的部分结果），
        此时只提交已有结果，不再弹成功窗。

        Args:
            pred_labels: {filename: {task, yolo_lines, classify, pred_cls}}。
        """
        aborted = self._predict_aborted
        self._predict_aborted = False
        self.predict_active.emit(False)
        self.busy_changed.emit(False)
        if not aborted:
            LOGGER.info(
                f"预测完成 task={self._run.task} count={len(pred_labels)}"
            )
            MessageDialog.information(
                self.parent(),
                QCoreApplication.translate("Dialog", "预测完成"),
                QCoreApplication.translate("Dialog", "预测已成功完成，共 %1 张图像。")
                .replace("%1", str(len(pred_labels))),
            )
        if pred_labels:
            self.predicted_images_updated.emit(pred_labels)

    def _on_export_finished(self, payload: dict) -> None:
        """导出完成 → 解锁按钮并提示成功。

        Args:
            payload: {"path": 导出文件路径, "copy_path": 副本路径}。
                ``copy_path`` 为空表示未复制副本。
        """
        path = str((payload or {}).get("path", "") or "")
        copy_path = str((payload or {}).get("copy_path", "") or "")
        self.busy_changed.emit(False)
        if copy_path:
            LOGGER.info(f"导出完成 task={self._run.task} path={path} copy_path={copy_path}")
        else:
            LOGGER.info(f"导出完成 task={self._run.task} path={path}")
        detail = (
            QCoreApplication.translate("Dialog", "模型已导出到：\n%1").replace("%1", path)
            if path else QCoreApplication.translate("Dialog", "模型已导出。")
        )
        if copy_path:
            detail += QCoreApplication.translate("Dialog", "\n\n已替换模型：\n%1").replace("%1", copy_path)
        MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "导出完成"), detail)
