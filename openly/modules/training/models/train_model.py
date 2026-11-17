"""训练模型基类 —— 管理路径、配置和训练生命周期信号。

不依赖 ultralytics，所有子类通过构造函数注入配置。
指标数据的管理委托给 ``MetricsModel``。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from openly.modules.training.contracts.param_schema import ParamSchema
from openly.modules.training.models.metrics_model import MetricsModel
from openly.share import LOGGER
from openly.share.Pathes import PATHES


class TrainModel(QObject):
    """训练模型抽象基类。

    提供路径管理、配置存储和训练各阶段的细粒度信号；
    指标数据（损失、曲线、摘要、混淆矩阵）委托 ``MetricsModel`` 管理。
    子类必须实现 ``train`` / ``val`` / ``predict`` / ``export``，
    并在执行过程中按阶段发射对应信号。
    所有路径统一从 ``PATHES`` 获取。
    """

    # ── 训练信号 ──────────────────────────────────
    training_started = Signal(int)
    """训练开始。参数: epoch_num (总 epoch 数)。"""

    training_epoch_started = Signal(int)
    """某个 epoch 开始。参数: epoch_index (从 0 开始)。"""

    training_epoch_finished = Signal(int)
    """某个 epoch 完成。参数: epoch_index。"""

    training_batch_started = Signal(int, int)
    """某个 batch 开始。参数: epoch_index, batch_index。"""

    training_batch_finished = Signal(int, int, dict)
    """某个 batch 完成。参数: epoch_index, batch_index, losses (各 loss 分量)。"""

    training_finished = Signal()
    """训练完成。"""

    training_interrupted = Signal(str)
    """训练异常中断。参数: 错误信息。"""

    # ── 验证信号 ──────────────────────────────────
    val_started = Signal(int)
    """验证开始。参数: batch_num (总 batch 数)。"""

    val_batch_started = Signal(int)
    """某个 batch 验证开始。参数: batch_index。"""

    val_batch_finished = Signal(int, dict)
    """某个 batch 验证完成。参数: batch_index, metrics。"""

    val_finished = Signal(dict)
    """验证完成。参数: 统一指标字典（字段见 ``MetricsModel.build_val_metrics_dict``）。

    VM 层会追加 is_training 字段后转发给 View。"""

    val_interrupted = Signal(str)
    """验证异常中断。参数: 错误信息。"""

    image_metrics_updated = Signal(dict)
    """每张图像的 TP/FP/FN 统计更新。参数: {filename: {tp, fp, fn}}。"""

    training_loss_updated = Signal(dict)
    """训练损失信号（每个 epoch 结束时发射）。

    dict 字段: epoch, loss ({loss_name: value})。
    训练过程中即时更新，不等待验证完成。
    """

    validation_loss_updated = Signal(dict)
    """验证损失信号（训练中验证完成时发射）。

    dict 字段: epoch, loss ({val/loss_name: value})。
    与训练损失分离，在独立的验证损失曲线图中显示。
    独立验证（val()）不计算 loss，故此信号仅在训练时发射。
    """
    # ── 预测信号 ──────────────────────────────────
    predict_started = Signal(int)
    """预测开始。参数: total_num (总图像数)。"""

    predict_image_started = Signal(int, str)
    """某张图像开始预测。参数: image_index, image_path。"""

    predict_image_finished = Signal(int, str, object)
    """某张图像预测完成。参数: image_index, image_path, result。"""

    predict_finished = Signal(object)
    """预测完成。参数: pred_labels ({filename: {task, yolo_lines, classify, pred_cls}})。"""

    predict_interrupted = Signal(str)
    """预测异常中断。参数: 错误信息。"""

    # ── 导出信号 ──────────────────────────────────
    export_started = Signal()
    """导出开始。"""

    export_finished = Signal(dict)
    """导出完成。参数: {"path": 导出文件路径, "copy_path": 副本路径}。

    ``copy_path`` 为空字符串表示未复制副本。
    """

    export_interrupted = Signal(str)
    """导出异常中断。参数: 错误信息。"""

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化训练模型。

        Args:
            parent: Qt 父对象。
        """
        super().__init__(parent)

        # 内部状态
        self._current_epoch: int = 0
        self._params: ParamSchema | None = None  # 参数 schema 实例（子类初始化）
        # 项目任务类型；新建实验默认参数的 task 必须与此对齐，不能用 schema 的 detect
        self._project_task: str = "detect"

        # ── 指标管理 ──
        self._metrics_model: MetricsModel = MetricsModel()  # 所有指标数据的存储与持久化

    # ═══════════════════════════════════════════════════════
    # 依赖注入
    # ═══════════════════════════════════════════════════════

    def on_experiment_loaded(self) -> None:
        """加载历史指标和参数配置。

        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        默认加载训练参数（param_group="train"）。
        """
        try:
            self._metrics_model.load_loss()
            self._metrics_model.load_val_loss()
            self._metrics_model.load_val_metrics()
            self.load_params("train")
        except Exception:
            LOGGER.exception("训练 Model 实验加载失败")

    @property
    def param_schema(self):
        """参数配置 schema 实例（子类重写）。

        Returns:
            参数 schema 对象，供 ``ParamSchemaDialog`` 使用。
            基类返回 None。
        """
        return None

    @property
    def params(self) -> dict[str, Any]:
        """当前参数配置字典（子类重写）。"""
        return {}

    # ── 参数持久化 ──────────────────────────────────────

    def load_params(self, param_group: str = "train") -> None:
        """从 JSON 文件加载参数配置。

        首次运行时文件不存在：
        - 若 param_group 不是 "train" 且训练参数文件存在，则复制训练参数文件
        - 否则调用 ``_make_default_params`` 生成默认数据

        加载完成后调用 ``_on_params_loaded`` 钩子。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        if self._params is None:
            return
        from openly.share.file_io.json_io import read_json

        params_path = PATHES.get_params_path(param_group)
        data = read_json(params_path)

        if not data:
            # 文件不存在 → 尝试从训练参数复制
            if param_group != "train":
                train_path = PATHES.get_params_path("train")
                if train_path.exists():
                    try:
                        import shutil
                        PATHES.get_cfgs_dir().mkdir(parents=True, exist_ok=True)
                        shutil.copy(train_path, params_path)
                        data = read_json(params_path)
                        # 验证/预测/导出使用训练产出的 best.pt，而非训练时的模型配置
                        if data and "model" in data.get("values", {}):
                            data["values"]["model"] = "best.pt"
                            from openly.share.file_io.json_io import write_json
                            write_json(params_path, data)
                        LOGGER.info(f"参数文件不存在，从训练参数复制 group={param_group} src={train_path} dst={params_path}")
                    except Exception:
                        LOGGER.exception(f"从训练参数复制失败 group={param_group}")

            if not data:
                data = self._make_default_params()

        # 先回到 schema 默认值，再套文件，避免上一个实验改过的参数残留到新实验
        self._params.reset_values()
        for k, v in data.get("values", {}).items():
            if self._params.has_param(k):
                self._params.set_value(k, v)
        self._on_params_loaded()

    def _make_default_params(self) -> dict:
        """首次运行时的默认参数数据，从 ParamSchema 的 ParamDef.default 收集。

        ``task`` 使用项目任务，并叠加上该任务的专用预设（如检测用「目标检测」、
        分割用「实例分割」）。没有对应预设时退回 schema 默认值。

        子类可重写以追加动态默认值（如 project / name）。若 schema 提供
        ``default_values_for_task``，优先使用它，保证与新建实验落盘的参数一致。

        Returns:
            {"values": {key: default, ...}} 格式的字典。
        """
        task = self._project_task or "detect"
        builder = (
            getattr(type(self._params), "default_values_for_task", None)
            if self._params is not None else None
        )
        if callable(builder):
            return {"values": builder(task)}

        values: dict[str, Any] = {}
        if self._params is not None:
            for key, param_def in self._params.all_paramDefs().items():
                if param_def.default is not None:
                    values[key] = param_def.default
        values["task"] = task
        return {"values": values}

    def _on_params_loaded(self) -> None:
        """子类重写：参数加载完成后的回调。"""

    def save_params(self, param_group: str = "train") -> None:
        """将当前参数保存到对应操作的 JSON 文件。

        保存前调用 ``_on_before_params_save`` 钩子。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        if self._params is None:
            return
        from openly.share.file_io.json_io import write_json

        self._on_before_params_save()
        try:
            PATHES.get_cfgs_dir().mkdir(parents=True, exist_ok=True)
            write_json(PATHES.get_params_path(param_group), {"values": self._params.get_values(param_group)})
        except Exception:
            LOGGER.exception(f"保存参数失败 group={param_group} path={PATHES.get_params_path(param_group)}")

    def _on_before_params_save(self) -> None:
        """子类重写：保存参数前的回调。"""

    def update_params(self, **kwargs) -> None:
        """更新训练参数（子类重写）。

        子类应在此方法中接收键值对参数并更新内部配置。

        Args:
            **kwargs: 要更新的参数键值对。
        """

    # ═══════════════════════════════════════════════════════
    # 指标数据（委托 MetricsModel）
    # ═══════════════════════════════════════════════════════

    @property
    def loss(self) -> dict[int, dict[str, float]]:
        """各 epoch 的训练损失数据。{epoch: {loss_name: value, ...}}"""
        return self._metrics_model.loss

    @property
    def val_loss(self) -> dict[int, dict[str, float]]:
        """各 epoch 的验证损失数据。{epoch: {val/loss_name: value, ...}}"""
        return self._metrics_model.val_loss

    @property
    def metrics(self) -> dict[str, dict[str, list]]:
        """当前验证指标曲线数据（嵌套有序列表，见 ``MetricsModel.metrics``）。"""
        return self._metrics_model.metrics

    @property
    def curve_points(self) -> int:
        """曲线点数量（每个指标列表的长度）。"""
        return self._metrics_model.curve_points

    @property
    def val_metrics_summary(self) -> dict[str, dict]:
        """val_metrics.json 摘要数据（仅最后 epoch、train、val 三条目）。"""
        return self._metrics_model.val_metrics_summary

    @property
    def confusion(self) -> dict[str, Any]:
        """当前混淆矩阵数据（names + matrix）。"""
        return self._metrics_model.confusion

    # ═══════════════════════════════════════════════════════
    # 抽象接口（子类必须实现）
    # ═══════════════════════════════════════════════════════

    def train(self) -> None:
        """执行模型训练。"""
        raise NotImplementedError

    def val(self) -> None:
        """执行模型验证。"""
        raise NotImplementedError

    def predict(self, source=None) -> None:
        """执行模型预测。"""
        raise NotImplementedError

    def export(self) -> None:
        """导出模型。"""
        raise NotImplementedError

    # ═══════════════════════════════════════════════════════
    # 中断
    # ═══════════════════════════════════════════════════════

    def interrupt(self) -> None:
        """中断当前运行的模型操作（训练/验证/预测/导出）。

        子类重写此方法以实现具体的中断逻辑。
        """
