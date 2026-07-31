"""训练模型基类 —— 管理路径、配置和训练生命周期信号。

不依赖 ultralytics，所有子类通过构造函数注入配置。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from openly.modules.training.contracts.param_schema import ParamSchema
from openly.share import LOGGER
from openly.share.Pathes import PATHES


class TrainModel(QObject):
    """训练模型抽象基类。

    提供路径管理、配置存储和训练各阶段的细粒度信号。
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

    val_finished = Signal()
    """验证完成。"""

    val_interrupted = Signal(str)
    """验证异常中断。参数: 错误信息。"""

    # ── 预测信号 ──────────────────────────────────
    predict_started = Signal(int)
    """预测开始。参数: total_num (总图像数)。"""

    predict_image_started = Signal(int, str)
    """某张图像开始预测。参数: image_index, image_path。"""

    predict_image_finished = Signal(int, str, object)
    """某张图像预测完成。参数: image_index, image_path, result。"""

    predict_finished = Signal(object)
    """预测完成。参数: labels（所有图像的预测标签）。"""

    predict_interrupted = Signal(str)
    """预测异常中断。参数: 错误信息。"""

    # ── 导出信号 ──────────────────────────────────
    export_started = Signal()
    """导出开始。"""

    export_finished = Signal(str)
    """导出完成。参数: 导出文件路径。"""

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

        # ── 指标数据 ──
        self._loss: dict[int, dict[str, float]] = {}   # {epoch: {loss_name: value}}
        self._metrics: dict[str, dict] = {
            "map": {},          # {epoch: {map_name: value}}
            "precision": {},    # {epoch: {precision_name: value}}
            "recall": {},       # {epoch: {recall_name: value}}
        }
        self._confusion: dict[str, Any] = {
            "names": [],        # 类别名称列表
            "matrix": [],       # 混淆矩阵（二维列表）
        }

    # ═══════════════════════════════════════════════════════
    # 依赖注入
    # ═══════════════════════════════════════════════════════

    def on_experiment_loaded(self) -> None:
        """加载历史指标和参数配置。

        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        """
        self._init_loss()
        self._init_metrics()
        self.load_params()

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

    def load_params(self) -> None:
        """从 JSON 文件加载参数配置。

        首次运行时文件不存在，调用 ``_make_default_params`` 生成默认数据。
        加载完成后调用 ``_on_params_loaded`` 钩子。
        """
        if self._params is None:
            return
        from openly.share.file_io.json_io import read_json

        data = read_json(PATHES.get_params_path())
        if not data:
            data = self._make_default_params()
        for k, v in data.get("values", {}).items():
            if self._params.get(k) is not None:
                self._params.set_value(k, v)
        self._on_params_loaded()

    def _make_default_params(self) -> dict:
        """首次运行时的默认参数数据，从 ParamSchema 的 ParamDef.default 收集。

        子类可重写以追加动态默认值（如 project / name）。

        Returns:
            {"values": {key: default, ...}} 格式的字典。
        """
        values: dict[str, Any] = {}
        if self._params is not None:
            for key, param_def in self._params.all_paramDefs().items():
                if param_def.default is not None:
                    values[key] = param_def.default
        return {"values": values}

    def _on_params_loaded(self) -> None:
        """子类重写：参数加载完成后的回调。"""

    def save_params(self) -> None:
        """将当前参数（含等级）保存到 JSON 文件。

        保存前调用 ``_on_before_params_save`` 钩子。
        """
        if self._params is None:
            return
        from openly.share.file_io.json_io import write_json

        self._on_before_params_save()
        try:
            PATHES.get_cfgs_dir().mkdir(parents=True, exist_ok=True)
            write_json(PATHES.get_params_path(), self._params.get_values())
        except Exception as e:
            LOGGER.error(f"保存训练参数失败 path={PATHES.get_params_path()}: {e}")

    def _on_before_params_save(self) -> None:
        """子类重写：保存参数前的回调。"""

    def update_params(self, **kwargs) -> None:
        """更新训练参数（子类重写）。

        子类应在此方法中接收键值对参数并更新内部配置。

        Args:
            **kwargs: 要更新的参数键值对。
        """

    # ═══════════════════════════════════════════════════════
    # 路径方法
    # ═══════════════════════════════════════════════════════

    def _pred_path_for(self, im_file: str | Path) -> Path:
        """预测标签输出路径。"""
        return PATHES.get_pred_labels_path(im_file)

    # ═══════════════════════════════════════════════════════
    # 指标数据
    # ═══════════════════════════════════════════════════════

    @property
    def loss(self) -> dict[int, dict[str, float]]:
        """各 epoch 的损失数据。{epoch: {loss_name: value, ...}}"""
        return self._loss

    @property
    def metrics(self) -> dict[str, dict]:
        """当前验证指标数据（mAP / precision / recall）。

        Returns:
            {
                "map":       {epoch: {map_name: value, ...}},
                "precision": {epoch: {precision_name: value, ...}},
                "recall":    {epoch: {recall_name: value, ...}},
            }
        """
        return self._metrics

    @property
    def confusion(self) -> dict[str, Any]:
        """当前混淆矩阵数据。

        Returns:
            {
                "names": [类别名称列表],
                "matrix": [[...], ...],  # 混淆矩阵二维列表
            }
        """
        return self._confusion

    # ── 初始化 ──────────────────────────────────────────

    def _init_loss(self) -> None:
        """从 CSV 文件加载历史 loss。"""
        self._loss = self._load_csv_to_dict(PATHES.get_loss_path())

    def _init_metrics(self) -> None:
        """从同一个 CSV 文件加载 mAP / precision / recall，按 key 关键字分流。"""
        raw = self._load_csv_to_dict(PATHES.get_metrics_path())
        self._metrics = {
            "map": {e: {k: v for k, v in d.items() if "map" in k.lower()}
                    for e, d in raw.items()},
            "precision": {e: {k: v for k, v in d.items() if "precision" in k.lower()}
                          for e, d in raw.items()},
            "recall": {e: {k: v for k, v in d.items() if "recall" in k.lower()}
                       for e, d in raw.items()},
        }
        # 清理空 epoch
        for key in ("map", "precision", "recall"):
            self._metrics[key] = {e: d for e, d in self._metrics[key].items() if d}
        self._init_confusion()

    def _init_confusion(self) -> None:
        """从 JSON 文件加载混淆矩阵（含类别名称和矩阵数据）。"""
        from openly.share.file_io.json_io import read_json

        try:
            raw = read_json(PATHES.get_confusion_matrix_path())
            if raw:
                self._confusion = {
                    "names": raw.get("names", []),
                    "matrix": raw.get("matrix", []),
                }
        except Exception as e:
            LOGGER.error(f"加载混淆矩阵失败 path={PATHES.get_confusion_matrix_path()}: {e}")

    @staticmethod
    def _load_csv_to_dict(path: Path) -> dict[int, dict[str, float]]:
        """读取 CSV 文件并转为 {epoch: {col: value}} 结构。

        Args:
            path: CSV 文件路径。

        Returns:
            epoch → 指标字典的映射。文件不存在时返回空字典。
        """
        from openly.share.file_io.csv_io import read_csv

        try:
            raw = read_csv(path)
        except Exception as e:
            LOGGER.error(f"读取 CSV 失败 path={path}: {e}")
            return {}
        if not raw or "epoch" not in raw:
            return {}

        result: dict[int, dict[str, float]] = {}
        epochs = raw["epoch"]
        for col_name, values in raw.items():
            if col_name == "epoch":
                continue
            for i, epoch_str in enumerate(epochs):
                epoch = int(float(epoch_str))
                if epoch not in result:
                    result[epoch] = {}
                result[epoch][col_name] = float(values[i])
        return result

    # ── 更新 ──────────────────────────────────────────

    def _update_loss(self, epoch: int, raw_metrics: dict) -> None:
        """从原始指标中提取 loss 分量，更新内存并持久化。

        Args:
            epoch: 当前 epoch 编号。
            raw_metrics: 原始指标字典。
        """
        loss_data = {k: v for k, v in raw_metrics.items()
                     if "loss" in k.lower()}
        if loss_data:
            self._loss[epoch] = loss_data
            self._save_csv(epoch, loss_data, PATHES.get_loss_path())

    def _update_metrics(self, epoch: int, raw_metrics: dict) -> None:
        """从原始指标中提取 mAP / precision / recall，更新内存并持久化到同一个 CSV。

        Args:
            epoch: 当前 epoch 编号。
            raw_metrics: 原始指标字典。
        """
        # 按关键字分流到三类
        map_data = {k: v for k, v in raw_metrics.items() if "map" in k.lower()}
        precision_data = {k: v for k, v in raw_metrics.items() if "precision" in k.lower()}
        recall_data = {k: v for k, v in raw_metrics.items() if "recall" in k.lower()}

        if map_data:
            self._metrics["map"][epoch] = map_data
        if precision_data:
            self._metrics["precision"][epoch] = precision_data
        if recall_data:
            self._metrics["recall"][epoch] = recall_data

        # 三类指标合并写入同一个 CSV
        combined = {**map_data, **precision_data, **recall_data}
        if combined:
            self._save_csv(epoch, combined, PATHES.get_metrics_path())

    def _update_confusion(self, names: list[str], matrix: list) -> None:
        """更新混淆矩阵，更新内存并持久化到 JSON。

        Args:
            names: 类别名称列表。
            matrix: 混淆矩阵数据（list[list[int/float]]）。
        """
        self._confusion = {"names": names, "matrix": matrix}
        self._save_confusion()

    # ── 持久化 ──────────────────────────────────────────

    @staticmethod
    def _save_csv(epoch: int, data: dict, path: Path) -> None:
        """将 epoch 指标数据写入 CSV 文件。

        Args:
            epoch: 当前 epoch 编号。
            data: 指标名 → 值的字典。
            path: CSV 文件路径。
        """
        from openly.share.file_io.csv_io import write_csv
        try:
            write_csv(path, {"epoch": epoch, **data})
        except Exception as e:
            LOGGER.error(f"保存 CSV 失败 epoch={epoch} path={path}: {e}")

    def _save_confusion(self) -> None:
        """将混淆矩阵（含类别名称和矩阵数据）写入 JSON 文件。"""
        from openly.share.file_io.json_io import write_json
        try:
            write_json(PATHES.get_confusion_matrix_path(), self._confusion)
        except Exception as e:
            LOGGER.error(f"保存混淆矩阵失败 path={PATHES.get_confusion_matrix_path()}: {e}")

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
