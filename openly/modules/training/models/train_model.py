"""训练模型基类 —— 管理路径、配置和训练生命周期信号。

不依赖 ultralytics，所有子类通过构造函数注入配置。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal


class TrainModel(QObject):
    """训练模型抽象基类。

    提供路径管理、配置存储和训练各阶段的细粒度信号。
    子类必须实现 ``train`` / ``val`` / ``predict`` / ``export``，
    并在执行过程中按阶段发射对应信号。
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
        self._proj_path: str = ""
        self._exp_name: str = ""
        self._task: str = "detect"
        self._current_epoch: int = 0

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

    def set_proj(self, proj_path: str, task: str = "detect") -> None:
        """注入项目路径和任务类型，计算项目相关派生路径。

        Args:
            proj_path: 项目根目录路径。
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。
        """
        self._proj_path = proj_path
        self._task = task

    def set_exp(self, exp_name: str) -> None:
        """注入实验名称，计算实验相关派生路径并加载历史指标。

        子类应在此方法中加载已保存的参数配置。

        Args:
            exp_name: 实验名称。
        """
        self._exp_name = exp_name
        self._init_loss()
        self._init_metrics()
        self.load_params()

    @property
    def task(self) -> str:
        """当前任务类型。"""
        return self._task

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

    @property
    def _params_dir(self) -> Path:
        """参数配置目录路径。"""
        return self._exp_dir / "cfgs"

    @property
    def _params_path(self) -> Path:
        """参数配置 JSON 文件路径。"""
        return self._params_dir / "params.json"

    # ── 参数持久化 ──────────────────────────────────────

    def load_params(self) -> None:
        """从 JSON 文件加载参数配置。

        首次运行时文件不存在，调用 ``_make_default_params`` 生成默认数据。
        加载完成后调用 ``_on_params_loaded`` 钩子。
        """
        if self._params is None:
            return
        from openly.share.file_io.json_io import read_json

        data = read_json(self._params_path)
        if not data:
            data = self._make_default_params()
        self._params.level = data.get("level", self._params.level)
        for k, v in data.get("values", {}).items():
            param_def = self._params.get(k)
            if param_def is not None:
                param_def.current_value = v
        self._on_params_loaded()

    def _make_default_params(self) -> dict:
        """子类重写：首次运行时的默认参数数据。

        Returns:
            {"level": 当前等级, "values": {}} 格式的字典。
        """
        return {"level": self._params.level, "values": {}}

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
        self._params_dir.mkdir(parents=True, exist_ok=True)
        write_json(self._params_path, self._params.get_save_dict())

    def _on_before_params_save(self) -> None:
        """子类重写：保存参数前的回调。"""

    def update_params(self, **kwargs) -> None:
        """更新训练参数（子类重写）。

        子类应在此方法中接收键值对参数并更新内部配置。

        Args:
            **kwargs: 要更新的参数键值对。
        """

    # ═══════════════════════════════════════════════════════
    # 路径属性
    # ═══════════════════════════════════════════════════════

    @property
    def _exp_dir(self) -> Path:
        """实验目录路径。"""
        return Path(self._proj_path) / "experiments" / self._exp_name

    def _pred_path_for(self, im_file: str | Path) -> Path:
        """预测标签输出路径。"""
        return self._exp_dir / "labels" / f"{Path(im_file).stem}.txt"

    @property
    def _dataset_dir(self) -> Path:
        """数据集目录路径。"""
        return Path(self._proj_path) / "data" / "dataset"

    @property
    def _dataset_yaml(self) -> Path:
        """数据集 yaml 路径。"""
        return self._dataset_dir / "dataset.yaml"

    @property
    def _weights_dir(self) -> Path:
        """模型权重目录路径。"""
        return self._exp_dir / "weights"

    @property
    def _metrics_dir(self) -> Path:
        """指标 CSV 输出目录路径。"""
        return self._exp_dir / "metrics"

    @property
    def _loss_path(self) -> Path:
        """损失 CSV 路径。"""
        return self._metrics_dir / "loss.csv"

    @property
    def _metrics_path(self) -> Path:
        """指标 CSV 路径（mAP / precision / recall 共用一个文件）。"""
        return self._metrics_dir / "metrics.csv"

    @property
    def _confusion_path(self) -> Path:
        """混淆矩阵 JSON 路径。"""
        return self._metrics_dir / "confusion.json"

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
        self._loss = self._load_csv_to_dict(self._loss_path)

    def _init_metrics(self) -> None:
        """从同一个 CSV 文件加载 mAP / precision / recall，按 key 关键字分流。"""
        raw = self._load_csv_to_dict(self._metrics_path)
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

        raw = read_json(self._confusion_path)
        if raw:
            self._confusion = {
                "names": raw.get("names", []),
                "matrix": raw.get("matrix", []),
            }

    @staticmethod
    def _load_csv_to_dict(path: Path) -> dict[int, dict[str, float]]:
        """读取 CSV 文件并转为 {epoch: {col: value}} 结构。

        Args:
            path: CSV 文件路径。

        Returns:
            epoch → 指标字典的映射。文件不存在时返回空字典。
        """
        from openly.share.file_io.csv_io import read_csv

        raw = read_csv(path)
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
            self._save_csv(epoch, loss_data, self._loss_path)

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
            self._save_csv(epoch, combined, self._metrics_path)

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
        write_csv(path, {"epoch": epoch, **data})

    def _save_confusion(self) -> None:
        """将混淆矩阵（含类别名称和矩阵数据）写入 JSON 文件。"""
        from openly.share.file_io.json_io import write_json
        write_json(self._confusion_path, self._confusion)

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
