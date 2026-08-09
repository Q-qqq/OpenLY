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

    val_finished = Signal(str)
    """验证完成。参数: split ("train" / "val" / "test")。"""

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

    metrics_updated = Signal(dict)
    """统一指标信号（子类在 _cb_val_end 中构建并发射）。

    dict 字段: epoch, split, map, map_scalar, precision, precision_scalar,
              recall, recall_scalar, f1, overkill_rate, miss_rate, confusion, raw.
    不含训练损失（损失由 training_loss_updated 独立发射）。
    VM 层会追加 is_training 字段后转发给 View。
    """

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
        self._loss: dict[int, dict[str, float]] = {}       # {epoch: {loss_name: value}}
        self._val_loss: dict[int, dict[str, float]] = {}   # {epoch: {val/loss_name: value}}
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
        默认加载训练参数（param_group="train"）。
        """
        self._init_loss()
        self._init_val_loss()
        self._init_val_metrics()
        self.load_params("train")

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
                    except Exception as e:
                        LOGGER.warning(f"从训练参数复制失败 group={param_group}: {e}")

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
        except Exception as e:
            LOGGER.error(f"保存参数失败 group={param_group} path={PATHES.get_params_path(param_group)}: {e}")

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
        """各 epoch 的训练损失数据。{epoch: {loss_name: value, ...}}"""
        return self._loss

    @property
    def val_loss(self) -> dict[int, dict[str, float]]:
        """各 epoch 的验证损失数据。{epoch: {val/loss_name: value, ...}}"""
        return self._val_loss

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

    # ── 清空 ──────────────────────────────────────────

    def _clear_metrics(self) -> None:
        """清空所有历史指标数据（内存 + 文件）。

        在训练开始时调用，确保新训练不会混入旧数据。
        """
        self._loss = {}
        self._val_loss = {}
        self._metrics = {"map": {}, "precision": {}, "recall": {}}
        self._confusion = {"names": [], "matrix": []}

        for path in (PATHES.get_train_loss_path(), PATHES.get_val_loss_path(),
                     PATHES.get_val_metrics_path()):
            try:
                if path.exists():
                    path.unlink()
                    LOGGER.info(f"已删除旧指标文件 path={path}")
            except Exception as e:
                LOGGER.warning(f"删除旧指标文件失败 path={path}: {e}")

    # ── 初始化 ──────────────────────────────────────────

    def _init_loss(self) -> None:
        """从 train_loss.csv 加载历史损失。

        若 train_loss.csv 不存在，回退到旧路径 loss.csv（向后兼容），
        并自动迁移为新格式。
        """
        path = PATHES.get_train_loss_path()
        if not path.exists():
            old_path = PATHES.get_loss_path()
            if old_path.exists():
                LOGGER.info(f"train_loss.csv 不存在，从旧路径加载 path={old_path}")
                self._loss = self._load_csv_to_dict(old_path)
                if self._loss:
                    # 迁移写入新路径
                    try:
                        old_path.rename(path)
                        LOGGER.info(f"已迁移 train_loss.csv")
                    except Exception as e:
                        LOGGER.warning(f"迁移 train_loss.csv 失败: {e}")
                return
        self._loss = self._load_csv_to_dict(path)
        if self._loss:
            LOGGER.info(f"训练损失加载完成 epochs={len(self._loss)} path={path}")

    def _init_val_loss(self) -> None:
        """从 val_loss.csv 加载历史验证损失。"""
        path = PATHES.get_val_loss_path()
        self._val_loss = self._load_csv_to_dict(path)
        if self._val_loss:
            LOGGER.info(f"验证损失加载完成 epochs={len(self._val_loss)} path={path}")

    def _init_val_metrics(self) -> None:
        """从 val_metrics.json 加载历史验证指标（mAP / P / R / confusion）。

        若 val_metrics.json 不存在，回退到旧格式（metrics.csv + Confusion_Matrix.json）。
        """
        from openly.share.file_io.json_io import read_json

        path = PATHES.get_val_metrics_path()
        if not path.exists():
            self._migrate_old_metrics()
            return

        try:
            raw = read_json(path)
        except Exception as e:
            LOGGER.error(f"加载验证指标失败 path={path}: {e}")
            return
        if not raw:
            return

        for epoch_str, entry in raw.items():
            try:
                epoch = int(epoch_str)
            except ValueError:
                continue
            for key in ("map", "precision", "recall"):
                data = entry.get(key)
                if data:
                    self._metrics[key][epoch] = data
            confusion = entry.get("confusion")
            if confusion:
                self._confusion = confusion
        if self._metrics["map"]:
            LOGGER.info(f"验证指标加载完成 epochs={len(self._metrics['map'])} path={path}")

    def _migrate_old_metrics(self) -> None:
        """从旧格式文件加载指标（metrics.csv + Confusion_Matrix.json），向后兼容。"""
        # ── 旧 metrics.csv ──
        old_csv = PATHES.get_metrics_path()
        if old_csv.exists():
            raw = self._load_csv_to_dict(old_csv)
            self._metrics = {
                "map": {e: {k: v for k, v in d.items() if "map" in k.lower()}
                        for e, d in raw.items()},
                "precision": {e: {k: v for k, v in d.items() if "precision" in k.lower()}
                              for e, d in raw.items()},
                "recall": {e: {k: v for k, v in d.items() if "recall" in k.lower()}
                           for e, d in raw.items()},
            }
            for key in ("map", "precision", "recall"):
                self._metrics[key] = {e: d for e, d in self._metrics[key].items() if d}
            LOGGER.info(f"从旧格式加载验证指标 path={old_csv}")

        # ── 旧 Confusion_Matrix.json ──
        conf_loaded = False
        old_conf = PATHES.get_confusion_matrix_path()
        if old_conf.exists():
            from openly.share.file_io.json_io import read_json
            try:
                raw = read_json(old_conf)
                if raw:
                    self._confusion = {
                        "names": raw.get("names", []),
                        "matrix": raw.get("matrix", []),
                    }
                    conf_loaded = True
            except Exception as e:
                LOGGER.error(f"从旧格式加载混淆矩阵失败 path={old_conf}: {e}")

        # ── 迁移为新格式 val_metrics.json ──
        if self._metrics["map"]:
            from openly.share.file_io.json_io import write_json
            migrated: dict[str, dict] = {}
            for epoch in self._metrics["map"]:
                entry: dict = {"epoch": epoch, "split": "val"}
                for key in ("map", "precision", "recall"):
                    val = self._metrics[key].get(epoch)
                    if val:
                        entry[key] = val
                if conf_loaded:
                    entry["confusion"] = self._confusion
                migrated[str(epoch)] = entry
            try:
                PATHES.get_val_metrics_path().parent.mkdir(parents=True, exist_ok=True)
                write_json(PATHES.get_val_metrics_path(), migrated)
                LOGGER.info(f"旧格式指标已迁移到 val_metrics.json epochs={len(migrated)}")
            except Exception as e:
                LOGGER.warning(f"迁移 val_metrics.json 失败: {e}")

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
        """提取 loss 分量，更新内存并持久化到 train_loss.csv。

        Args:
            epoch: 当前 epoch 编号。
            raw_metrics: 原始指标字典（训练时来自 trainer，验证时来自 validator）。
        """
        loss_data = {k: v for k, v in raw_metrics.items()
                     if "loss" in k.lower()}
        if loss_data:
            self._loss[epoch] = loss_data
            self._save_train_loss_csv(epoch, loss_data)

    def _update_metrics(self, epoch: int, raw_metrics: dict) -> None:
        """提取 mAP / precision / recall，仅更新内存。

        持久化由 ``_save_val_metrics`` 统一完成。

        Args:
            epoch: 当前 epoch 编号。
            raw_metrics: 原始指标字典。
        """
        map_data = {k: v for k, v in raw_metrics.items() if "map" in k.lower()}
        precision_data = {k: v for k, v in raw_metrics.items() if "precision" in k.lower()}
        recall_data = {k: v for k, v in raw_metrics.items() if "recall" in k.lower()}

        if map_data:
            self._metrics["map"][epoch] = map_data
        if precision_data:
            self._metrics["precision"][epoch] = precision_data
        if recall_data:
            self._metrics["recall"][epoch] = recall_data

    def _update_confusion(self, names: list[str], matrix: list) -> None:
        """更新混淆矩阵，仅更新内存。

        持久化由 ``_save_val_metrics`` 统一完成。

        Args:
            names: 类别名称列表。
            matrix: 混淆矩阵数据（list[list[int/float]]）。
        """
        self._confusion = {"names": names, "matrix": matrix}

    # ── 持久化 ──────────────────────────────────────────

    @staticmethod
    def _save_train_loss_csv(epoch: int, loss_data: dict) -> None:
        """将训练损失追加写入 train_loss.csv。

        Args:
            epoch: 当前 epoch 编号。
            loss_data: loss 分量字典 {loss_name: value}。
        """
        from openly.share.file_io.csv_io import write_csv
        path = PATHES.get_train_loss_path()
        try:
            write_csv(path, {"epoch": epoch, **loss_data})
        except Exception as e:
            LOGGER.error(f"保存训练损失 CSV 失败 epoch={epoch} path={path}: {e}")

    @staticmethod
    def _save_val_loss_csv(epoch: int, loss_data: dict) -> None:
        """将验证损失追加写入 val_loss.csv。

        Args:
            epoch: 当前 epoch 编号。
            loss_data: val/loss 分量字典 {val/loss_name: value}。
        """
        from openly.share.file_io.csv_io import write_csv
        path = PATHES.get_val_loss_path()
        try:
            write_csv(path, {"epoch": epoch, **loss_data})
        except Exception as e:
            LOGGER.error(f"保存验证损失 CSV 失败 epoch={epoch} path={path}: {e}")

    def _update_val_loss(self, epoch: int, loss_data: dict) -> None:
        """更新验证损失内存 dict 并持久化到 val_loss.csv。

        与 ``_update_loss`` 平行的验证损失专用路径，
        训练中验证完成时由子类 ``_cb_val_end`` 调用。

        Args:
            epoch: 当前 epoch 编号。
            loss_data: val/loss 分量字典 {val/loss_name: value}。
        """
        self._val_loss[epoch] = loss_data
        self._save_val_loss_csv(epoch, loss_data)

    def _save_val_metrics(self, epoch: int, data: dict) -> None:
        """将单个 epoch 的验证指标追加写入 val_metrics.json。

        文件格式为 ``{epoch_str: metrics_dict}``，按 epoch 键索引。

        Args:
            epoch: 当前 epoch 编号。
            data: ``_build_val_metrics_dict`` 返回的统一指标字典。
        """
        from openly.share.file_io.json_io import read_json, write_json
        path = PATHES.get_val_metrics_path()
        all_metrics: dict[str, dict] = {}
        if path.exists():
            try:
                loaded = read_json(path)
                if isinstance(loaded, dict):
                    all_metrics = loaded
            except Exception as e:
                LOGGER.warning(f"读取 val_metrics.json 失败，将覆盖 path={path}: {e}")
        all_metrics[str(epoch)] = data
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, all_metrics)
        except Exception as e:
            LOGGER.error(f"保存验证指标 JSON 失败 epoch={epoch} path={path}: {e}")

    # ═══════════════════════════════════════════════════════
    # 统一指标构建
    # ═══════════════════════════════════════════════════════

    def _build_val_metrics_dict(
        self,
        epoch: int,
        split: str,
        metrics_dict: dict[str, Any],
        confusion: dict[str, Any] | None,
        overkill_rate: float = 0.0,
        miss_rate: float = 0.0,
    ) -> dict[str, Any]:
        """用验证器返回的实时数据构建统一指标字典。

        由子类 ``_cb_val_end`` 调用，数据来自 validator 而非存储。

        Args:
            epoch: 当前 epoch 编号。
            split: 数据集划分（"train" / "val" / "test"）。
            metrics_dict: ``_metrics_obj_to_dict`` 返回的原始指标字典。
            confusion: 混淆矩阵 {"names": [...], "matrix": [[...]]} 或 None。
            overkill_rate: 过杀率（FP>0 图像占比）。
            miss_rate: 漏检率（FN>0 图像占比）。

        Returns:
            统一指标字典，VM 层追加 ``is_training`` 后转发给 View。
        """
        # ── 按关键字分流 mAP / precision / recall ──
        map_data = {k: v for k, v in metrics_dict.items() if "map" in k.lower()}
        precision_data = {k: v for k, v in metrics_dict.items() if "precision" in k.lower()}
        recall_data = {k: v for k, v in metrics_dict.items() if "recall" in k.lower()}

        # ── 标量提取 ──
        def _scalar(d: dict) -> float:
            if not d:
                return 0.0
            return sum(d.values()) / len(d) if d else 0.0

        p = _scalar(precision_data)
        r = _scalar(recall_data)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        return {
            "epoch":            epoch,
            "split":            split,
            "map":              map_data or None,
            "map_scalar":       _scalar(map_data),
            "precision":        precision_data or None,
            "precision_scalar": p,
            "recall":           recall_data or None,
            "recall_scalar":    r,
            "f1":               f1,
            "overkill_rate":    overkill_rate,
            "miss_rate":        miss_rate,
            "confusion":        confusion,
            "raw":              metrics_dict,
        }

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
