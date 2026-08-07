"""YOLO 模型训练基类 —— 包含 train/val/predict/export 共用逻辑。

定义一组钩子方法供任务子类重写，以适配 classify/detect/segment/
keypoints/obb/rt_detr 等不同任务。
"""

from __future__ import annotations

import glob as glob_module
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import cv2

from openly.modules.training.models.yolo.ultralytics import YOLO, RTDETR
from openly.modules.training.models.yolo.ultralytics.engine.trainer import BaseTrainer
from openly.modules.training.models.yolo.ultralytics.engine.validator import BaseValidator
from openly.modules.training.models.yolo.ultralytics.engine.predictor import BasePredictor
from openly.modules.training.models.yolo.ultralytics.engine.exporter import Exporter
from openly.modules.training.models.yolo.ultralytics.nn.tasks import guess_model_scale, torch_safe_load
from openly.modules.training.models.yolo.ultralytics.utils import threaded
from openly.share import LOGGER
from openly.modules.training.models.yolo.ultralytics.utils.checks import check_yaml

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Bboxes
from openly.share.Pathes import PATHES
from openly.share.file_io import read_yaml, write_yaml, read_json, write_json, write_txt, write_empty_txt

from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.slice_results import SliceResults
from openly.ui.progressbar_dialog import ProgressBarDialog


class YoloModel(TrainModel):
    """YOLO/RTDETR 模型训练基类。

    提供 train / val / predict / export 全套实现，均使用 ``@threaded`` 在后台线程运行。
    任务子类通过重写钩子方法（以 ``_hook_`` 前缀命名）适配不同任务类型。
    """

    def __init__(self) -> None:
        super().__init__()
        self._params: YOLOParamSchema = YOLOParamSchema()
        self.pred_labels: dict[str, dict] = {}
        self._stop_requested: bool = False  # 中断请求标志，由回调在安全时机写入 trainer.stop
        self._batch_idx: int = -1  # 当前 batch 索引，由 epoch/batch 回调维护
        self._train_lock = threading.Lock()  # 训练互斥锁，防止 @threaded 并发启动多个训练线程

    @property
    def param_schema(self):
        """YOLO 参数配置 schema 实例。"""
        return self._params

    @property
    def params(self) -> dict[str, Any]:
        """当前参数配置字典。"""
        return self._params.get_values()

    # ═══════════════════════════════════════════════════════
    # 钩子属性 —— 子类重写
    # ═══════════════════════════════════════════════════════

    @property
    def _slice_dataset_path(self) -> str:
        """切片数据集 yaml 路径。"""
        return str(PATHES.get_slice_dataset_path())

    @property
    def _train_cfg_path(self) -> Path:
        """训练配置文件路径。"""
        return PATHES.get_train_cfg_path()

    # ═══════════════════════════════════════════════════════
    # 指标转换
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _metrics_obj_to_dict(metrics_obj) -> dict[str, Any]:
        """将 ultralytics 指标对象转换为普通字典。

        ultralytics 的 validator.metrics 是 DetMetrics /
        SegmentMetrics / PoseMetrics / ClassifyMetrics 等对象，
        并非普通 dict。此方法通过 results_dict 属性统一提取为 dict。

        Args:
            metrics_obj: ultralytics 指标对象或普通字典。

        Returns:
            指标名 → 值的字典。入参为空时返回空字典。
        """
        if metrics_obj is None:
            return {}
        if isinstance(metrics_obj, dict):
            return metrics_obj
        # ultralytics 指标对象（DetMetrics / SegmentMetrics / ...）
        if hasattr(metrics_obj, 'results_dict'):
            return metrics_obj.results_dict
        return {}

    # ═══════════════════════════════════════════════════════
    # 钩子方法 —— 子类可按需重写
    # ═══════════════════════════════════════════════════════

    def _hook_create_model(self, model_path: str, task: str) -> YOLO | RTDETR:
        """创建并返回模型实例。

        Args:
            model_path: 模型权重或配置路径。
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。

        Returns:
            YOLO 或 RTDETR 模型实例。
        """
        return YOLO(model_path, task)

    def _hook_resolve_data_path(self, data_parent: Path) -> str:
        """解析训练时的数据集路径，并确保 YAML 中 train/val 符合 YOLO 格式。

        自动修正 dataset.yaml：
        - 移除 ``path`` 字段（ultralytics 自动以 yaml 所在目录为根目录）
        - ``train`` 设为 ``train/images``
        - ``val`` 设为 ``val/images``

        Args:
            data_parent: 数据集根目录。

        Returns:
            传递给训练引擎的 data 参数值（dataset.yaml 路径）。
        """
        yaml_path = data_parent / "dataset.yaml"
        if yaml_path.exists():
            data = read_yaml(yaml_path)
            corrected = False

            # ── 移除 path 字段（ultralytics 回退到 yaml 父目录） ──
            if "path" in data:
                del data["path"]
                corrected = True

            # ── 修正 train ──
            if data.get("train") != "train/images":
                data["train"] = "train/images"
                corrected = True

            # ── 修正 val ──
            if data.get("val") != "val/images":
                data["val"] = "val/images"
                corrected = True

            if corrected:
                write_yaml(yaml_path, data)
                LOGGER.info(f"已修正数据集 YAML 路径配置 path={yaml_path}")

        return str(yaml_path)

    def _hook_resolve_val_path(self, data_path: str) -> Path:
        """解析验证集路径。

        Args:
            data_path: 已解析的数据集路径字符串。

        Returns:
            验证集目录路径。
        """
        return Path(data_path).parent / "val"

    def _hook_validate_val_exists(self, val_path: Path) -> None:
        """验证验证集样本存在性，不存在则抛出 AssertionError。

        Args:
            val_path: 验证集目录路径。
        """
        vals = glob_module.glob(str(val_path / "**" / "**.txt"), recursive=True)
        assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"

    def _hook_supports_sahi(self) -> bool:
        """是否支持 SAHI 切片预测/训练。"""
        return True

    def _hook_extract_slice_segments(self, result):
        """从 SAHI 切片结果中提取分割多边形（如有）。

        Args:
            result: ultralytics Results 对象。

        Returns:
            分割多边形 (N, *, 2) 或 None。
        """
        return result.masks.xy if result.masks is not None else None

    def _hook_sahi_concat(self, slice_results: list[SliceResults], ori_w: int, ori_h: int) -> SliceResults:
        """SAHI 切片结果合并策略。

        Args:
            slice_results: 切片结果列表。
            ori_w: 原图宽度。
            ori_h: 原图高度。

        Returns:
            合并后的 SliceResults。
        """
        return SliceResults.box_concate(slice_results)

    def _hook_extract_prediction(self, result) -> AnnotationInstances:
        """从 ultralytics 预测结果中提取结构化数据（detect 默认：boxes）。

        子类重写此方法以提取任务特定的数据类型。

        Args:
            result: ultralytics Results 对象。

        Returns:
            AnnotationInstances 对象。
        """
        boxes = result.boxes.xyxyn if result.boxes is not None else None
        if boxes is None:
            raise SyntaxError("预测结果中无检测框数据")

        boxes_list = AnnotationInstances._array_to_boxes(
            boxes, cls=result.boxes.cls, conf=result.boxes.conf,
        )
        return AnnotationInstances(
            bboxes=Bboxes(boxes_list) if boxes_list else None,
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _hook_encode_keypoints(self, keypoints, result) -> tuple:
        """编码关键点数据（含可见性标记）。

        Args:
            keypoints: 归一化关键点张量 (N, nkpt, ndim)。
            result: ultralytics Results 对象。

        Returns:
            (nkpt, ndim, 处理后的 keypoints 张量)。
        """
        nkpt, ndim = 0, 0
        if keypoints is not None:
            nkpt, ndim = keypoints.shape[1:]
            if result.keypoints.has_visible:
                keypoints = (
                    torch.cat([keypoints, result.keypoints.conf], -1)
                    if isinstance(keypoints, torch.Tensor)
                    else np.concatenate([keypoints, result.keypoints.conf], -1)
                )
        return nkpt, ndim, keypoints

    def _hook_save_pred_label(
        self,
        anno: AnnotationInstances,
    ) -> None:
        """保存预测标签为 YOLO TXT 格式。

        标签输出路径通过 ``_pred_path_for(anno.im_file)`` 推导。

        Args:
            anno: AnnotationInstances 对象。
        """
        try:
            label_file = self._pred_path_for(anno.im_file)
            if not Path(label_file).parent.exists():
                Path(label_file).parent.mkdir(parents=True, exist_ok=True)
            write_txt(label_file, anno.get_yolo_data())
        except Exception as e:
            LOGGER.error(f"保存预测标签失败 file={anno.im_file}: {e}")

    def _hook_get_model_items(self, task: str) -> list[str] | None:
        """获取模型选项列表（用于 UI）。

        Args:
            task: 任务名称。

        Returns:
            模型选项列表，或 None 表示使用默认逻辑。
        """
        return None

    # ═══════════════════════════════════════════════════════
    # 模型加载 & 路径
    # ═══════════════════════════════════════════════════════

    def _wire_callbacks(self, model: YOLO | RTDETR) -> None:
        """将 ultralytics 回调桥接到 TrainModel 信号。

        在每次 train/val/predict/export 前调用，
        将 ultralytics 引擎的阶段性事件转发为 Qt 信号。

        Args:
            model: 已加载的 YOLO/RTDETR 模型实例。
        """
        # ── 训练 ──
        model.add_callback("on_train_start", self._cb_train_start)
        model.add_callback("on_train_epoch_start", self._cb_train_epoch_start)
        model.add_callback("on_train_epoch_end", self._cb_train_epoch_end)
        model.add_callback("on_train_batch_start", self._cb_train_batch_start)
        model.add_callback("on_train_batch_end", self._cb_train_batch_end)
        model.add_callback("on_train_end", self._cb_train_end)
        # ── 验证 ──
        model.add_callback("on_val_start", self._cb_val_start)
        model.add_callback("on_val_batch_start", self._cb_val_batch_start)
        model.add_callback("on_val_batch_end", self._cb_val_batch_end)
        model.add_callback("on_val_end", self._cb_val_end)
        # ── 预测 ──
        model.add_callback("on_predict_start", self._cb_predict_start)
        model.add_callback("on_predict_end", self._cb_predict_end)
        # ── 导出 ──
        model.add_callback("on_export_start", self._cb_export_start)
        model.add_callback("on_export_end", self._cb_export_end)

    # ── 训练回调 ──────────────────────────────────

    def _cb_train_start(self, trainer: BaseTrainer) -> None:
        if self._stop_requested:
            trainer.stop = True  # interrupt() 在 on_train_start 之前被调用，补设 stop
        self.training_started.emit(trainer.epochs)

    def _cb_train_epoch_start(self, trainer: BaseTrainer) -> None:
        self._batch_idx = -1  # 每个 epoch 开始时重置 batch 计数器
        self.training_epoch_started.emit(trainer.epoch)

    def _cb_train_epoch_end(self, trainer: BaseTrainer) -> None:
        if self._stop_requested:
            trainer.stop = True  # 每个 epoch 结束时检查中断请求，安全置位
        self._current_epoch = trainer.epoch
        # ── 训练损失 ──
        loss_dict = trainer.label_loss_items(trainer.loss_items)
        if loss_dict and isinstance(loss_dict, dict):
            self._update_loss(trainer.epoch, loss_dict)
        self.training_epoch_finished.emit(trainer.epoch)

    def _cb_train_batch_start(self, trainer: BaseTrainer) -> None:
        self._batch_idx += 1
        self.training_batch_started.emit(trainer.epoch, self._batch_idx)

    def _cb_train_batch_end(self, trainer: BaseTrainer) -> None:
        loss_dict = trainer.label_loss_items(trainer.loss_items)
        losses: dict[str, float] = loss_dict if isinstance(loss_dict, dict) else {}
        self.training_batch_finished.emit(trainer.epoch, self._batch_idx, losses)

    def _cb_train_end(self, trainer: BaseTrainer) -> None:
        self._trainer = None
        if self._stop_requested:
            return  # 中断退出时不发 training_finished，由 train() 方法发 training_interrupted
        self.training_finished.emit()

    # ── 验证回调 ──────────────────────────────────

    def _cb_val_start(self, validator: BaseValidator) -> None:
        self.val_started.emit(len(validator.dataloader))

    def _cb_val_batch_start(self, validator: BaseValidator) -> None:
        self.val_batch_started.emit(validator.batch_i)

    def _cb_val_batch_end(self, validator: BaseValidator) -> None:
        # validator 不暴露 per-batch loss_items；losses 在 _cb_val_end 中通过 metrics 获取
        self.val_batch_finished.emit(validator.batch_i, {})

    def _cb_val_end(self, validator: BaseValidator) -> None:
        # validator.metrics 是 DetMetrics / SegmentMetrics 等对象，非 dict
        metrics_obj = getattr(validator, 'metrics', None)
        metrics_dict = self._metrics_obj_to_dict(metrics_obj)
        self._update_metrics(self._current_epoch, metrics_dict)
        # 混淆矩阵是 validator 上的 ConfusionMatrix 对象
        confusion = getattr(validator, 'confusion_matrix', None)
        if confusion is not None:
            matrix = confusion.matrix
            if hasattr(matrix, 'tolist'):
                matrix = matrix.tolist()
            # 类别名称从 ConfusionMatrix.names 获取，与 plot() 逻辑一致
            names_dict = getattr(confusion, 'names', None) or {}
            names = list(names_dict.values())
            task = getattr(confusion, 'task', 'detect')
            if task not in {"classify", "semantic"}:
                names = [*names, "background"]
            self._update_confusion(names, matrix)
        self.val_finished.emit()

    # ── 预测回调 ──────────────────────────────────

    def _cb_predict_start(self, predictor: BasePredictor) -> None:
        pass  # predict_started 在 predict() 中发射（含 total_num）

    def _cb_predict_end(self, predictor: BasePredictor) -> None:
        pass  # predict_finished 在 predict() 中携带实际 labels 发射

    # ── 导出回调 ──────────────────────────────────

    def _cb_export_start(self, exporter: Exporter) -> None:
        self.export_started.emit()

    def _cb_export_end(self, exporter: Exporter) -> None:
        self.export_finished.emit(str(exporter.file))

    # ═══════════════════════════════════════════════════════
    # 模型加载 & 路径（续）
    # ═══════════════════════════════════════════════════════

    def _resolve_scale_model_path(self, model: str, scale: str) -> str:
        """解析模型路径，支持 yaml 配置复制和模型尺度选择 (n/s/m/l/x)。

        若 model 为 yaml 配置，复制到实验路径下并重命名。

        Args:
            model: 模型路径或配置名。
            scale: 模型尺度。

        Returns:
            最终模型路径。
        """
        model = str(model)
        if Path(model).suffix in (".yaml", ".yam"):
            try:
                model_path = check_yaml(model)
                s = guess_model_scale(model_path)
                model_cfg = read_yaml(model_path)
                scales = model_cfg.get("scales", {})
                if s != "":
                    LOGGER.info(f"模型 {model} 已指定模型尺寸 {s}，无法更改")
                    return model
                if scales and scale not in scales:
                    LOGGER.info(f"模型 {model} 不存在尺寸 {scale}，请在 {list(scales.keys())} 中选择")
                    return model
                
                new_model = Path(model)
                if s == "" and scale in scales:
                    model_name = Path(model).stem
                    names = model_name.split("-")
                    names[0] += scale
                    new_model = Path(model).with_stem("-".join(names))

                new_model_path = (
                    PATHES.get_models_dir() / new_model.name
                )
                if not new_model_path.parent.exists():
                    new_model_path.parent.mkdir(parents=True, exist_ok=True)
                write_yaml(new_model_path, model_cfg)
                return str(new_model_path)
            except Exception as e:
                LOGGER.error(f"解析scale模型路径失败 model={model} scale={scale}: {e}")
                return model
        return model

    # ═══════════════════════════════════════════════════════
    # 参数持久化
    # ═══════════════════════════════════════════════════════

    def _make_default_params(self) -> dict:
        """首次运行时自动填入 project/name 的默认参数（重写 TrainModel）。"""
        result = super()._make_default_params()
        result["values"]["project"] = str(PATHES.get_experiments_root())
        result["values"]["name"] = PATHES.experiment_dir.name
        return result

    def update_params(self, **kwargs) -> None:
        """更新训练参数（重写 TrainModel）。

        将 kwargs 中与 YOLOParamSchema 参数匹配的键值对写入 self._params。

        Args:
            **kwargs: 要更新的参数键值对，未知键会被忽略。
        """
        for k, v in kwargs.items():
            task = self._params._values.get("task") or "detect"
            self._params.on_value_changed(k, v, "train", task)

    # ═══════════════════════════════════════════════════════
    # 参数准备（train/val/predict/export 共用）
    # ═══════════════════════════════════════════════════════

    def _prepare_configs(self) -> dict[str, Any]:
        """准备并清理参数字典（所有操作共用）。

        自动解析 data 数据集路径和 model 模型路径。

        Returns:
            已清理且设置 exist_ok=True 的参数字典。
        """
        configs = self._clean_params(self._params.get_values())
        configs["project"] = str(PATHES.get_experiments_root())
        configs["name"] = PATHES.experiment_dir.name
        configs["exist_ok"] = True
        configs["data"] = self._hook_resolve_data_path(PATHES.get_dataset_dir())
        self._resolve_model_path(configs)
        return configs

    def _clean_params(self, configs: dict[str, Any]) -> dict[str, Any]:
        """清理参数：移除默认值为空字符串且当前值也为空的 string 参数。

        YOLO trainer 对空字符串参数与不传该参数的处理不同
        （如 ``distill_model=""`` 不等于未设置），
        因此需要移除用户未主动设置的字符串参数，让 trainer 使用内置默认值。
        """
        for key, param_def in type(self._params)._iter_params():
            if (
                param_def.param_type == "string"
                and param_def.default == ""
                and configs.get(key) == ""
            ):
                del configs[key]
        return configs

    def _read_train_config(self) -> dict[str, Any] | None:
        """读取训练配置文件。

        val/predict/export 共用：若实验未进行过训练则记录警告并返回 None，
        由调用方据此提前返回。

        Returns:
            训练配置字典；若配置文件不存在则返回 None。
        """
        if not self._train_cfg_path.exists():
            LOGGER.warning("实验未进行过训练，无法获得必要参数")
            return None
        return read_yaml(self._train_cfg_path)

    def _resolve_model_path(self, configs: dict[str, Any]) -> None:
        """原地解析 configs 中的 model 路径为绝对路径。

        .yaml/.yml/.yam → 解析模型尺度并写入 configs["model"]，
        .pt/.pth 相对文件名 → weights 目录绝对路径。

        Raises:
            ValueError: 未选择模型路径。
            FileNotFoundError: 模型文件不存在。
        """
        model_path = configs.get("model", "")
        if not model_path:
            raise ValueError("未选择模型路径")
        if model_path.endswith((".yaml", ".yml", ".yam")):
            configs["model"] = self._resolve_scale_model_path(
                model_path, configs.pop("model_scale", "n"),
            )
            return
        if model_path.endswith((".pt", ".pth")):
            model_path = str(PATHES.get_weights_dir() / model_path)
        if not Path(model_path).exists():
            raise FileNotFoundError(f"模型文件 {model_path} 不存在")
        configs["model"] = model_path

    def _load_model_with_callbacks(self, model_path: str, task: str) -> YOLO | RTDETR:
        """创建模型实例并连接回调（所有操作共用）。

        Args:
            model_path: 模型权重路径。
            task: 任务类型。

        Returns:
            已连接回调的 YOLO/RTDETR 模型实例。
        """
        model = self._hook_create_model(model_path, task)
        self._wire_callbacks(model)
        return model

    # ═══════════════════════════════════════════════════════
    # 训练
    # ═══════════════════════════════════════════════════════

    @threaded
    def train(self) -> None:
        """执行模型训练（@threaded 后台线程）。

        组装数据集路径、校验 resume、选择模型尺度、
        处理预训练权重、创建切片数据集。
        """
        if not self._train_lock.acquire(blocking=False):
            LOGGER.warning("训练已在运行中，忽略重复调用")
            return
        try:
            configs = self._prepare_configs()
            task = configs.get("task", "detect")

            # ── 恢复训练校验 ──
            if configs.get("resume"):
                model_path = configs.get("model", "")
                ckpt = torch_safe_load(model_path)[0]
                if "save_dir" in ckpt.get("train_args", {}):
                    save_dir = str(Path(configs["project"]) / configs["name"])
                    assert save_dir == str(Path(ckpt["train_args"]["save_dir"])), (
                        f"需要恢复训练的模型 {model_path} 与当前实验路径不符，"
                        f"请选择当前实验训练的模型"
                    )

            # ── 验证集存在性检查 ──
            data_yaml = read_yaml(configs["data"])
            if configs["split"] == "val":
                val_path = self._hook_resolve_val_path(configs["data"])
                self._hook_validate_val_exists(val_path)
                data_yaml["val"] = "val/images"
                write_yaml(configs["data"], data_yaml)
            elif configs["split"] == "train":
                data_yaml["val"] = "train/images"
                write_yaml(configs["data"], data_yaml)

            # ── 加载模型 ──
            model_path = configs.pop("model")
            model = self._load_model_with_callbacks(model_path, task)

            # ── 预训练权重 ──
            pretrained = configs.pop("pretrained", "")
            if isinstance(pretrained, str) and Path(pretrained).exists():
                model.load(pretrained)

            if self._stop_requested:
                self.training_interrupted.emit("训练已被用户中断")
                return

            # ── 切片数据集 ──
            do_slice = configs.pop("slice", False)
            slice_w = configs.pop("slice_w", max(256, configs.get("imgsz", 640)))
            slice_h = configs.pop("slice_h", max(256, configs.get("imgsz", 640)))
            slice_overlap_w_r = configs.pop("slice_overlap_w_r", 0.25)
            slice_overlap_h_r = configs.pop("slice_overlap_h_r", 0.25)
            bg_scale = configs.pop("bg_scale", 0.5)

            if do_slice and self._hook_supports_sahi():
                if configs.get("resume"):
                    slice_data = read_yaml(self._slice_dataset_path)
                    slice_sz = max(
                        slice_data.get("slice_w", 256),
                        slice_data.get("slice_h", 256),
                    )
                    configs["imgsz"] = slice_sz
                    configs["data"] = self._slice_dataset_path
                else:
                    if self._slice_dataset(
                        slice_w, slice_h, slice_overlap_w_r,
                        slice_overlap_h_r, bg_scale,
                    ):
                        configs["imgsz"] = max(slice_w, slice_h)
                        configs["data"] = self._slice_dataset_path
                    else:
                        LOGGER.warning("切分数据集失败，将默认不使用切分数据集")

            if self._stop_requested:
                self.training_interrupted.emit("训练已被用户中断")
                return

            model.overrides["data"] = configs["data"]
            model.train(**configs)

        except ProcessLookupError:
            LOGGER.warning("训练进程查找失败，可能已被外部终止")
        except Exception as ex:
            LOGGER.exception(
                f"训练异常 task={task} "
                f"experiment={configs.get('name', 'unknown')} "
                f"data={configs.get('data', 'unknown')}: {ex}"
            )
        finally:
            # ── 恢复 data.yaml 原始 val 设置 ──
            try:
                data_yaml = read_yaml(configs["data"])
                if data_yaml.get("val") == "train/images":
                    data_yaml["val"] = "val/images"
                    write_yaml(configs["data"], data_yaml)
            except Exception:
                pass
            self._train_lock.release()

    # ═══════════════════════════════════════════════════════
    # 验证
    # ═══════════════════════════════════════════════════════

    @threaded
    def val(self) -> None:
        """执行模型验证（@threaded 后台线程）。"""
        try:
            LOGGER.valing = True

            train_configs = self._read_train_config()
            if train_configs is None:
                return

            configs = self._prepare_configs()
            model_path = configs.pop("model")
            model = self._load_model_with_callbacks(
                model_path, train_configs.pop("task", "detect"),
            )

            # ── 切片感知 ──
            if train_configs.get("slice", False):
                configs["imgsz"] = max(
                    train_configs.get("slice_w", 256),
                    train_configs.get("slice_h", 256),
                )
                configs["data"] = self._slice_dataset_path

            model.val(**configs)
            LOGGER.valing = False

        except Exception as ex:
            LOGGER.error(f"验证异常: {ex}")
            self.val_interrupted.emit(str(ex))
            LOGGER.valing = False

    # ═══════════════════════════════════════════════════════
    # 预测
    # ═══════════════════════════════════════════════════════

    @threaded
    def predict(self, source: str | list[str] | None = None) -> None:
        """执行模型预测（@threaded 后台线程）。

        结果通过 ``Predict_Finish_Signal`` 发回。

        Args:
            source: 图像路径或路径列表。
        """
        try:
            LOGGER.predicting = True

            train_configs = self._read_train_config()
            if train_configs is None:
                return

            configs = self._prepare_configs()
            model_path = configs.pop("model")
            task = train_configs.get("task", "detect")
            model = self._load_model_with_callbacks(model_path, task)

            # ── 源数据 ──
            src = source
            if configs.get("source", None) == "选中图像":
                src = source
            else:
                src = configs.pop("source", source)

            # ── 发射预测总数 ──
            source_list = src if isinstance(src, (list, tuple)) else [src]
            self.predict_started.emit(len(source_list))

            # ── 执行预测 ──
            configs["save_txt"] = False  # 由 _hook_save_pred_label 统一处理

            if train_configs.get("slice", False) and self._hook_supports_sahi():
                slice_w = train_configs.get("slice_w", 256)
                slice_h = train_configs.get("slice_h", 256)
                slice_overlap_w_r = train_configs.get("slice_overlap_w_r", 0.25)
                slice_overlap_h_r = train_configs.get("slice_overlap_h_r", 0.25)
                configs["imgsz"] = max(slice_w, slice_h)
                labels = self._sahi_predict(
                    model, src, slice_w, slice_h,
                    slice_overlap_w_r, slice_overlap_h_r, configs,
                )
            else:
                results = model.predict(source=src, stream=True, **configs)
                labels = self._results2labels(results, src)

            self.predict_finished.emit(labels)

        except Exception as ex:
            LOGGER.error(f"预测异常: {ex}")
            LOGGER.predicting = False

    # ═══════════════════════════════════════════════════════
    # 导出
    # ═══════════════════════════════════════════════════════

    @threaded
    def export(self) -> None:
        """导出模型（@threaded 后台线程）。"""
        try:
            train_configs = self._read_train_config()
            if train_configs is None:
                return

            configs = self._prepare_configs()
            model_path = configs.pop("model")
            task = train_configs.get("task", "detect")
            model = self._load_model_with_callbacks(model_path, task)

            # ── 设备 ──
            device = "cpu" if configs.get("device", "").lower() == "cpu" else "cuda"
            configs["device"] = device

            # ── 切片感知 imgsz ──
            if train_configs.get("slice", False):
                configs["imgsz"] = max(
                    train_configs.get("slice_w", 256),
                    train_configs.get("slice_h", 256),
                )

            model.export(**configs)

        except Exception as ex:
            LOGGER.error(f"导出异常: {ex}")
            self.export_interrupted.emit(str(ex))

    # ═══════════════════════════════════════════════════════
    # 中断
    # ═══════════════════════════════════════════════════════

    def interrupt(self) -> None:
        """中断当前运行的模型操作（重写 TrainModel）。

        仅设置中断请求标志，实际的 ``trainer.stop = True``
        由 ``_cb_train_start`` 和 ``_cb_train_epoch_end`` 回调执行，
        保证在安全的时机写入，不会被训练循环覆盖。
        """
        self._stop_requested = True

    # ═══════════════════════════════════════════════════════
    # SAHI 切片预测
    # ═══════════════════════════════════════════════════════

    def _sahi_predict(
        self,
        model: YOLO | RTDETR,
        source: list[str],
        slice_w: int,
        slice_h: int,
        slice_overlap_w_r: float,
        slice_overlap_h_r: float,
        configs: dict[str, Any],
    ) -> list[str]:
        """SAHI 切片预测：对每张图切片→推理→合并→保存标签。

        Args:
            model: 已加载的模型。
            source: 图像路径列表。
            slice_w: 切片宽度。
            slice_h: 切片高度。
            slice_overlap_w_r: 水平重叠率。
            slice_overlap_h_r: 垂直重叠率。
            configs: 传递给 model.predict 的额外参数。

        Returns:
            已预测的图像路径列表。
        """
        from openly.data.slicing import get_sahi_slices

        total = len(source) if isinstance(source, (list, tuple)) else 0
        dialog = ProgressBarDialog.start("Inference", "Start...", [0, total])
        predict_ims = []

        for i, img_p in enumerate(source):
            self.predict_image_started.emit(i, str(img_p))
            img = cv2.imread(img_p)
            ori_h, ori_w = img.shape[:2]
            slices = get_sahi_slices(
                ori_w, ori_h, slice_w, slice_h,
                slice_overlap_w_r, slice_overlap_h_r,
            )
            slice_results = []
            speed = 0.0
            for slc in slices:
                slice_img = img[slc[1]:slc[3], slc[0]:slc[2]]
                result = model.predict(slice_img, stream=False, predictor=None, **configs)[0]
                boxes = result.boxes.xywh if result.boxes is not None else None
                segments = self._hook_extract_slice_segments(result)
                conf = result.boxes.conf if result.boxes is not None else None
                cls = result.boxes.cls if result.boxes is not None else None
                slice_results.append(SliceResults(boxes, segments, conf, cls, slc))
                speed += result.speed.get("inference", 0)

            results = self._hook_sahi_concat(slice_results, ori_w, ori_h)

            # ── SliceResults → AnnotationInstances ──
            bboxes_n = results.nbboxes(ori_w, ori_h)  # 归一化 xywh
            segments_n = results.nsegments(ori_w, ori_h)  # 归一化 segments

            # xywh → xyxy
            boxes_list = None
            if bboxes_n is not None and len(bboxes_n):
                if isinstance(bboxes_n, torch.Tensor):
                    bboxes_np = bboxes_n.cpu().numpy()
                else:
                    bboxes_np = np.asarray(bboxes_n)
                bboxes_xyxy = np.zeros_like(bboxes_np)
                bboxes_xyxy[:, 0] = bboxes_np[:, 0] - bboxes_np[:, 2] / 2  # x1 = cx - w/2
                bboxes_xyxy[:, 1] = bboxes_np[:, 1] - bboxes_np[:, 3] / 2  # y1 = cy - h/2
                bboxes_xyxy[:, 2] = bboxes_np[:, 0] + bboxes_np[:, 2] / 2  # x2 = cx + w/2
                bboxes_xyxy[:, 3] = bboxes_np[:, 1] + bboxes_np[:, 3] / 2  # y2 = cy + h/2
                boxes_list = AnnotationInstances._array_to_boxes(
                    bboxes_xyxy, cls=results.cls, conf=results.conf,
                )

            segments = AnnotationInstances._array_to_segments(
                segments_n, cls=results.cls, conf=results.conf,
            )

            anno = AnnotationInstances(
                bboxes=Bboxes(boxes_list) if boxes_list else None,
                segments=segments,
                normalized=True,
                ori_shape=(ori_h, ori_w),
                im_file=img_p,
            )
            self._hook_save_pred_label(anno)
            predict_ims.append(str(Path(img_p)))
            self.predict_image_finished.emit(i, str(img_p), results)
            dialog.set_value(i + 1, f"{img_p}: {speed:.1f}ms")
            if dialog.is_stop_requested:
                break

        dialog.accept_close()
        return predict_ims

    # ═══════════════════════════════════════════════════════
    # 结果转换 & 标签保存
    # ═══════════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════════

    def _results2labels(
        self,
        results,
        source: str | list[str],
    ) -> list[str]:
        """将 ultralytics 预测结果转换为标签格式并保存。

        Args:
            results: ultralytics Results 生成器。
            source: 图像源路径列表。

        Returns:
            已预测的图像路径列表。
        """
        predict_ims = []
        source_list = source if isinstance(source, (list, tuple)) else [source]
        dialog: ProgressBarDialog | None = None

        for i, result in enumerate(results):
            if i == 0:
                dialog = ProgressBarDialog.start(
                    "Inference", "Start...",
                    [0, len(source_list)],
                )

            self.predict_image_started.emit(i, str(result.path))

            pred = self._hook_extract_prediction(result)

            self._hook_save_pred_label(pred)
            predict_ims.append(str(Path(result.path)))
            self.predict_image_finished.emit(i, str(result.path), result)
            dialog.set_value(
                i + 1,
                f"{result.path}: {result.speed.get('inference', 0):.1f}ms",
            )
            if dialog.is_stop_requested:
                break

        if dialog:
            dialog.accept_close()
        return predict_ims

    # ═══════════════════════════════════════════════════════
    # 切片数据集
    # ═══════════════════════════════════════════════════════

    def _slice_dataset(
        self,
        slice_w: int,
        slice_h: int,
        overlap_w_r: float,
        overlap_h_r: float,
        bg_scale: float,
    ) -> bool:
        """创建切片数据集。

        使用数据集目录路径直接从文件系统解析，
        不再依赖 DatasetModel 对象。

        Args:
            slice_w: 切片宽度。
            slice_h: 切片高度。
            overlap_w_r: 水平重叠率。
            overlap_h_r: 垂直重叠率。
            bg_scale: 背景比例。

        Returns:
            成功返回 True。
        """
        try:
            from openly.data.slicing import createSliceDataset

            createSliceDataset(
                str(PATHES.get_dataset_dir()),
                slice_w, slice_h,
                overlap_w_r, overlap_h_r,
                Path(self._slice_dataset_path).parent,
                bg_scale,
            )
            return True
        except Exception as e:
            LOGGER.error(f"创建切片数据集失败 w={slice_w} h={slice_h}: {e}")
            return False
