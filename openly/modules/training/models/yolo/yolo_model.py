"""YOLO 模型训练基类 —— 包含 train/val/predict/export 共用逻辑。

定义一组钩子方法供任务子类重写，以适配 classify/detect/segment/
keypoints/obb/rt_detr 等不同任务。
"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO, RTDETR
from ultralytics.data.utils import cv2_readimg
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.engine.validator import BaseValidator
from ultralytics.engine.predictor import BasePredictor
from ultralytics.engine.exporter import Exporter
from ultralytics.nn.tasks import guess_model_scale, torch_safe_load
from ultralytics.utils import LOGGER, PROGRESS_BAR, threaded
from ultralytics.utils.checks import check_yaml

from openly.share.file_io import read_yaml, write_yaml, read_json, write_json

from openly.modules.training.contracts.yolo_param_schema import YoloParams
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.slice_results import SliceResults


class YoloModel(TrainModel):
    """YOLO/RTDETR 模型训练基类。

    提供 train / val / predict / export 全套实现，均使用 ``@threaded`` 在后台线程运行。
    任务子类通过重写钩子方法（以 ``_hook_`` 前缀命名）适配不同任务类型。
    """

    def __init__(self) -> None:
        super().__init__()
        self._params: YoloParams = YoloParams()
        self.pred_labels: dict[str, dict] = {}

    # ═══════════════════════════════════════════════════════
    # 钩子属性 —— 子类重写
    # ═══════════════════════════════════════════════════════

    @property
    def _slice_dataset_path(self) -> str:
        """切片数据集 yaml 路径。"""
        return str(self._exp_dir / "datasets" / "slice" / "dataset.yaml")

    @property
    def _train_cfg_path(self) -> Path:
        """训练配置文件路径。"""
        return self._exp_dir / "cfgs" / "train_cfg.yaml"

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
        """解析训练时的数据集路径。

        Args:
            data_parent: 数据集根目录。

        Returns:
            传递给训练引擎的 data 参数值。
        """
        return str(data_parent / "dataset.yaml")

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

    def _hook_extract_prediction(self, result) -> dict[str, Any]:
        """从 ultralytics 预测结果中提取结构化数据。

        Args:
            result: ultralytics Results 对象。

        Returns:
            包含 boxes/segments/keypoints/obbs/prob/conf/cls 的字典。
        """
        boxes = result.boxes.xywhn if result.boxes is not None else None
        segments = result.masks.xyn if result.masks is not None else None
        keypoints = result.keypoints.xyn if result.keypoints is not None else None
        obbs = result.obb.xyxyxyxyn if result.obb is not None else None
        prob = result.probs.top1 if result.probs is not None else None

        if boxes is not None:
            conf = result.boxes.conf
            cls = result.boxes.cls
        elif obbs is not None:
            conf = result.obb.conf
            cls = result.obb.cls
        elif prob is not None:
            conf = result.probs.top1conf
            cls = prob
        else:
            raise SyntaxError("置信度缺失")

        return {
            "boxes": boxes,
            "segments": segments,
            "keypoints": keypoints,
            "obbs": obbs,
            "prob": prob,
            "conf": conf,
            "cls": cls,
        }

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
        label_file: str,
        conf: torch.Tensor | None,
        cls: torch.Tensor | None,
        bboxes: torch.Tensor | np.ndarray | None = None,
        segments: torch.Tensor | np.ndarray | None = None,
        keypoints: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """保存预测标签为 YOLO TXT 格式。

        Args:
            label_file: 标签输出路径。
            conf: 置信度张量。
            cls: 类别张量。
            bboxes: bbox 张量（xywh 归一化）。
            segments: 分割多边形（可选）。
            keypoints: 关键点（可选）。
        """
        if bboxes is None:
            return
        if not Path(label_file).parent.exists():
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)

        texts = []
        for i in range(len(bboxes)):
            line = (cls[i], *(bboxes[i].view(-1) if isinstance(bboxes[i], torch.Tensor)
                              else bboxes[i].reshape(-1)))
            if segments is not None:
                line = (cls[i], *(segments[i].view(-1) if isinstance(segments[i], torch.Tensor)
                                  else segments[i].reshape(-1)))
            elif keypoints is not None:
                line = (cls[i], *(keypoints[i].view(-1) if isinstance(keypoints[i], torch.Tensor)
                                  else keypoints[i].reshape(-1)))
            line += (conf[i],)
            texts.append(("%g " * len(line)).rstrip() % line)
        with open(label_file, "w") as f:
            f.writelines(text + "\n" for text in texts)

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
        self.training_started.emit()

    def _cb_train_epoch_start(self, trainer: BaseTrainer) -> None:
        self.training_epoch_started.emit(trainer.epoch)

    def _cb_train_epoch_end(self, trainer: BaseTrainer) -> None:
        metrics: dict = getattr(trainer, 'metrics', {})
        self.training_epoch_finished.emit(trainer.epoch, metrics)

    def _cb_train_batch_start(self, trainer: BaseTrainer) -> None:
        self.training_batch_started.emit(trainer.epoch, trainer.batch_idx)

    def _cb_train_batch_end(self, trainer: BaseTrainer) -> None:
        losses: dict[str, float] = {}
        loss_items = getattr(trainer, 'loss_items', None)
        if loss_items is not None:
            losses = dict(zip(trainer.loss_names, loss_items.tolist()))
        self.training_batch_finished.emit(trainer.epoch, trainer.batch_idx, losses)

    def _cb_train_end(self, trainer: BaseTrainer) -> None:
        metrics: dict = getattr(trainer, 'metrics', {})
        self.training_finished.emit(metrics)

    # ── 验证回调 ──────────────────────────────────

    def _cb_val_start(self, validator: BaseValidator) -> None:
        self.val_started.emit()

    def _cb_val_batch_start(self, validator: BaseValidator) -> None:
        self.val_batch_started.emit(validator.batch_i)

    def _cb_val_batch_end(self, validator: BaseValidator) -> None:
        metrics: dict[str, float] = {}
        loss_items = getattr(validator, 'loss_items', None)
        if loss_items is not None:
            metrics = dict(zip(validator.loss_names, loss_items.tolist()))
        self.val_batch_finished.emit(validator.batch_i, metrics)

    def _cb_val_end(self, validator: BaseValidator) -> None:
        metrics: dict = getattr(validator, 'metrics', {})
        self.val_finished.emit(metrics)

    # ── 预测回调 ──────────────────────────────────

    def _cb_predict_start(self, predictor: BasePredictor) -> None:
        self.predict_started.emit()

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

    def get_model_path(self, model: str, scale: str) -> str:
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
            model_path = check_yaml(model)
            s = guess_model_scale(model_path)
            model_cfg = read_yaml(model_path)
            scales = model_cfg.get("scales", {})
            if s != "":
                LOGGER.info(f"模型 {model} 已指定模型尺寸 {s}，无法更改")
            if scales and scale not in scales:
                LOGGER.info(f"模型 {model} 不存在尺寸 {scale}，请在 {list(scales.keys())} 中选择")

            new_model = Path(model)
            if s == "" and scale in scales:
                model_name = Path(model).stem
                names = model_name.split("-")
                names[0] += scale
                new_model = Path(model).with_stem("-".join(names))

            new_model_path = (
                self._exp_dir / "cfgs" / "models" / new_model.name
            )
            if not new_model_path.parent.exists():
                new_model_path.parent.mkdir(parents=True, exist_ok=True)
            write_yaml(new_model_path, model_cfg)
            return str(new_model_path)
        return model

    # ═══════════════════════════════════════════════════════
    # YoloParams 持久化
    # ═══════════════════════════════════════════════════════

    @property
    def _params_path(self) -> Path:
        """参数配置 JSON 文件路径。"""
        return self._exp_dir / "cfgs" / "params.json"

    def load_params(self) -> None:
        """从实验目录加载已保存的参数配置（重写 TrainModel）。

        首次运行时 params.json 不存在，使用默认值并自动填入 project/name。
        """
        data = read_json(self._params_path)
        if not data:
            data["project"] = str(Path(self._proj_path) / "experiments")
            data["name"] = self._exp_name
        self._params = YoloParams(**data)

    def save_params(self) -> None:
        """将当前参数保存到实验目录（重写 TrainModel）。"""
        write_json(self._params_path, self._params.to_dict())

    def update_params(self, **kwargs) -> None:
        """更新训练参数（重写 TrainModel）。

        将 kwargs 中与 YoloParams 字段匹配的键值对写入 self._params。

        Args:
            **kwargs: 要更新的参数键值对，未知键会被忽略。
        """
        for k, v in kwargs.items():
            if hasattr(self._params, k):
                setattr(self._params, k, v)

    # ═══════════════════════════════════════════════════════
    # 训练
    # ═══════════════════════════════════════════════════════

    @threaded
    def train(self) -> None:
        """执行模型训练（@threaded 后台线程）。

        组装数据集路径、校验 resume、选择模型尺度、
        处理预训练权重、创建切片数据集。
        """
        try:
            LOGGER.training = True
            configs = self._params.to_dict()
            configs["exist_ok"] = True
            task = configs.get("task", self._task)

            # ── 数据集路径 ──
            data_parent = self._dataset_dir
            configs["data"] = self._hook_resolve_data_path(data_parent)

            # ── 恢复训练校验 ──
            if configs.get("resume"):
                model_path = configs.get("model", "")
                if model_path in ("last.pt", "best.pt"):
                    model_path = str(self._weights_dir / model_path)
                    configs["model"] = model_path
                assert Path(model_path).exists(), f"模型 {model_path} 不存在"
                assert Path(model_path).suffix in (".pt", ".pth"), (
                    "恢复训练时必须选择一个恢复训练的 pt 模型"
                )
                ckpt = torch_safe_load(model_path)[0]
                if "save_dir" in ckpt.get("train_args", {}):
                    save_dir = str(Path(configs["project"]) / configs["name"])
                    assert save_dir == str(Path(ckpt["train_args"]["save_dir"])), (
                        f"需要恢复训练的模型 {model_path} 与当前实验路径不符，"
                        f"请选择当前实验训练的模型"
                    )

            # ── 验证集存在性检查 ──
            val_path = self._hook_resolve_val_path(configs["data"])
            self._hook_validate_val_exists(val_path)

            # ── 模型尺度 ──
            scale = configs.pop("model_scale", "n")
            model = configs.get("model", "")
            configs["model"] = self.get_model_path(model, scale)

            # ── 加载模型 ──
            model_path = configs.pop("model")
            model = self._hook_create_model(model_path, task)
            self._wire_callbacks(model)

            # ── 预训练权重 ──
            pretrained = configs.pop("pretrained", "")
            if isinstance(pretrained, str) and Path(pretrained).exists():
                model.load(pretrained)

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

            model.overrides["data"] = configs["data"]
            model.train(**configs)
            LOGGER.training = False

        except ProcessLookupError:
            pass
        except Exception as ex:
            self.training_interrupted.emit(str(ex))
            LOGGER.training = False
    # ═══════════════════════════════════════════════════════

    @threaded
    def val(self) -> None:
        """执行模型验证（@threaded 后台线程）。"""
        try:
            LOGGER.valing = True

            train_cfg_path = self._train_cfg_path
            if not train_cfg_path.exists():
                LOGGER.warning("实验未进行过训练，无法获得必要参数")
                return

            train_configs = read_yaml(train_cfg_path)
            configs = self._params.to_dict()
            configs["exist_ok"] = True

            # ── 模型路径 ──
            model_path = configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(self._weights_dir / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            if Path(model_path).suffix not in (".pt", ".pth"):
                raise ValueError("验证时必须选择一个有效的 pt 模型文件")

            # ── 加载模型 ──
            model = self._hook_create_model(model_path, train_configs.pop("task", "detect"))
            self._wire_callbacks(model)

            # ── 数据集 ──
            configs["data"] = str(self._dataset_yaml)

            # ── 切片感知 ──
            if train_configs.get("slice", False):
                slice_sz = max(
                    train_configs.get("slice_w", 256),
                    train_configs.get("slice_h", 256),
                )
                configs["imgsz"] = slice_sz
                configs["data"] = self._slice_dataset_path

            model.val(**configs)
            LOGGER.valing = False

        except Exception as ex:
            self.val_interrupted.emit(str(ex))
            LOGGER.valing = False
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

            train_cfg_path = self._train_cfg_path
            if not train_cfg_path.exists():
                LOGGER.warning("实验未进行过训练，无法获得必要参数")
                return

            train_configs = read_yaml(train_cfg_path)
            configs = self._params.to_dict()
            configs["exist_ok"] = True

            # ── 模型路径 ──
            model_path = configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(self._weights_dir / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            if Path(model_path).suffix not in (".pt", ".pth"):
                raise ValueError("预测时必须选择一个有效的 pt 模型文件")

            # ── 加载模型 ──
            task = train_configs.get("task", "detect")
            model = self._hook_create_model(model_path, task)
            self._wire_callbacks(model)

            # ── 源数据 ──
            src = source
            if configs.get("source", None) == "选中图像":
                src = source
            else:
                src = configs.pop("source", source)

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
            LOGGER.predicting = False

        except Exception as ex:
            self.predict_interrupted.emit(str(ex))
            LOGGER.predicting = False

    # ═══════════════════════════════════════════════════════
    # 导出
    # ═══════════════════════════════════════════════════════

    @threaded
    def export(self) -> None:
        """导出模型（@threaded 后台线程）。"""
        try:
            train_cfg_path = self._train_cfg_path
            if not train_cfg_path.exists():
                LOGGER.warning("实验未进行过训练，无法获得必要参数")
                return

            train_configs = read_yaml(train_cfg_path)
            configs = self._params.to_dict()
            configs["exist_ok"] = True

            # ── 模型路径 ──
            model_path = configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(self._weights_dir / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")

            # ── 加载 ──
            task = train_configs.get("task", "detect")
            model = self._hook_create_model(model_path, task)
            self._wire_callbacks(model)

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
            self.export_interrupted.emit(str(ex))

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

        PROGRESS_BAR.start(
            "Inference", "Start...",
            [0, len(source) if isinstance(source, (list, tuple)) else 0], True,
        )
        predict_ims = []

        for i, img_p in enumerate(source):
            self.predict_image_started.emit(str(img_p))
            img = cv2_readimg(img_p)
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

            self._hook_save_pred_label(
                self._pred_path_for(img_p),
                results.conf,
                results.cls,
                results.nbboxes(ori_w, ori_h),
                results.nsegments(ori_w, ori_h),
            )
            predict_ims.append(str(Path(img_p)))
            self.predict_image_finished.emit(str(img_p), results)
            PROGRESS_BAR.setValue(i + 1, f"{img_p}: {speed:.1f}ms")
            if PROGRESS_BAR.isStop():
                break

        PROGRESS_BAR.close()
        return predict_ims

    # ═══════════════════════════════════════════════════════
    # 结果转换 & 标签保存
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

        for i, result in enumerate(results):
            if i == 0:
                PROGRESS_BAR.start(
                    "Inference", "Start...",
                    [0, len(source_list)], True,
                )

            self.predict_image_started.emit(str(result.path))

            pred = self._hook_extract_prediction(result)
            keypoints = self._hook_encode_keypoints(pred["keypoints"], result)
            nkpt, ndim, keypoints = keypoints

            self._hook_save_pred_label(
                self._pred_path_for(result.path),
                pred["conf"], pred["cls"],
                pred["boxes"], pred["segments"] or pred["obbs"], keypoints,
            )
            predict_ims.append(str(Path(result.path)))
            self.predict_image_finished.emit(str(result.path), result)
            PROGRESS_BAR.setValue(
                i + 1,
                f"{result.path}: {result.speed.get('inference', 0):.1f}ms",
            )
            if PROGRESS_BAR.isStop():
                break

        PROGRESS_BAR.close()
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
                str(self._dataset_dir),
                slice_w, slice_h,
                overlap_w_r, overlap_h_r,
                Path(self._slice_dataset_path).parent,
                bg_scale,
            )
            return True
        except Exception:
            return False
