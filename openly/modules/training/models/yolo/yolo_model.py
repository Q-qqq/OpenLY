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
from openly.share.logging_ import disable_tqdm_capture, enable_tqdm_capture
from openly.modules.training.models.yolo.ultralytics.engine.predictor import BasePredictor
from openly.modules.training.models.yolo.ultralytics.engine.exporter import Exporter
from openly.modules.training.models.yolo.ultralytics.nn.tasks import guess_model_scale, torch_safe_load
from openly.modules.training.models.yolo.ultralytics.utils import threaded
from openly.modules.training.contracts.yolo_utils import (
    get_pt_task,
    get_pt_model_info,
    get_model_stride,
    round_to_stride,
)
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
        self._original_val: str | None = None  # 原始 val 路径，用于训练/验证后恢复
        self._train_loss_names: tuple[str, ...] | None = None  # 从 trainer 获取的 loss 分量名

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

    def _hook_resolve_data_path(
        self, data_parent: Path, split: str, param_group: str,
    ) -> tuple[str, str]:
        """解析数据集路径，返回 (data_path, effective_split)。

        - train：修改 yaml 的 ``val`` 来控制训练中的验证集
        - val：不修改 yaml 的 ``val``，验证集为空时回退 split 为 train

        同时保存原始 val 值到 ``self._original_val``，供
        ``_hook_restore_data_path`` 恢复。

        Args:
            data_parent: 数据集根目录。
            split: 用户选择的分割方式（"train" / "val"）。
            param_group: 当前操作分组（"train" / "val"）。

        Returns:
            (data_path, effective_split): yaml 路径和实际生效的 split。
        """
        effective_split = split
        yaml_path = data_parent / "dataset.yaml"
        if yaml_path.exists():
            data = read_yaml(yaml_path)
            corrected = False

            # ── 保存原始 val 以便恢复 ──
            self._original_val = data.get("val")

            # ── 移除 path 字段（ultralytics 回退到 yaml 父目录） ──
            if "path" in data:
                del data["path"]
                corrected = True

            # ── 修正 train ──
            if data.get("train") != "train/images":
                data["train"] = "train/images"
                corrected = True

            # ── 修正 val / split ──
            if param_group == "train":
                # train：修改 yaml 的 val 来控制训练中的验证集
                if split == "train":
                    if data.get("val") != "train/images":
                        data["val"] = "train/images"
                        corrected = True
                elif split == "val":
                    val_path = self._hook_resolve_val_path(str(yaml_path))
                    try:
                        self._hook_validate_val_exists(val_path)
                    except AssertionError:
                        LOGGER.exception(f"验证集为空 path={val_path}，回退为 train/images")
                        if data.get("val") != "train/images":
                            data["val"] = "train/images"
                            corrected = True
                        effective_split = "train"
                    else:
                        if data.get("val") != "val/images":
                            data["val"] = "val/images"
                            corrected = True
            else:
                # val：不修改 yaml，验证集为空时回退 split
                if split == "val":
                    val_path = self._hook_resolve_val_path(str(yaml_path))
                    try:
                        self._hook_validate_val_exists(val_path)
                    except AssertionError:
                        LOGGER.exception(f"验证集为空 path={val_path}，回退为 train")
                        effective_split = "train"

            if corrected:
                write_yaml(yaml_path, data)
                LOGGER.info(f"已修正数据集 YAML 路径配置 path={yaml_path}")

            # ── 检查训练集非空 ──
            self._hook_validate_train_exists(yaml_path)

        return str(yaml_path), effective_split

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

    def _hook_validate_train_exists(self, yaml_path: Path) -> None:
        """验证训练集样本存在性，不存在则抛出 AssertionError。

        Args:
            yaml_path: dataset.yaml 路径。
        """
        train_path = yaml_path.parent / "train"
        imgs = glob_module.glob(str(train_path / "**" / "*.jpg"), recursive=True)
        imgs += glob_module.glob(str(train_path / "**" / "*.png"), recursive=True)
        imgs += glob_module.glob(str(train_path / "**" / "*.bmp"), recursive=True)
        assert imgs, "数据集中不存在训练样本，请至少添加一个训练集样本"

    def _hook_restore_data_path(self) -> None:
        """恢复 data.yaml 中 val 的原始值。

        在 train/val/predict/export 完成后调用，
        将 val 路径还原为 ``_hook_resolve_data_path`` 修改前的值。
        子类（如分类任务）可重写为空操作。
        """
        if self._original_val is None:
            return
        try:
            yaml_path = PATHES.get_dataset_dir() / "dataset.yaml"
            if yaml_path.exists():
                data = read_yaml(yaml_path)
                if data.get("val") != self._original_val:
                    data["val"] = self._original_val
                    write_yaml(yaml_path, data)
        except Exception:
            pass

    def _hook_supports_sahi(self) -> bool:
        """是否支持 SAHI 切片预测/训练。"""
        return True

    def _hook_ensure_semantic_masks(self, data_yaml: str) -> str:
        """确保语义分割训练数据就绪，返回实际使用的数据路径。

        基类默认透传；``YoloSemantic`` 覆写为生成掩膜与训练专用 yaml。

        Args:
            data_yaml: 当前数据 yaml 路径。

        Returns:
            实际使用的数据 yaml 路径。
        """
        return data_yaml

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
        except Exception:
            LOGGER.exception(f"保存预测标签失败 file={anno.im_file}")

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
        # ── fit（train+val 循环级别，训练中验证指标在此更新） ──
        model.add_callback("on_fit_epoch_end", self._cb_fit_epoch_end)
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
        self._train_loss_names = tuple(trainer.loss_names)  # 缓存 loss 分量名，供 _cb_val_end 使用
        self._metrics_model.clear()  # 清空旧指标数据，新训练从零开始
        self.training_started.emit(trainer.epochs)

    def _cb_train_epoch_start(self, trainer: BaseTrainer) -> None:
        self._batch_idx = -1  # 每个 epoch 开始时重置 batch 计数器
        self.training_epoch_started.emit(trainer.epoch)

    def _cb_train_epoch_end(self, trainer: BaseTrainer) -> None:
        if self._stop_requested:
            trainer.stop = True  # 每个 epoch 结束时检查中断请求，安全置位
        self._current_epoch = trainer.epoch
        # ── 训练损失 → 持久化 + 即时信号（不等验证） ──
        loss_dict = trainer.label_loss_items(trainer.loss_items)
        if loss_dict and isinstance(loss_dict, dict):
            self._metrics_model.update_loss(trainer.epoch, loss_dict)
            self.training_loss_updated.emit({"epoch": trainer.epoch, "loss": loss_dict})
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

    # ── fit 回调（train + val 循环级别） ──────────────

    def _cb_fit_epoch_end(self, trainer: BaseTrainer) -> None:
        """fit epoch 结束 → 用 trainer.metrics 更新训练中验证的指标与摘要。

        ``trainer.metrics`` 是 ``trainer.validate()`` 的返回值，
        即 validator.metrics.results_dict（含 mAP / precision / recall 等键），
        作为训练中验证的权威数据源，在此统一更新曲线、混淆矩阵、
        持久化摘要（val_metrics.json）并发射 val_finished。

        - ``trainer.metrics`` 为空 → 本 epoch 未执行验证（val=False 或 DDP 非主进程）
        - ``validator.training`` 为 False → final_eval 的独立验证，无 epoch 概念
        """
        metrics_dict = trainer.metrics
        if not metrics_dict:
            return
        validator = getattr(trainer, 'validator', None)
        if validator is None or not getattr(validator, 'training', False):
            return  # final_eval 的独立验证不走训练流程
        overkill_rate, miss_rate, merged_metrics = self._compute_val_rates(validator)
        confusion = self._extract_confusion(validator)

        # ── 构建统一指标字典 ──
        # 从 validator.args 读取实际的 split（self.params["split"] 会被反复修改）
        split = validator.args.split
        data = self._metrics_model.build_val_metrics_dict(
            epoch=trainer.epoch,
            split=split,
            metrics_dict=metrics_dict,
            confusion=confusion,
            overkill_rate=overkill_rate,
            miss_rate=miss_rate,
        )

        # ── 指标曲线 → 追加有序列表并持久化 val_curve.csv ──
        self._metrics_model.update_metrics(metrics_dict, overkill_rate, miss_rate)

        # ── 摘要持久化（val_metrics.json，仅保留最后 epoch） ──
        self._metrics_model.save_val_metrics(trainer.epoch, data)

        # ── 转发 per-image metrics 给外部 VM（DB 存储） ──
        if merged_metrics:
            self.image_metrics_updated.emit(merged_metrics)

        self.val_finished.emit(data)

    # ── 验证回调 ──────────────────────────────────

    def _cb_val_start(self, validator: BaseValidator) -> None:
        self.val_started.emit(len(validator.dataloader))

    def _cb_val_batch_start(self, validator: BaseValidator) -> None:
        self.val_batch_started.emit(validator.batch_i)

    def _cb_val_batch_end(self, validator: BaseValidator) -> None:
        # validator 不暴露 per-batch loss_items；losses 在 _cb_val_end 中通过 metrics 获取
        self.val_batch_finished.emit(validator.batch_i, {})

    def _cb_val_end(self, validator: BaseValidator) -> None:
        """验证结束 → 训练中仅更新 val_loss，独立验证构建完整摘要并发射。

        训练中的验证指标（曲线/摘要/val_finished）统一由
        ``_cb_fit_epoch_end`` 处理 —— trainer.metrics 才是训练验证的权威数据源。
        """
        if getattr(validator, 'training', False):
            self._update_val_loss(validator)
            return

        # validator.metrics 是 DetMetrics / SegmentMetrics 等对象，非 dict
        metrics_dict = self._metrics_obj_to_dict(getattr(validator, 'metrics', None))

        # ── per-image rates（实时从 validator 计算，不走信号） ──
        overkill_rate, miss_rate, merged_metrics = self._compute_val_rates(validator)

        # ── 混淆矩阵 ──
        confusion = self._extract_confusion(validator)

        # ── 构建并发射统一指标字典 ──
        # 从 validator.args 读取实际的 split（self.params["split"] 会被反复修改）
        split = validator.args.split
        data = self._metrics_model.build_val_metrics_dict(
            epoch=-1,  # 独立验证（含 final_eval）无 epoch 概念，View 层据此跳过曲线更新
            split=split,
            metrics_dict=metrics_dict,
            confusion=confusion,
            overkill_rate=overkill_rate,
            miss_rate=miss_rate,
        )

        # ── 持久化：独立验证按 split 索引 ──
        self._metrics_model.save_val_metrics(split, data)

        # ── 转发 per-image metrics 给外部 VM（DB 存储） ──
        if merged_metrics:
            self.image_metrics_updated.emit(merged_metrics)

        self.val_finished.emit(data)

    def _update_val_loss(self, validator: BaseValidator) -> None:
        """训练中验证结束 → 提取验证损失，持久化（val_loss.csv）并发独立曲线信号。

        仅在 ``validator.training=True`` 时调用，
        从 validator 累计的 loss 张量按 batch 数取平均后按分量命名。

        分类任务的 loss 是 0 维标量张量，检测等任务是 1 维多分项张量，
        统一 ``flatten()`` 后再按 ``_train_loss_names`` 对齐。

        Args:
            validator: ultralytics BaseValidator 实例。
        """
        val_loss_dict: dict[str, float] = {}
        if self._train_loss_names:
            val_loss = getattr(validator, "loss", None)
            if val_loss is not None and getattr(validator, "dataloader", None) is not None:
                loss_tensor = val_loss.detach().cpu().flatten()
                if loss_tensor.numel() == len(self._train_loss_names):
                    n_batches = len(validator.dataloader)
                    loss_tensor = loss_tensor / max(n_batches, 1)
                    val_loss_dict = {
                        f"val/{name}": round(float(v), 5)
                        for name, v in zip(self._train_loss_names, loss_tensor)
                    }
        if not val_loss_dict:
            return
        self._metrics_model.update_val_loss(self._current_epoch, val_loss_dict)
        self.validation_loss_updated.emit({
            "epoch": self._current_epoch,
            "loss": val_loss_dict,
        })

    def _extract_confusion(self, validator: BaseValidator) -> dict | None:
        """从 validator 提取混淆矩阵，更新内存并返回摘要条目。

        Args:
            validator: ultralytics BaseValidator 实例。

        Returns:
            {"names": [...], "matrix": [[...]]} 或 None（无混淆矩阵时）。
        """
        conf_matrix = getattr(validator, 'confusion_matrix', None)
        if conf_matrix is None:
            return None
        matrix = conf_matrix.matrix
        if hasattr(matrix, 'tolist'):
            matrix = matrix.tolist()
        names_dict = getattr(conf_matrix, 'names', None) or {}
        names = list(names_dict.values())
        task = getattr(conf_matrix, 'task', 'detect')
        if task not in {"classify", "semantic"}:
            names = [*names, "background"]
        self._metrics_model.update_confusion(names, matrix)
        return {"names": names, "matrix": matrix}

    # ═══════════════════════════════════════════════════════
    # per-image TP/FP/FN 收集 & 发射
    # ═══════════════════════════════════════════════════════

    def _get_task_metric_attrs(self, task: str) -> tuple[str, ...]:
        """返回指定任务类型对应的 Metric 子对象属性名。

        子类可重写此方法来扩展或覆盖映射（例如新增自定义任务类型）。

        ==========  ====================  ==========================================
        任务         Metrics 类             image_metrics 来源
        ==========  ====================  ==========================================
        detect      DetMetrics            box.image_metrics
        obb         OBBMetrics            box.image_metrics
        segment     SegmentMetrics        box + seg.image_metrics 合并
        pose        PoseMetrics           box + pose.image_metrics 合并
        classify    ClassifyMetrics       无 → 返回空 tuple
        semantic    SemanticMetrics       无 → 返回空 tuple
        ==========  ====================  ==========================================

        Args:
            task: 任务类型字符串（detect / obb / segment / pose / classify / semantic）。

        Returns:
            Metric 子对象属性名 tuple，如 ``("box", "seg")``。空 tuple 表示跳过。
        """
        return {
            "detect":  ("box",),
            "obb":     ("box",),
            "segment": ("box", "seg"),
            "pose":    ("box", "pose"),
        }.get(task, ())

    def _compute_val_rates(self, validator: BaseValidator) -> tuple[float, float, dict | None]:
        """从 validator.metrics 实时计算过杀率/漏检率。

        仅在主进程（RANK ∈ {-1, 0}）执行，避免 DDP 重复。

        Args:
            validator: ultralytics BaseValidator 实例。

        Returns:
            (overkill_rate, miss_rate, merged_metrics):
            - overkill_rate: FP>0 的图像占比 (0~1)
            - miss_rate: FN>0 的图像占比 (0~1)
            - merged_metrics: {filename: {tp, fp, fn}} 或 None
        """
        from openly.modules.training.models.yolo.ultralytics.utils import RANK
        if RANK not in {-1, 0}:
            return 0.0, 0.0, None

        metrics_obj = getattr(validator, 'metrics', None)
        if metrics_obj is None:
            return 0.0, 0.0, None

        # ── 根据任务类型确定要读取的 Metric 子对象 ──
        task = getattr(
            getattr(validator, 'confusion_matrix', None), 'task', None,
        ) or getattr(validator, 'args', type('_Args', (), {'task': 'detect'})()).task
        attr_names = self._get_task_metric_attrs(task)

        if not attr_names:
            return 0.0, 0.0, None

        # ── 合并各 Metric 子对象的 image_metrics ──
        merged: dict[str, dict[str, int]] = {}
        for attr in attr_names:
            metric = getattr(metrics_obj, attr, None)
            if metric is None:
                continue
            im_metrics: dict = getattr(metric, 'image_metrics', None) or {}
            for im_name, m in im_metrics.items():
                if im_name not in merged:
                    merged[im_name] = {"tp": 0, "fp": 0, "fn": 0}
                merged[im_name]["tp"] += m.get("tp", 0)
                merged[im_name]["fp"] += m.get("fp", 0)
                merged[im_name]["fn"] += m.get("fn", 0)

        if not merged:
            return 0.0, 0.0, None

        total = len(merged)
        fp_count = sum(1 for m in merged.values() if m.get("fp", 0) > 0)
        fn_count = sum(1 for m in merged.values() if m.get("fn", 0) > 0)
        overkill_rate = fp_count / total if total > 0 else 0.0
        miss_rate = fn_count / total if total > 0 else 0.0
        return overkill_rate, miss_rate, merged

    # ── 预测回调 ──────────────────────────────────

    def _cb_predict_start(self, predictor: BasePredictor) -> None:
        """预测引擎启动 → 记录日志。"""
        LOGGER.info(f"ultralytics 预测引擎启动")

    def _cb_predict_end(self, predictor: BasePredictor) -> None:
        """预测引擎结束 → 记录日志。"""
        LOGGER.info("ultralytics 预测引擎结束")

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
            except Exception:
                LOGGER.exception(f"解析scale模型路径失败 model={model} scale={scale}")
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

    def load_params(self, param_group: str = "train") -> None:
        """加载参数，并将旧版单参数 imgsz 迁移到 imgsz_w / imgsz_h（重写 TrainModel）。"""
        super().load_params(param_group)
        try:
            self._migrate_legacy_imgsz(param_group)
        except Exception:
            LOGGER.exception(f"imgsz 参数迁移失败 group={param_group}")

    def _migrate_legacy_imgsz(self, param_group: str) -> None:
        """旧版 imgsz 单参数 → imgsz_w / imgsz_h。

        仅当参数文件中存在旧键 ``imgsz`` 且新键尚未写入时执行，
        保证升级后用户自定义的图像尺寸不丢失。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        params_path = PATHES.get_params_path(param_group)
        data = read_json(params_path)
        values = data.get("values", {}) if data else {}
        if "imgsz" not in values or "imgsz_w" in values or "imgsz_h" in values:
            return
        legacy = values["imgsz"]
        if isinstance(legacy, int):
            imgsz_w = imgsz_h = legacy
        elif isinstance(legacy, (list, tuple)) and len(legacy) >= 2:
            imgsz_w, imgsz_h = legacy[0], legacy[1]
        else:
            return
        self._params.set_value("imgsz_w", imgsz_w)
        self._params.set_value("imgsz_h", imgsz_h)
        LOGGER.info(f"旧版 imgsz 参数已迁移 group={param_group} w={imgsz_w} h={imgsz_h}")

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

    def _get_operation_param_keys(self, operation: str) -> set[str]:
        """获取指定操作相关的参数键名集合。

        根据每个 ParamDef 的 ``operations`` 字段过滤：
        - ``"All"`` → 所有操作均包含
        - ``"train,val"`` → 仅 train 和 val 包含
        - 空字符串 → 不包含在任何操作中

        Args:
            operation: 操作名（train/val/predict/export）。

        Returns:
            该操作相关的参数键名集合。
        """
        keys: set[str] = set()
        for key, param_def in type(self._params)._iter_params():
            ops = param_def.operations
            if not ops:
                continue
            if ops == "All":
                keys.add(key)
            else:
                op_list = [o.strip() for o in ops.split(",")]
                if operation in op_list:
                    keys.add(key)
        return keys

    def _prepare_configs(self, param_group: str = "train") -> dict[str, Any]:
        """准备并清理参数字典（所有操作共用）。

        自动解析 data 数据集路径和 model 模型路径，
        并仅保留当前操作（train/val/predict/export）相关的参数。

        Args:
            param_group: 当前操作分组（train/val/predict/export）。

        Returns:
            已清理且设置 exist_ok=True 的参数字典。
        """
        configs = self._clean_params(self._params.get_values())
        # ── 仅保留当前操作相关的参数 ──
        op_keys = self._get_operation_param_keys(param_group)
        configs = {k: v for k, v in configs.items() if k in op_keys}
        configs["project"] = str(PATHES.get_experiments_root())
        configs["name"] = PATHES.experiment_dir.name
        configs["exist_ok"] = True
        # ── 仅 train/val 需要解析数据集路径 ──
        if param_group in ("train", "val"):
            configs["data"], effective_split = self._hook_resolve_data_path(
                PATHES.get_dataset_dir(), configs.get("split", "val"), param_group,
            )
            configs["split"] = effective_split
        self._resolve_model_path(configs)
        # ── imgsz_w / imgsz_h 组合为 imgsz（train/val 取最大边长，predict/export 用 [h, w] 列表）──
        configs["imgsz"] = self._compose_imgsz(configs, param_group)
        configs.pop("imgsz_w", None)
        configs.pop("imgsz_h", None)
        configs.pop("model_scale", None)  # 已解析为 model_path，无需传给 ultralytics
        return configs

    def _compose_imgsz(self, configs: dict[str, Any], param_group: str) -> int | list[int]:
        """将 imgsz_w / imgsz_h 组合为 ultralytics 的 imgsz 参数。

        宽高均取整到模型 stride 的最近倍数（保证可被 stride 整除）：
        - train/val：取最大边长（ultralytics 训练要求整数方形）
        - predict/export：使用 [高, 宽] 列表（ultralytics 的 imgsz 列表按 [h, w] 顺序解析）

        Args:
            configs: 已解析 model 路径的参数字典。
            param_group: 当前操作分组（train/val/predict/export）。

        Returns:
            组合后的 imgsz 值。
        """
        imgsz_w = int(configs.get("imgsz_w") or 640)
        imgsz_h = int(configs.get("imgsz_h") or 640)
        stride = self._resolve_stride(configs.get("model", ""))

        imgsz_w = round_to_stride(imgsz_w, stride)
        imgsz_h = round_to_stride(imgsz_h, stride)
        if param_group in ("train", "val"):
            return max(imgsz_w, imgsz_h)
        return [imgsz_h, imgsz_w]  # ultralytics 按 [高, 宽] 解析

    def _resolve_stride(self, model_path: str) -> int:
        """从模型路径推导 stride。

        .pt/.pth 从 checkpoint 提取；.yaml 通过解析网络结构推导；
        推导失败时回退为默认值 32。

        Args:
            model_path: 已解析为绝对路径的模型路径。

        Returns:
            模型的最大 stride 值。
        """
        if model_path.endswith((".pt", ".pth")):
            info = get_pt_model_info(model_path)
            if info is not None:
                return info["stride"]
            return 32
        return get_model_stride(Path(model_path).name)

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
                model_path, configs.get("model_scale", "n"),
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
        configs: dict[str, Any] = {}
        task = "unknown"
        try:
            configs = self._prepare_configs("train")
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

            # ── 加载模型 ──
            model_path = configs.pop("model")
            model = self._load_model_with_callbacks(model_path, task)

            # ── 预训练权重 ──
            pretrained = configs.pop("pretrained", "")
            if isinstance(pretrained, str) and Path(pretrained).exists():
                model.load(pretrained)

            if self._stop_requested:
                self._stop_requested = False
                LOGGER.info("训练已被用户中断（启动前）")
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
                self._stop_requested = False
                LOGGER.info("训练已被用户中断（启动前）")
                self.training_interrupted.emit("训练已被用户中断")
                return

            # ── 语义分割：训练前把 .txt 转换为掩膜并构造训练专用 yaml ──
            if configs.get("task", "detect") == "semantic":
                configs["data"] = self._hook_ensure_semantic_masks(configs["data"])

            model.overrides["data"] = configs["data"]
            enable_tqdm_capture()
            model.train(**configs)

        except ProcessLookupError:
            LOGGER.exception("训练进程查找失败，可能已被外部终止")
            self.training_interrupted.emit("训练进程异常终止")
        except Exception:
            LOGGER.exception(
                f"训练异常 task={task} "
                f"experiment={configs.get('name', 'unknown')} "
                f"data={configs.get('data', 'unknown')}"
            )
            self.training_interrupted.emit("训练异常")
        finally:
            disable_tqdm_capture()
            self._hook_restore_data_path()
            self._train_lock.release()
            if self._stop_requested:
                self._stop_requested = False
                LOGGER.info("训练已被用户中断")
                self.training_interrupted.emit("训练已被用户中断")

    # ═══════════════════════════════════════════════════════
    # 验证
    # ═══════════════════════════════════════════════════════

    @threaded
    def val(self) -> None:
        """执行模型验证（@threaded 后台线程）。"""
        try:
            LOGGER.valing = True

            configs = self._prepare_configs("val")
            model_path = configs.pop("model")
            task = get_pt_task(model_path)
            model = self._load_model_with_callbacks(model_path, task)

            # ── 切片感知（从 params 读取训练时的切片配置）──
            if self.params.get("slice", False):
                configs["imgsz"] = max(
                    self.params.get("slice_w", 256),
                    self.params.get("slice_h", 256),
                )
                configs["data"] = self._slice_dataset_path

            # ── 语义分割：验证前把 .txt 转换为掩膜并构造训练专用 yaml ──
            if task == "semantic":
                configs["data"] = self._hook_ensure_semantic_masks(configs["data"])

            model.val(**configs)

        except Exception:
            LOGGER.exception("验证异常")
            self.val_interrupted.emit("验证异常")
        finally:
            self._hook_restore_data_path()
            LOGGER.valing = False

    # ═══════════════════════════════════════════════════════
    # 预测
    # ═══════════════════════════════════════════════════════

    def _resolve_predict_source(self, source_key: str) -> list[str]:
        """根据预测源选项从数据集中收集图像路径。

        Args:
            source_key: 预测源选项（train/val/not_train/all）。

        Returns:
            排序后的图像路径列表。
        """
        from openly.share import IMG_FORMATS

        dataset_dir = PATHES.get_dataset_dir()
        splits: list[str] = []

        if source_key == "train":
            splits = ["train"]
        elif source_key == "val":
            splits = ["val"]
        elif source_key == "not_train":
            splits = ["val"]  # 非训练集 = 验证集
        elif source_key == "all":
            splits = ["train", "val"]

        img_paths: list[str] = []
        for split in splits:
            split_dir = dataset_dir / split
            if split_dir.exists():
                for ext in IMG_FORMATS:
                    img_paths.extend(
                        glob_module.glob(str(split_dir / "**" / f"*.{ext}"), recursive=True),
                    )
            else:
                LOGGER.warning(f"数据集分片目录不存在 split={split} path={split_dir}")

        if not img_paths:
            LOGGER.warning(
                f"未找到任何图像 source={source_key} "
                f"dataset_dir={dataset_dir} splits={splits}"
            )

        return sorted(img_paths)

    @threaded
    def predict(self, source: str | list[str] | None = None) -> None:
        """执行模型预测（@threaded 后台线程）。

        结果通过 ``Predict_Finish_Signal`` 发回。

        Args:
            source: 图像路径或路径列表。
                    为 None 时从参数配置中的 source 键解析数据集分片。
        """
        labels: list[str] = []
        self.pred_labels.clear()  # 清空上次预测的 pred_cls 缓存
        try:
            LOGGER.predicting = True

            configs = self._prepare_configs("predict")
            model_path = configs.pop("model")
            task = get_pt_task(model_path)
            model = self._load_model_with_callbacks(model_path, task)

            # ── 源数据 ──
            src = source
            source_key = configs.pop("source", "val")
            if source is None and source_key in ("train", "val", "not_train", "all"):
                src = self._resolve_predict_source(source_key)
            elif src is None:
                raise ValueError(f"未知的预测源: {source_key}")

            # ── 发射预测总数 ──
            source_list = src if isinstance(src, (list, tuple)) else [src]
            self.predict_started.emit(len(source_list))

            # ── 执行预测 ──
            configs["save_txt"] = False  # 由 _hook_save_pred_label 统一处理

            # ── 切片感知（从 params 读取训练时的切片配置）──
            if self.params.get("slice", False) and self._hook_supports_sahi():
                slice_w = self.params.get("slice_w", 256)
                slice_h = self.params.get("slice_h", 256)
                slice_overlap_w_r = self.params.get("slice_overlap_w_r", 0.25)
                slice_overlap_h_r = self.params.get("slice_overlap_h_r", 0.25)
                configs["imgsz"] = max(slice_w, slice_h)
                labels = self._sahi_predict(
                    model, src, slice_w, slice_h,
                    slice_overlap_w_r, slice_overlap_h_r, configs,
                )
            else:
                results = model.predict(source=src, stream=False, **configs)
                labels = self._results2labels(results, src)

        except Exception:
            LOGGER.exception("预测异常")
        finally:
            self.predict_finished.emit(dict(self.pred_labels))
            self._hook_restore_data_path()
            LOGGER.predicting = False

    # ═══════════════════════════════════════════════════════
    # 导出
    # ═══════════════════════════════════════════════════════

    @threaded
    def export(self) -> None:
        """导出模型（@threaded 后台线程）。"""
        try:
            configs = self._prepare_configs("export")
            model_path = configs.pop("model")
            task = get_pt_task(model_path)
            model = self._load_model_with_callbacks(model_path, task)

            # ── 设备 ──
            device = "cpu" if configs.get("device", "").lower() == "cpu" else "cuda"
            configs["device"] = device

            # ── 切片感知 imgsz（从 params 读取训练时的切片配置）──
            if self.params.get("slice", False):
                configs["imgsz"] = max(
                    self.params.get("slice_w", 256),
                    self.params.get("slice_h", 256),
                )

            model.export(**configs)

        except Exception:
            LOGGER.exception("导出异常")
            self.export_interrupted.emit("导出异常")
        finally:
            self._hook_restore_data_path()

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

            # ── 收集 per-image pred_cls（SAHI 合并结果） ──
            if results.cls is not None and len(results.cls):
                unique_cls = results.cls.unique().cpu().int().tolist()
                im_name = Path(img_p).name
                self.pred_labels[im_name] = {
                    "pred_cls": ",".join(str(c) for c in sorted(unique_cls)) + ","
                }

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
            # ── 用原始路径替代 result.path（规避 ultralytics autocast_list 丢失 filename 的 bug） ──
            img_path = source_list[i] if i < len(source_list) else str(result.path)

            if i == 0:
                dialog = ProgressBarDialog.start(
                    "Inference", "Start...",
                    [0, len(source_list)],
                )

            self.predict_image_started.emit(i, img_path)

            pred = self._hook_extract_prediction(result)
            pred.im_file = img_path  # 覆盖 result.path（可能是假名如 image0.jpg）

            self._hook_save_pred_label(pred)

            # ── 收集 per-image pred_cls ──
            self._collect_pred_cls(img_path, result)

            predict_ims.append(img_path)
            self.predict_image_finished.emit(i, img_path, result)
            dialog.set_value(
                i + 1,
                f"{img_path}: {result.speed.get('inference', 0):.1f}ms",
            )
            if dialog.is_stop_requested:
                break

        if dialog:
            dialog.accept_close()
        return predict_ims

    # ── pred_cls 收集 ──────────────────────────────

    def _collect_pred_cls(self, img_path: str, result) -> None:
        """从预测结果中提取 per-image pred_cls 并存入 self.pred_labels。

        Args:
            img_path: 图像文件路径。
            result: ultralytics Results 对象。
        """
        if result.boxes is None:
            return
        cls_tensor = getattr(result.boxes, 'cls', None)
        if cls_tensor is None or not len(cls_tensor):
            return
        unique_cls = cls_tensor.unique().cpu().int().tolist()
        im_name = Path(img_path).name
        self.pred_labels[im_name] = {
            "pred_cls": ",".join(str(c) for c in sorted(unique_cls)) + ","
        }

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
        except Exception:
            LOGGER.exception(f"创建切片数据集失败 w={slice_w} h={slice_h}")
            return False
