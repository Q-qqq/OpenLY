"""YOLO 模型训练引擎 —— ultralytics YOLO/RTDETR 的完整包装。

从 ``APP/DeepLearning/yolo.py`` + ``APP/DeepLearning/base.py`` + ``APP/Utils/ultralytics_enginer.py`` 合并迁移。

**设计原则**：
- 纯 Python 类，不继承 QObject。信号由 ``TrainingViewModel`` 桥接。
- 使用 ultralytics 原生 ``@threaded`` / ``LOGGER`` / ``PROGRESS_BAR``。
- 所有配置通过构造函数注入，不读取全局单例。
"""

from __future__ import annotations

import glob as glob_module
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO, RTDETR
from ultralytics.data.utils import cv2_readimg
from ultralytics.nn.tasks import guess_model_scale, torch_safe_load
from ultralytics.utils import LOGGER, PROGRESS_BAR, threaded
from ultralytics.utils.checks import check_yaml

from openly.foundation.file_io import read_yaml, write_yaml

from openly.shell.contracts.project_settings import ProjectSettings
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.modules.training.models.slice_results import SliceResults


class YoloModel:
    """YOLO/RTDETR 模型的完整训练引擎。

    提供 train / val / predict / export 全套方法，
    均使用 ``@threaded`` 在后台线程运行。
    """

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        configs: dict | None = None,
    ) -> None:
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings
        self.configs = configs or {}
        self.configs.setdefault("project", str(Path(proj_settings.name) / "experiments"))
        self.configs.setdefault("name", exp_settings.name)
        self.configs.setdefault("exist_ok", True)

        self.slice_dataset = str(Path(proj_settings.name) / "data" / "slice_data" / "dataset.yaml")
        self._model: YOLO | RTDETR | None = None
        self.pred_labels: dict[str, dict] = {}

    # ═══════════════════════════════════════════════════════
    # 模型加载 & 路径
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def load_model(model_path: str, task: str) -> YOLO | RTDETR:
        """加载 YOLO 或 RTDETR 模型。

        Args:
            model_path: 模型权重或配置路径。
            task: 任务类型（"detect", "segment", "pose", "obb", "classify", "rt_detr"）。
        """
        if task == "rt_detr":
            return RTDETR(model_path)
        return YOLO(model_path, task)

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

            from openly.foundation.paths import get_experiment_path
            new_model_path = (
                Path(get_experiment_path(
                    self.proj_settings.name,
                    self.exp_settings.name,
                ))
                / "cfgs" / "models" / new_model.name
            )
            if not new_model_path.parent.exists():
                new_model_path.parent.mkdir(parents=True, exist_ok=True)
            write_yaml(new_model_path, model_cfg)
            return str(new_model_path)
        return model

    # ═══════════════════════════════════════════════════════
    # 训练
    # ═══════════════════════════════════════════════════════

    @threaded
    def train(self, **train_configs: Any) -> None:
        """执行模型训练（@threaded 后台线程）。

        组装数据集路径、校验 resume、选择模型尺度、
        处理预训练权重、创建切片数据集。
        """
        try:
            LOGGER.training = True
            configs = self.configs.copy()
            configs.update(train_configs)
            task = configs.get("task", "detect")

            # ── 数据集路径 ──
            data_parent = Path(self.proj_settings.name) / "data" / "dataset"
            configs["data"] = (
                str(data_parent / "dataset.yaml")
                if task != "classify"
                else str(data_parent)
            )

            # ── 恢复训练校验 ──
            if configs.get("resume"):
                model_path = configs.get("model", "")
                if model_path in ("last.pt", "best.pt"):
                    model_path = str(self.exp_settings.path_for(self.proj_settings.name) / "weights" / model_path)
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
            val_path = (
                Path(configs["data"]).parent / "val"
                if task != "classify"
                else Path(configs["data"]) / "val"
            )
            if task == "classify":
                image_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
                vals = []
                for ext in image_exts:
                    vals.extend(glob_module.glob(str(val_path / "**" / ext), recursive=True))
                assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"
            else:
                vals = glob_module.glob(str(val_path / "**" / "**.txt"), recursive=True)
                assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"

            # ── 模型尺度 ──
            scale = configs.pop("model_scale", "n")
            model = configs.get("model", "")
            configs["model"] = self.get_model_path(model, scale)

            # ── 加载模型 ──
            model_path = configs.pop("model")
            model = self.load_model(model_path, task)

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

            if do_slice:
                if configs.get("resume"):
                    slice_data = read_yaml(self.slice_dataset)
                    slice_sz = max(
                        slice_data.get("slice_w", 256),
                        slice_data.get("slice_h", 256),
                    )
                    configs["imgsz"] = slice_sz
                    configs["data"] = self.slice_dataset
                else:
                    if self._slice_dataset(
                        slice_w, slice_h, slice_overlap_w_r,
                        slice_overlap_h_r, bg_scale,
                    ):
                        configs["imgsz"] = max(slice_w, slice_h)
                        configs["data"] = self.slice_dataset
                    else:
                        LOGGER.warning("切分数据集失败，将默认不使用切分数据集")

            model.overrides["data"] = configs["data"]
            model.train(**configs)
            LOGGER.training = False

        except ProcessLookupError:
            pass
        except Exception as ex:
            detailed = (
                f"错误类型: {type(ex).__name__}\n"
                f"错误信息: {str(ex)}\n\n"
                f"堆栈跟踪:\n{traceback.format_exc()}"
            )
            self._emit_interrupt(detailed)
            LOGGER.training = False

    # ═══════════════════════════════════════════════════════
    # 验证
    # ═══════════════════════════════════════════════════════

    @threaded
    def val(self, **val_configs: Any) -> None:
        """执行模型验证（@threaded 后台线程）。"""
        try:
            LOGGER.valing = True

            train_cfg_path = self.exp_settings.train_cfg_path_for(self.proj_settings.name)
            if not train_cfg_path.exists():
                LOGGER.warning("实验未进行过训练，无法获得必要参数")
                return

            train_configs = read_yaml(train_cfg_path)
            configs = self.configs.copy()
            configs.update(val_configs)

            # ── 模型路径 ──
            model_path = configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(self.exp_settings.path_for(self.proj_settings.name) / "weights" / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            if Path(model_path).suffix not in (".pt", ".pth"):
                raise ValueError("验证时必须选择一个有效的 pt 模型文件")

            # ── 加载模型 ──
            model = self.load_model(model_path, train_configs.pop("task", "detect"))

            # ── 数据集 ──
            configs["data"] = str(
                Path(self.proj_settings.name) / "data" / "dataset" / "dataset.yaml"
            )

            # ── 切片感知 ──
            if train_configs.get("slice", False):
                slice_sz = max(
                    train_configs.get("slice_w", 256),
                    train_configs.get("slice_h", 256),
                )
                configs["imgsz"] = slice_sz
                configs["data"] = self.proj_settings.slice_dataset_path

            model.val(**configs)
            LOGGER.valing = False

        except Exception as ex:
            detailed = (
                f"错误类型: {type(ex).__name__}\n"
                f"错误信息: {str(ex)}\n\n"
                f"堆栈跟踪:\n{traceback.format_exc()}"
            )
            self._emit_interrupt(detailed)
            LOGGER.valing = False

    # ═══════════════════════════════════════════════════════
    # 预测
    # ═══════════════════════════════════════════════════════

    @threaded
    def predict(self, source: str | list[str] | None = None, **predict_configs: Any) -> None:
        """执行模型预测（@threaded 后台线程）。

        结果通过 ``Predict_Finish_Signal`` 发回。

        Args:
            source: 图像路径或路径列表。
            **predict_configs: 预测配置覆盖。
        """
        try:
            LOGGER.predicting = True

            train_cfg_path = self.exp_settings.train_cfg_path_for(self.proj_settings.name)
            if not train_cfg_path.exists():
                LOGGER.warning("实验未进行过训练，无法获得必要参数")
                return

            train_configs = read_yaml(train_cfg_path)
            configs = self.configs.copy()
            configs.update(predict_configs)

            # ── 模型路径 ──
            model_path = configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(self.exp_settings.path_for(self.proj_settings.name) / "weights" / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            if Path(model_path).suffix not in (".pt", ".pth"):
                raise ValueError("预测时必须选择一个有效的 pt 模型文件")

            # ── 加载模型 ──
            task = train_configs.get("task", "detect")
            model = self.load_model(model_path, task)

            # ── 源数据 ──
            src = source
            if configs.get("source", None) == "选中图像":
                src = source  # 使用调用者传入的选中图像
            else:
                src = configs.pop("source", source)

            # ── 执行预测 ──
            configs["save_txt"] = False  # 由 save_pred_label 统一处理

            if train_configs.get("slice", False):
                slice_w = train_configs.get("slice_w", 256)
                slice_h = train_configs.get("slice_h", 256)
                slice_overlap_w_r = train_configs.get("slice_overlap_w_r", 0.25)
                slice_overlap_h_r = train_configs.get("slice_overlap_h_r", 0.25)
                configs["imgsz"] = max(slice_w, slice_h)
                labels = self._sahi_predict(
                    model, src, slice_w, slice_h,
                    slice_overlap_w_r, slice_overlap_h_r, **configs,
                )
            else:
                results = model.predict(source=src, stream=True, **configs)
                labels = self._results2labels(results, src)

            LOGGER.predicting = False
            self._emit_predict_finish(labels)

        except Exception as ex:
            detailed = (
                f"错误类型: {type(ex).__name__}\n"
                f"错误信息: {str(ex)}\n\n"
                f"堆栈跟踪:\n{traceback.format_exc()}"
            )
            self._emit_interrupt(detailed)
            LOGGER.predicting = False

    # ═══════════════════════════════════════════════════════
    # 导出
    # ═══════════════════════════════════════════════════════

    @threaded
    def export(self, **export_configs: Any) -> None:
        """导出模型（@threaded 后台线程）。"""
        try:
            train_cfg_path = self.exp_settings.train_cfg_path_for(self.proj_settings.name)
            if not train_cfg_path.exists():
                LOGGER.warning("实验未进行过训练，无法获得必要参数")
                return

            train_configs = read_yaml(train_cfg_path)
            configs = self.configs.copy()
            configs.update(export_configs)

            # ── 模型路径 ──
            model_path = configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(self.exp_settings.path_for(self.proj_settings.name) / "weights" / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")

            # ── 加载 ──
            task = train_configs.get("task", "detect")
            model = self.load_model(model_path, task)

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
            detailed = (
                f"错误类型: {type(ex).__name__}\n"
                f"错误信息: {str(ex)}\n\n"
                f"堆栈跟踪:\n{traceback.format_exc()}"
            )
            self._emit_interrupt(detailed)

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
        **kwargs: Any,
    ) -> list[str]:
        """SAHI 切片预测：对每张图切片→推理→合并→保存标签。

        Args:
            model: 已加载的模型。
            source: 图像路径列表。
            slice_w: 切片宽度。
            slice_h: 切片高度。
            slice_overlap_w_r: 水平重叠率。
            slice_overlap_h_r: 垂直重叠率。
            **kwargs: 传递给 model.predict 的额外参数。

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
                result = model.predict(slice_img, stream=False, predictor=None, **kwargs)[0]
                boxes = result.boxes.xywh if result.boxes is not None else None
                segments = result.masks.xy if result.masks is not None else None
                conf = result.boxes.conf if result.boxes is not None else None
                cls = result.boxes.cls if result.boxes is not None else None
                slice_results.append(SliceResults(boxes, segments, conf, cls, slc))
                speed += result.speed.get("inference", 0)

            results = SliceResults.concate(slice_results, ori_w, ori_h)

            self.save_pred_label(
                self.exp_settings.get_pred_path(img_p),
                results.conf,
                results.cls,
                results.nbboxes(ori_w, ori_h),
                results.nsegments(ori_w, ori_h),
            )
            predict_ims.append(str(Path(img_p)))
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

            nkpt, ndim = 0, 0
            if keypoints is not None:
                nkpt, ndim = keypoints.shape[1:]
                if result.keypoints.has_visible:
                    keypoints = (
                        torch.cat([keypoints, result.keypoints.conf], -1)
                        if isinstance(keypoints, torch.Tensor)
                        else np.concatenate([keypoints, result.keypoints.conf], -1)
                    )

            self.save_pred_label(
                self.exp_settings.get_pred_path(result.path),
                conf, cls, boxes, segments or obbs, keypoints,
            )
            predict_ims.append(str(Path(result.path)))
            PROGRESS_BAR.setValue(
                i + 1,
                f"{result.path}: {result.speed.get('inference', 0):.1f}ms",
            )
            if PROGRESS_BAR.isStop():
                break

        PROGRESS_BAR.close()
        return predict_ims

    def save_pred_label(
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

        if self.exp_settings.task != "classify":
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
        else:
            with open(label_file, "w") as f:
                f.write(f"{conf},{cls}")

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
                self._dataset,
                slice_w, slice_h,
                overlap_w_r, overlap_h_r,
                Path(self.slice_dataset).parent,
                bg_scale,
            )
            self.exp_settings.update({"slice": True})
            return True
        except Exception:
            return False

    # ═══════════════════════════════════════════════════════
    # 信号桥接（供 TrainingViewModel 绑定）
    # ═══════════════════════════════════════════════════════

    def bind_dataset(self, dataset) -> None:
        """绑定数据集模型（供切片数据集创建使用）。"""
        self._dataset = dataset

    def bind_signals(self, interrupt_slot, predict_finish_slot) -> None:
        """绑定中断和预测完成回调。

        Args:
            interrupt_slot: 接收错误信息的回调。
            predict_finish_slot: 接收预测标签的回调。
        """
        self._interrupt_callback = interrupt_slot
        self._predict_finish_callback = predict_finish_slot

    def _emit_interrupt(self, message: str) -> None:
        if hasattr(self, '_interrupt_callback') and self._interrupt_callback:
            self._interrupt_callback(message)

    def _emit_predict_finish(self, labels: dict | list) -> None:
        if hasattr(self, '_predict_finish_callback') and self._predict_finish_callback:
            self._predict_finish_callback(labels)
