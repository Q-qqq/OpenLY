"""YOLO 模型训练基类 —— train/val/predict/export 编排入口。

任务差异通过 ``mixins.hooks`` 的 ``_hook_*`` 由子类覆盖。
参数、回调、预测 I/O、SAHI 见 ``mixins/``。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.file_io import read_yaml
from openly.share.logging_ import disable_tqdm_capture, enable_tqdm_capture
from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema
from openly.modules.training.contracts.yolo_utils import get_pt_task
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.yolo.ultralytics.nn.tasks import torch_safe_load
from openly.modules.training.models.yolo.ultralytics.utils import threaded
from openly.modules.training.models.yolo.mixins import (
    YoloCallbackMixin,
    YoloHooksMixin,
    YoloParamMixin,
    YoloPredictIoMixin,
    YoloSahiMixin,
)


class YoloModel(
    YoloSahiMixin,
    YoloPredictIoMixin,
    YoloCallbackMixin,
    YoloParamMixin,
    YoloHooksMixin,
    TrainModel,
):
    """YOLO/RTDETR 模型训练基类。

    提供 train / val / predict / export 全套实现，均使用 ``@threaded`` 在后台线程运行。
    任务子类通过重写钩子方法（以 ``_hook_`` 前缀命名）适配不同任务类型。
    """

    def __init__(self) -> None:
        super().__init__()
        self._params: YOLOParamSchema = YOLOParamSchema()
        self.pred_labels: dict[str, dict] = {}
        self._stop_requested: bool = False
        self._batch_idx: int = -1
        self._train_lock = threading.Lock()
        self._original_val: str | None = None
        self._train_loss_names: tuple[str, ...] | None = None

    @property
    def param_schema(self):
        """YOLO 参数配置 schema 实例。"""
        return self._params

    @property
    def params(self) -> dict[str, Any]:
        """当前参数配置字典。"""
        return self._params.get_values()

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

            if configs.get("resume"):
                model_path = configs.get("model", "")
                ckpt = torch_safe_load(model_path)[0]
                if "save_dir" in ckpt.get("train_args", {}):
                    save_dir = str(Path(configs["project"]) / configs["name"])
                    assert save_dir == str(Path(ckpt["train_args"]["save_dir"])), (
                        f"需要恢复训练的模型 {model_path} 与当前实验路径不符，"
                        f"请选择当前实验训练的模型"
                    )

            model_path = configs.pop("model")
            model = self._load_model_with_callbacks(model_path, task)

            pretrained = configs.pop("pretrained", "")
            if isinstance(pretrained, str) and Path(pretrained).exists():
                model.load(pretrained)

            if self._stop_requested:
                self._stop_requested = False
                LOGGER.info("训练已被用户中断（启动前）")
                self.training_interrupted.emit("训练已被用户中断")
                return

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

            if self.params.get("slice", False):
                configs["imgsz"] = max(
                    self.params.get("slice_w", 256),
                    self.params.get("slice_h", 256),
                )
                configs["data"] = self._slice_dataset_path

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

    @threaded
    def predict(self, source: str | list[str] | None = None) -> None:
        """执行模型预测（@threaded 后台线程）。

        Args:
            source: 图像路径或路径列表。
                    为 None 时从参数配置中的 source 键解析数据集分片。
        """
        self.pred_labels.clear()
        self._stop_requested = False
        try:
            LOGGER.predicting = True

            configs = self._prepare_configs("predict")
            model_path = configs.pop("model")
            task = get_pt_task(model_path)
            model = self._load_model_with_callbacks(model_path, task)

            src = source
            source_key = configs.pop("source", "val")
            if source is None and source_key in ("train", "val", "not_train", "all"):
                src = self._resolve_predict_source(source_key)
            elif src is None:
                raise ValueError(f"未知的预测源: {source_key}")

            source_list = src if isinstance(src, (list, tuple)) else [src]
            self.predict_started.emit(len(source_list))

            configs["save_txt"] = False

            if self.params.get("slice", False) and self._hook_supports_sahi():
                slice_w = self.params.get("slice_w", 256)
                slice_h = self.params.get("slice_h", 256)
                slice_overlap_w_r = self.params.get("slice_overlap_w_r", 0.25)
                slice_overlap_h_r = self.params.get("slice_overlap_h_r", 0.25)
                configs["imgsz"] = max(slice_w, slice_h)
                self._sahi_predict(
                    model, src, slice_w, slice_h,
                    slice_overlap_w_r, slice_overlap_h_r, configs,
                )
            else:
                results = model.predict(source=src, stream=False, **configs)
                self._results2labels(results, src)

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

            device = "cpu" if configs.get("device", "").lower() == "cpu" else "cuda"
            configs["device"] = device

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

    def interrupt(self) -> None:
        """中断当前运行的模型操作（重写 TrainModel）。

        仅设置中断请求标志，实际的 ``trainer.stop = True``
        由 ``_cb_train_start`` 和 ``_cb_train_epoch_end`` 回调执行，
        保证在安全的时机写入，不会被训练循环覆盖。
        """
        self._stop_requested = True
