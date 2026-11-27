"""YOLO 模型训练基类 —— train/val/predict/export 编排入口。

任务差异通过 ``mixins.hooks`` 的 ``_hook_*`` 由子类覆盖。
参数、回调、预测 I/O 见 ``mixins/``；在线切片经 ``_hook_engine_overrides`` 注入。
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.logging_ import disable_tqdm_capture, enable_tqdm_capture
from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema
from openly.modules.training.contracts.yolo_utils import (
    get_pt_task,
    resolve_pt_path,
    sanitize_export_name,
)
from openly.modules.training.models.train_model import TrainModel
from openly.modules.training.models.yolo.ultralytics.utils import threaded
from openly.modules.training.models.yolo.mixins import (
    YoloCallbackMixin,
    YoloHooksMixin,
    YoloParamMixin,
    YoloPredictIoMixin,
)
from openly.modules.training.models.yolo.slice_detect import slice_args_scope

# ultralytics get_cfg 不接受这些键；切片尺寸仍用来改 imgsz，取值交给切片数据集
_NON_YOLO_ARG_KEYS = (
    "slice", "slice_w", "slice_h",
    "slice_overlap_w_r", "slice_overlap_h_r", "bg_scale",
    "slice_conf", "slice_match_metric", "slice_match_threshold",
)


class YoloModel(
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
        # 当前后台操作："train" | "val" | "predict" | None
        # 用于区分训练内 final_eval 与独立 model.val() 的中断语义
        self._active_op: str | None = None
        self._batch_idx: int = -1
        self._train_lock = threading.Lock()
        # _prepare_configs 解析后的模型绝对路径，供 RT-DETR 架构判断
        self._resolved_model_path: str = ""
        # 已加载权重的任务，供切片预测器选择；预测参数里的 task 不可靠
        self._weight_task: str = ""
        self._train_loss_names: tuple[str, ...] | None = None
        # 本次预测/导出的 YOLOE 示例设置，不写入训练参数文件
        self.yoloe_prompt_mode: str = "text"
        self.yoloe_refer_images: list[str] = []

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
        处理预训练权重；``slice=True`` 时注入在线切片 Trainer。
        """
        if not self._train_lock.acquire(blocking=False):
            LOGGER.warning("训练已在运行中，忽略重复调用")
            return
        configs: dict[str, Any] = {}
        task = "unknown"
        self._active_op = "train"
        self._stop_requested = False
        try:
            configs = self._prepare_configs("train")
            task = configs.get("task", "detect")

            if configs.get("resume"):
                # 参数对话框已校验；此处再兜底提醒，不改写 resume 参数
                from openly.modules.training.contracts.yolo_utils import (
                    check_resume_checkpoint,
                )
                model_path = configs.get("model", "")
                exp_dir = Path(configs["project"]) / configs["name"]
                errors, warnings = check_resume_checkpoint(
                    model_path, experiment_dir=exp_dir,
                )
                for msg in warnings:
                    LOGGER.warning(msg, show_popups=True)
                if errors:
                    raise ValueError("\n".join(errors))

            model_path = configs.pop("model")
            model = self._load_model_with_callbacks(model_path, task)

            pretrained = configs.pop("pretrained", "")
            pretrained_path = self._resolve_pretrained_path(pretrained)
            if pretrained_path is not None:
                # load() 按张量形状与类别名迁移，类别数与项目不同时不会覆盖分类头
                LOGGER.info(f"加载预训练权重 path={pretrained_path}")
                model.load(pretrained_path)

            if self._stop_requested:
                self._stop_requested = False
                LOGGER.info("训练已被用户中断（启动前）")
                self.training_interrupted.emit("训练已被用户中断")
                return

            self._apply_slice_configs(configs, model=model)

            if self._stop_requested:
                self._stop_requested = False
                LOGGER.info("训练已被用户中断（启动前）")
                self.training_interrupted.emit("训练已被用户中断")
                return

            if configs.get("task", "detect") == "semantic":
                configs["data"] = self._hook_ensure_semantic_masks(configs["data"])

            model.overrides["data"] = configs["data"]
            enable_tqdm_capture()
            slice_args = self._take_non_yolo_args(configs)
            with slice_args_scope(slice_args):
                model.train(**configs, **self._hook_engine_overrides("train"))

        except ProcessLookupError:
            LOGGER.exception("训练进程查找失败，可能已被外部终止")
            self.training_interrupted.emit("训练进程异常终止")
        except InterruptedError as e:
            # 兜底：训练内不应再抛验证中断；若仍收到则按训练中断处理
            msg = str(e) or "训练已被用户中断"
            if "验证" in msg:
                msg = "训练已被用户中断"
            LOGGER.info(msg)
            self._stop_requested = False
            self.training_interrupted.emit(msg)
        except Exception:
            LOGGER.exception(
                f"训练异常 task={task} "
                f"experiment={configs.get('name', 'unknown')} "
                f"data={configs.get('data', 'unknown')}"
            )
            self.training_interrupted.emit("训练异常")
        finally:
            disable_tqdm_capture()
            self._active_op = None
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
        """执行模型验证（@threaded 后台线程）。

        独立验证支持 ``interrupt()``：由 ``_cb_val_batch_start`` 抛出
        ``InterruptedError`` 跳出验证循环。
        所选数据集为空时在 ``_prepare_configs`` 阶段拦截，不进入验证循环。
        """
        self._stop_requested = False
        self._active_op = "val"
        try:
            LOGGER.valing = True

            configs = self._prepare_configs("val")
            model_path = configs.pop("model")
            task = get_pt_task(model_path)
            model = self._load_model_with_callbacks(model_path, task)
            self._weight_task = str(getattr(model, "task", "") or task)

            self._apply_slice_configs(configs, model=model)

            if task == "semantic":
                configs["data"] = self._hook_ensure_semantic_masks(configs["data"])

            slice_args = self._take_non_yolo_args(configs)
            enable_tqdm_capture()
            with slice_args_scope(slice_args):
                model.val(**configs, **self._hook_engine_overrides("val"))

        except InterruptedError as e:
            msg = str(e) or "验证已被用户中断"
            LOGGER.info(f"验证已停止: {msg}")
            self.val_interrupted.emit(msg)
        except (ValueError, AssertionError) as e:
            msg = str(e) or "所选验证数据集为空"
            LOGGER.warning(msg)
            self.val_interrupted.emit(msg)
        except Exception:
            LOGGER.exception("验证异常")
            self.val_interrupted.emit("验证异常")
        finally:
            disable_tqdm_capture()
            self._stop_requested = False
            self._active_op = None
            LOGGER.valing = False

    # ═══════════════════════════════════════════════════════
    # 预测
    # ═══════════════════════════════════════════════════════

    @threaded
    def predict(self, source: str | list[str] | None = None) -> None:
        """执行模型预测（@threaded 后台线程）。

        支持 ``interrupt()``：由 ``_cb_predict_batch_start`` 抛出
        ``InterruptedError`` 跳出预测循环。

        Args:
            source: 图像路径或路径列表。
                    为 None 时从参数配置中的 source 键解析数据集分片。
        """
        self.pred_labels.clear()
        self._stop_requested = False
        self._active_op = "predict"
        self._predict_task = ""
        try:
            LOGGER.predicting = True

            configs = self._prepare_configs("predict")
            configs.pop("yoloe_prompt", None)
            model_path = configs.pop("model")
            is_yoloe = "yoloe" in Path(model_path).stem.lower()
            task = get_pt_task(model_path)
            self._predict_task = task or ""
            model = self._load_model_with_callbacks(model_path, task)
            self._weight_task = str(getattr(model, "task", "") or task)
            self._apply_slice_configs(configs, model=model)
            if is_yoloe:
                self._prepare_yoloe_prompts(
                    model,
                    imgsz=configs.get("imgsz", 640),
                    device=configs.get("device", ""),
                )

            src = source
            source_key = configs.pop("source", "val")
            if source is None and source_key in ("train", "val", "not_train", "all"):
                src = self._resolve_predict_source(source_key)
            elif src is None:
                raise ValueError(f"未知的预测源: {source_key}")

            source_list = src if isinstance(src, (list, tuple)) else [src]
            if not source_list:
                raise ValueError(
                    f"所选预测数据集为空 source={source_key}，"
                    f"请至少添加一张图像后再预测"
                )
            self.predict_started.emit(len(source_list))

            configs["save_txt"] = False

            # 路径列表会被 ultralytics 当成内存图像，整表合成一个 batch，stream 也省不掉这次前向。
            # 写成清单后走 LoadImagesAndVideos，batch=1 才会逐张读、逐张推理。
            predict_source, manifest = self._predict_manifest(src)
            configs["batch"] = 1
            slice_args = self._take_non_yolo_args(configs)
            engine_overrides = self._hook_engine_overrides("predict")
            predict = self._bind_predict(model, engine_overrides, configs)
            try:
                with slice_args_scope(slice_args):
                    results = predict(
                        source=predict_source,
                        stream=True,
                        **configs,
                        **engine_overrides,
                    )
                    self._results2labels(results, src)
            finally:
                if manifest is not None:
                    try:
                        manifest.unlink(missing_ok=True)
                    except OSError:
                        LOGGER.exception(f"删除预测清单失败 path={manifest}")

        except InterruptedError as e:
            msg = str(e) or "预测已被用户中断"
            LOGGER.info(f"预测已停止: {msg}")
            self.predict_interrupted.emit(msg)
        except (ValueError, AssertionError) as e:
            msg = str(e) or "所选预测数据集为空"
            LOGGER.warning(msg)
            self.predict_interrupted.emit(msg)
        except Exception:
            LOGGER.exception("预测异常")
            self.predict_interrupted.emit("预测异常")
        finally:
            # 正常结束或用户中断均提交已完成的部分结果
            self.predict_finished.emit(dict(self.pred_labels))
            self._stop_requested = False
            self._active_op = None
            LOGGER.predicting = False

    # ═══════════════════════════════════════════════════════
    # 导出
    # ═══════════════════════════════════════════════════════

    @threaded
    def export(self) -> None:
        """导出模型（@threaded 后台线程）。

        导出产物统一放在当前实验的 ``weights/`` 目录：ultralytics 以模型的
        ``pt_path`` 为基准拼接产物路径，因此导出前把基准路径改写为
        ``weights/<导出文件名>.pt``，使选中的权重来自内置 weights 或其它
        目录时，产物仍然落在当前实验下。若填写了「模型副本导出路径」，
        导出完成后再用产物直接替换该模型文件；文件不存在则中止。
        """
        try:
            configs = self._prepare_configs("export")
            configs.pop("yoloe_prompt", None)
            export_name = str(configs.pop("export_name", "") or "")
            copy_path = str(configs.pop("export_copy_path", "") or "").strip()
            if copy_path and not Path(copy_path).is_file():
                LOGGER.warning(f"要替换的模型不存在 path={copy_path}")
                self.export_interrupted.emit(f"找不到要替换的模型文件：{copy_path}")
                return
            model_path = configs.pop("model")
            is_yoloe = "yoloe" in Path(model_path).stem.lower()
            task = get_pt_task(model_path)
            model = self._load_model_with_callbacks(model_path, task)
            self._set_export_base_path(model, model_path, export_name)

            device = "cpu" if str(configs.get("device", "")).lower() == "cpu" else "cuda"
            configs["device"] = device

            self._apply_slice_configs(configs, model=model)

            if is_yoloe:
                self._prepare_yoloe_prompts(
                    model,
                    imgsz=configs.get("imgsz", 640),
                    device=device,
                )

            self._drop_unsupported_export_args(configs)
            # YOLOE 的示例向量在导出过程中由 Exporter 融合进分类头（head.fuse(pe)），
            # 已固化在产物里，无需再额外写 .npz 旁文件
            exported = model.export(**configs)
            try:
                copied = self._copy_exported_model(exported, copy_path)
            except FileNotFoundError:
                LOGGER.exception(f"要替换的模型不存在 path={copy_path}")
                self.export_interrupted.emit(f"找不到要替换的模型文件：{copy_path}")
                return
            except ValueError:
                LOGGER.exception(f"导出产物无法替换模型文件 src={exported} dst={copy_path}")
                self.export_interrupted.emit("导出产物不是单个文件，无法替换该模型")
                return
            except Exception:
                LOGGER.exception(f"替换模型失败 src={exported} dst={copy_path}")
                self.export_interrupted.emit(f"模型已导出到 {exported}，替换模型失败")
                return
            self.export_finished.emit({"path": str(exported), "copy_path": copied})

        except (ValueError, AssertionError) as e:
            msg = str(e) or "YOLOE 示例失败，数据集类别名称为空"
            LOGGER.warning(msg)
            self.export_interrupted.emit(msg)
        except Exception:
            LOGGER.exception("导出异常")
            self.export_interrupted.emit("导出异常")

    def _set_export_base_path(self, model: Any, model_path: str, export_name: str) -> None:
        """把导出产物的基准路径改写到当前实验的 ``weights/`` 目录。

        ultralytics ``Exporter`` 以模型模块自身的 ``pt_path`` 为基准拼接产物路径
        （如 ``self.file.with_suffix(".onnx")``），因此改写该属性即可让任意来源的
        权重（内置预训练、外部路径）把产物都落到当前实验目录。

        Args:
            model: 已加载的 YOLO/RTDETR 实例。
            model_path: 本次导出使用的权重绝对路径。
            export_name: 用户指定的文件名；为空时沿用权重文件名。
        """
        from openly.modules.training.contracts.yolo_utils import get_experiment_weights_dir

        weights_dir = get_experiment_weights_dir()
        if weights_dir is None:
            # 未绑定实验时保持 ultralytics 默认行为（产物跟随权重所在目录）
            LOGGER.warning(f"未绑定实验，导出产物沿用权重所在目录 model={model_path}")
            return
        try:
            weights_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            LOGGER.exception(f"创建导出目录失败 path={weights_dir}")
            return

        name = sanitize_export_name(export_name) or Path(model_path).stem
        network = getattr(model, "model", None)
        if network is None:
            LOGGER.warning(f"导出模型没有可写 pt_path 的网络对象 model={model_path}")
            return
        network.pt_path = str(weights_dir / f"{name}.pt")
        LOGGER.info(f"导出产物目录已固定 dir={weights_dir} name={name} src={model_path}")

    def _copy_exported_model(self, exported: str | Path, copy_path: str) -> str:
        """用导出产物直接替换指定的模型文件。

        目标必须是已经存在的文件。先写入同目录临时文件，再替换，
        复制未完成时不改动原模型。

        Args:
            exported: ultralytics 返回的导出产物路径。
            copy_path: 要替换的模型文件路径。空字符串表示不替换。

        Returns:
            被替换的模型路径。未替换时返回空字符串。

        Raises:
            FileNotFoundError: 目标模型不存在，或不是文件。
            ValueError: 导出产物不是单个文件，无法替换目标模型。
            OSError: 替换失败。
        """
        text = str(copy_path or "").strip()
        if not text:
            return ""
        dest = Path(text)
        if not dest.is_file():
            raise FileNotFoundError(f"要替换的模型不存在 path={dest}")
        src = Path(exported)
        if not src.is_file():
            raise ValueError(f"导出产物不是文件，无法替换模型 src={src} dst={dest}")

        src_resolved = src.resolve()
        dest_resolved = dest.resolve()
        if dest_resolved == src_resolved:
            LOGGER.info(f"替换目标与导出产物相同，跳过 path={src_resolved}")
            return ""

        self._replace_with_copy(src, dest)
        LOGGER.info(f"已用导出模型替换目标 src={src_resolved} dst={dest_resolved}")
        return str(dest_resolved)

    def _replace_with_copy(self, src: Path, dest: Path) -> None:
        """用 ``src`` 覆盖已经存在的 ``dest`` 文件。

        Args:
            src: 已存在的导出文件。
            dest: 要替换的模型文件。
        """
        staging = dest.with_name(f".{dest.name}.openly-copy")
        if staging.exists():
            staging.unlink()
        done = False
        try:
            shutil.copy2(src, staging)
            dest.unlink()
            staging.rename(dest)
            done = True
        finally:
            if not done and staging.exists():
                try:
                    staging.unlink()
                except OSError:
                    LOGGER.exception(f"清理临时副本失败 path={staging}")

    def _resolve_pretrained_path(self, pretrained: Any) -> str | None:
        """解析「预训练」参数为权重文件路径。

        该参数是 ``bool | string`` 联合类型：``False`` 表示不使用预训练，
        字符串可以是内置 weights 下的文件名（下拉选项）或任意 .pt 路径。
        旧参数文件里的 ``"False"`` / ``"True"`` 字符串按布尔值处理。

        Args:
            pretrained: 参数当前值。

        Returns:
            可用的权重路径；不使用预训练或文件不存在时返回 None。
        """
        if isinstance(pretrained, bool):
            return None
        if isinstance(pretrained, str):
            text = pretrained.strip()
            if text.lower() in ("", "false", "none"):
                return None
            if text.lower() == "true":
                return None
            path = resolve_pt_path(text)
            if path is None:
                LOGGER.warning(f"预训练权重不存在，已忽略 path={text}")
            return path
        if pretrained:
            LOGGER.warning(f"预训练参数类型无效，已忽略 value={pretrained!r}")
        return None

    @staticmethod
    def _parse_meta_bool(value: Any) -> bool:
        """解析 ONNX / 引擎 metadata 中的布尔字段。"""
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        return str(value).strip().lower() in {"1", "true", "yes", "y"}

    def _slice_meta_from_model(self, model: Any) -> dict[str, Any]:
        """从已加载模型读取导出时写入的切片 metadata。

        Args:
            model: ultralytics YOLO 包装或底层 backend。

        Returns:
            含 slice / slice_w 等键的字典；无则空字典。
        """
        candidates: list[Any] = [
            getattr(model, "metadata", None),
            getattr(getattr(model, "model", None), "metadata", None),
            getattr(getattr(getattr(model, "model", None), "model", None), "metadata", None),
        ]
        for meta in candidates:
            if isinstance(meta, dict) and ("slice" in meta or "slice_w" in meta):
                return meta
        return {}

    def _apply_slice_configs(self, configs: dict[str, Any], model: Any = None) -> None:
        """在线切片开启时写入 slice 参数并调整 imgsz。

        不改写 ``data`` 路径；切片由自定义 Trainer/Validator/Predictor 在线完成。
        若 UI 未开 slice 但权重 metadata 标明 ``slice=true``，则自动启用（ONNX 场景）。
        训练时额外关闭 mosaic/mixup/cutmix，避免残片被拼成假完整目标。

        Args:
            configs: 即将传给 ultralytics 的参数字典，原地修改。
            model: 可选，已加载模型（用于读 ONNX metadata）。
        """
        do_slice = bool(self.params.get("slice", False)) and self._hook_supports_sahi()
        meta = self._slice_meta_from_model(model) if model is not None else {}
        if not do_slice and self._hook_supports_sahi() and self._parse_meta_bool(meta.get("slice")):
            do_slice = True
            LOGGER.info("从模型 metadata 自动启用在线切片")
            for key in (
                "slice_w", "slice_h", "slice_overlap_w_r", "slice_overlap_h_r",
                "slice_conf", "slice_match_metric", "slice_match_threshold",
            ):
                if key in meta and key not in self.params:
                    self.params[key] = meta[key]

        configs["slice"] = do_slice
        if not do_slice:
            return

        def _overlap(key: str, default: float = 0.25) -> float:
            val = float(self.params.get(key, meta.get(key, default)) or default)
            return min(max(val, 0.0), 0.99)

        slice_w = int(self.params.get("slice_w", meta.get("slice_w", 256)) or 256)
        slice_h = int(self.params.get("slice_h", meta.get("slice_h", 256)) or 256)
        configs["slice_w"] = slice_w
        configs["slice_h"] = slice_h
        configs["slice_overlap_w_r"] = _overlap("slice_overlap_w_r")
        configs["slice_overlap_h_r"] = _overlap("slice_overlap_h_r")
        configs["slice_conf"] = float(self.params.get("slice_conf", meta.get("slice_conf", 0.01)) or 0.01)
        configs["slice_match_metric"] = str(
            self.params.get("slice_match_metric", meta.get("slice_match_metric", "IOS")) or "IOS"
        ).upper()
        configs["slice_match_threshold"] = float(
            self.params.get("slice_match_threshold", meta.get("slice_match_threshold", 0.5)) or 0.5
        )
        if "bg_scale" in self.params:
            configs["bg_scale"] = float(self.params.get("bg_scale", 0.5))
        configs["imgsz"] = max(slice_w, slice_h)
        # 切片训练：残片 + mosaic 会学到截断目标，强制关闭
        configs["mosaic"] = 0.0
        configs["mixup"] = 0.0
        configs["cutmix"] = 0.0

    @staticmethod
    def _bind_predict(
        model: Any, engine_overrides: dict[str, Any], configs: dict[str, Any],
    ) -> Callable[..., Any]:
        """选出真正会用到自定义预测器的 predict。

        ``YOLOE.predict`` 把 ``predictor`` 收进自己的形参，调用父类时丢掉了。
        切片预测器因此到不了，整图会按长边 letterbox。这里改走 ``Model.predict``，
        并保留 YOLOE 默认的类别无关 NMS。

        Args:
            model: 已加载的 ultralytics 模型。
            engine_overrides: 钩子返回的预测器等覆盖项。
            configs: 即将传入预测的参数，可能补上 ``agnostic_nms``。

        Returns:
            绑定在该模型上的 predict 方法。
        """
        predict = model.predict
        predictor = engine_overrides.get("predictor")
        if predictor is None:
            return predict
        names = predict.__code__.co_varnames
        if "predictor" in names and "visual_prompts" in names:
            configs.setdefault("agnostic_nms", True)
            LOGGER.info(f"YOLOE 预测走在线切片 predictor={predictor.__name__}")
            return super(type(model), model).predict
        return predict

    @staticmethod
    def _take_non_yolo_args(configs: dict[str, Any]) -> dict[str, Any]:
        """从即将交给 ultralytics 的参数里取出它不认识的键。

        切片宽高、重叠和背景比例只服务于在线切片，不能进 ``get_cfg``。
        取出的字典由 ``slice_args_scope`` 在同一次训练、验证或预测里交回切片逻辑。

        Args:
            configs: 即将传给 ultralytics 的参数字典，原地修改。

        Returns:
            被取出的键值。没有这些键时返回空字典。
        """
        taken = {key: configs.pop(key) for key in _NON_YOLO_ARG_KEYS if key in configs}
        if taken:
            LOGGER.debug(f"已取出 ultralytics 不接受的参数 keys={list(taken)}")
        return taken

    def _drop_unsupported_export_args(self, configs: dict[str, Any]) -> None:
        """去掉当前导出格式不支持的专用参数。

        界面会把全部导出项一起下发。``workspace`` 只属于 TensorRT；
        传给 ONNX 时 Ultralytics 会断言失败。切片参数不进入 Exporter 构造参数，
        改由 ``_cb_export_start`` 写入 metadata。

        Args:
            configs: ``_prepare_configs("export")`` 得到的参数字典，原地修改。
        """
        from openly.modules.training.models.yolo.ultralytics.engine.exporter import export_formats

        # 切片参数只用于 imgsz 与 metadata，不传给 Exporter overrides
        for key in _NON_YOLO_ARG_KEYS:
            configs.pop(key, None)

        fmt = str(configs.get("format", "")).lower()
        fmt = {"tensorrt": "engine", "trt": "engine", "tflite": "litert", "tfjs": "litert"}.get(fmt, fmt)
        fmts = export_formats()
        valid = dict(zip(fmts["Argument"], fmts["Arguments"])).get(fmt)
        if valid is None:
            return
        checked = set().union(*fmts["Arguments"]) - {"conf", "iou", "name", "quantize", "nms"}
        allowed = set(valid)
        dropped = [key for key in configs if key in checked and key not in allowed]
        for key in dropped:
            configs.pop(key)
        if dropped:
            LOGGER.debug(f"已忽略当前格式不支持的导出参数 format={fmt} keys={dropped}")

    def _predict_manifest(self, source: str | list[str]) -> tuple[str | list[str], Path | None]:
        """把多图路径列表写成清单文件，避免被当成单个大 batch。

        Args:
            source: 图像路径或路径列表。

        Returns:
            预测源，以及需要在预测结束后删除的清单路径。单张路径不写清单。
        """
        if not isinstance(source, (list, tuple)) or len(source) <= 1:
            single = source[0] if isinstance(source, (list, tuple)) and source else source
            return single, None
        fd, name = tempfile.mkstemp(suffix=".txt", prefix="openly_predict_")
        manifest = Path(name)
        written = False
        try:
            # LoadImagesAndVideos 按 UTF-8 读清单；中文 Windows 默认 GBK 会在中文路径处解码失败
            with open(fd, "w", encoding="utf-8") as handle:
                handle.write("\n".join(str(path) for path in source))
            written = True
        finally:
            if not written:
                try:
                    manifest.unlink(missing_ok=True)
                except OSError:
                    LOGGER.exception(f"删除预测清单失败 path={manifest}")
        LOGGER.debug(f"预测使用图像清单 path={manifest} count={len(source)}")
        return str(manifest), manifest

    def interrupt(self) -> None:
        """中断当前运行的模型操作（重写 TrainModel）。

        - 训练：仅设标志，由 ``_cb_train_start`` / ``_cb_train_epoch_end``
          写入 ``trainer.stop = True``。
        - 独立验证：由 ``_cb_val_batch_start`` 抛出 ``InterruptedError``。
        - 预测：由 ``_cb_predict_batch_start`` 抛出 ``InterruptedError``。
        """
        self._stop_requested = True
