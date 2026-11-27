"""YoloModel 参数准备 —— imgsz / stride / model 路径 / 按操作过滤。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from openly.share import LOGGER
from openly.share.file_io import read_json, read_yaml, write_yaml
from openly.share.Pathes import PATHES
from openly.modules.training.contracts.yolo_utils import (
    get_pt_model_info,
    get_model_stride,
    resolve_pt_path,
    round_to_stride,
)

if TYPE_CHECKING:
    from openly.modules.training.models.yolo.ultralytics import YOLO, RTDETR


class YoloParamMixin:
    """参数加载、迁移与 train/val/predict/export 共用的配置组装。"""

    def load_params(self, param_group: str = "train") -> None:
        """加载参数，并迁移旧版 imgsz、end2end、scale（重写 TrainModel）。"""
        super().load_params(param_group)
        try:
            self._migrate_legacy_imgsz(param_group)
        except Exception:
            LOGGER.exception(f"imgsz 参数迁移失败 group={param_group}")
        try:
            self._migrate_legacy_tile(param_group)
        except Exception:
            LOGGER.exception(f"tile 参数迁移失败 group={param_group}")
        try:
            self._migrate_legacy_end2end(param_group)
        except Exception:
            LOGGER.exception(f"end2end 参数迁移失败 group={param_group}")
        try:
            self._migrate_legacy_scale(param_group)
        except Exception:
            LOGGER.exception(f"scale 参数迁移失败 group={param_group}")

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

    def _migrate_legacy_tile(self, param_group: str) -> None:
        """旧版单参数 ``tile`` → ``tile`` + ``tile_w`` / ``tile_h``。

        旧版 ``tile`` 允许 bool / int / ``[h, w]``（含可编辑下拉框里手写的
        ``"[h, w]"`` 字符串）：int 或数组表示窗口尺寸，``True`` 表示跟随
        imgsz。新 schema 把开关与尺寸拆开，这里把旧值展开到 ``tile_w`` /
        ``tile_h``，保证升级后切窗尺寸不丢失。仅当新键尚未写入时执行。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        params_path = PATHES.get_params_path(param_group)
        data = read_json(params_path)
        values = data.get("values", {}) if data else {}
        if "tile" not in values or "tile_w" in values or "tile_h" in values:
            return
        legacy = values["tile"]
        parsed = self._parse_tile_value(legacy)
        if parsed is None:
            LOGGER.warning(
                f"旧版 tile 无法解析，已跳过 group={param_group} value={legacy!r}"
            )
            return
        if parsed is False:
            # 归一化旧值（如字符串 "false" / 数字 0），保持内存中的布尔形态
            self._params.set_value("tile", False)
            return
        if parsed is True:
            # True 表示跟随 imgsz，迁移后固化为当时的图像尺寸
            tile_w = int(self._params.get_value_or_default("imgsz_w") or 640)
            tile_h = int(self._params.get_value_or_default("imgsz_h") or 640)
        else:
            tile_h, tile_w = parsed
        self._params.set_value("tile", True)
        self._params.set_value("tile_w", tile_w)
        self._params.set_value("tile_h", tile_h)
        LOGGER.info(
            f"旧版 tile 参数已迁移 group={param_group} "
            f"tile={legacy!r} → tile_w={tile_w} tile_h={tile_h}"
        )

    def _migrate_legacy_end2end(self, param_group: str) -> None:
        """旧版 ``end2end`` 布尔开关迁移为三态 ``nms``。

        与 ultralytics ``_handle_deprecation`` 一致：``end2end=True`` → ``nms=False``
        （端到端 NMS-free 检测头）；``end2end=False`` 且原来的 ``nms`` 不是 True
        → ``nms=None``（外部 NMS）。文件里仍保留旧键，直到用户再次保存参数。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        params_path = PATHES.get_params_path(param_group)
        data = read_json(params_path)
        values = data.get("values", {}) if data else {}
        if "end2end" not in values:
            return
        end2end = values["end2end"]
        if not isinstance(end2end, bool):
            LOGGER.warning(
                f"旧版 end2end 不是布尔值，已忽略 group={param_group} value={end2end!r}"
            )
            return
        if end2end:
            nms = False
        elif values.get("nms") is True:
            nms = True
        else:
            nms = None
        self._params.set_value("nms", nms)
        LOGGER.info(
            f"旧版 end2end 已迁移为 nms group={param_group} end2end={end2end} nms={nms}"
        )

    def _migrate_legacy_scale(self, param_group: str) -> None:
        """旧版单参数 ``scale`` → ``scale_min`` / ``scale_max``。

        浮点增益 ``s`` 展开为仿射区间 ``[1-s, 1+s]``；已是二元组则直接写入。
        仅当文件中仍有旧键且新键尚未写入时执行。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema

        params_path = PATHES.get_params_path(param_group)
        data = read_json(params_path)
        values = data.get("values", {}) if data else {}
        if "scale" not in values:
            return
        if "scale_min" in values or "scale_max" in values:
            return
        lo, hi = YOLOParamSchema._legacy_scale_to_range(values["scale"])
        if lo is None or hi is None:
            LOGGER.warning(
                f"旧版 scale 无法解析 group={param_group} value={values['scale']!r}"
            )
            return
        self._params.set_value("scale_min", lo)
        self._params.set_value("scale_max", hi)
        LOGGER.info(
            f"旧版 scale 已迁移 group={param_group} "
            f"scale={values['scale']!r} → scale_min={lo} scale_max={hi}"
        )

    def update_params(self, **kwargs) -> None:
        """更新训练参数（重写 TrainModel）。

        将 kwargs 中与 YOLOParamSchema 参数匹配的键值对写入 self._params。

        Args:
            **kwargs: 要更新的参数键值对，未知键会被忽略。
        """
        for k, v in kwargs.items():
            task = self._params._values.get("task") or "detect"
            self._params.on_value_changed(k, v, "train", task)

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
        op_keys = self._get_operation_param_keys(param_group)
        configs = {k: v for k, v in configs.items() if k in op_keys}
        # 界面不再暴露 workers。不传时 ultralytics 用 default.yaml 的 8，
        # Windows 上会 spawn 子进程并重新执行入口。训练、验证、预测、导出都固定为 0。
        configs["workers"] = 0
        configs["project"] = str(PATHES.get_experiments_root())
        configs["name"] = PATHES.experiment_dir.name
        configs["exist_ok"] = True
        if param_group in ("train", "val"):
            configs["data"], effective_split = self._hook_resolve_data_path(
                PATHES.get_dataset_dir(), configs.get("split", "val"), param_group,
            )
            configs["split"] = effective_split
        self._resolve_model_path(configs)
        self._resolved_model_path = str(configs.get("model", ""))
        configs["imgsz"] = self._compose_imgsz(configs, param_group)
        configs.pop("imgsz_w", None)
        configs.pop("imgsz_h", None)
        configs.pop("model_scale", None)
        self._compose_tile(configs)
        self._compose_scale(configs)
        # ultralytics 不认识项目任务 yoloe，分割版权重的真实任务是 segment
        if configs.get("task") == "yoloe":
            configs["task"] = "segment"
        return configs

    def _compose_tile(self, configs: dict[str, Any]) -> None:
        """将 ``tile`` / ``tile_w`` / ``tile_h`` 组合为 ultralytics 的 ``tile`` 参数。

        ``tile`` 兼容三种写法：bool、正整数、``[h, w]`` 数组。数组按原值
        直接下发（旧版参数文件、预设或外部脚本可能这样写），整数展开为
        方形窗口；bool 开启时用 ``tile_w`` / ``tile_h``，尺寸缺失或非法时
        回退到当前 imgsz，避免把 0 / None 写进切窗逻辑。``tile_overlap``
        钳制到 ``[0, 0.99]``，防止 1.0 导致 1 像素步长。

        Args:
            configs: 参数字典，原地写入 ``tile`` / ``tile_overlap`` 并移除尺寸键。
        """
        if "tile" not in configs:  # export 等分组不启用原生切窗，保持原样
            return
        raw_tile = configs.pop("tile", False)
        imgsz = configs.get("imgsz")
        if isinstance(imgsz, (list, tuple)) and len(imgsz) >= 2:
            default_h, default_w = int(imgsz[0]), int(imgsz[1])
        else:
            default_h = default_w = int(imgsz or 640)

        def _size(key: str, fallback: int) -> int:
            try:
                value = int(configs.pop(key, 0) or 0)
            except (TypeError, ValueError):
                value = 0
            return value if value > 0 else fallback

        tile_w = _size("tile_w", default_w)
        tile_h = _size("tile_h", default_h)
        try:
            overlap = float(configs.get("tile_overlap", 0.2))
        except (TypeError, ValueError):
            overlap = 0.2
        configs["tile"] = self._normalize_tile(raw_tile, tile_h, tile_w)
        clamped = min(max(overlap, 0.0), 0.99)
        if clamped != overlap:
            LOGGER.warning(f"tile_overlap 超出范围，已钳制 value={overlap} → {clamped}")
        configs["tile_overlap"] = clamped

    @classmethod
    def _normalize_tile(cls, raw: Any, tile_h: int, tile_w: int) -> bool | list[int]:
        """把 ``tile`` 归一化为 ultralytics 接受的 bool 或 ``[h, w]`` 数组。

        数组与整数是 ultralytics 原生支持的写法，旧参数文件也可能保留。
        数组顺序为 ``[高, 宽]``；非正数或无法解析时回退到 ``tile_w`` /
        ``tile_h``，保证传给切窗逻辑的尺寸始终为正整数。

        Args:
            raw: 原始 ``tile`` 值（bool / int / [h, w] / 数组字符串）。
            tile_h: bool 开启时使用的窗口高度。
            tile_w: bool 开启时使用的窗口宽度。

        Returns:
            关闭时返回 ``False``，开启时返回 ``[高, 宽]``。
        """
        parsed = cls._parse_tile_value(raw)
        if parsed is None:
            LOGGER.warning(f"tile 值无法解析，已回退到 tile_w/tile_h value={raw!r}")
            return [tile_h, tile_w]
        if parsed is True:
            return [tile_h, tile_w]
        if parsed is False:
            return False
        return parsed

    @staticmethod
    def _parse_tile_value(raw: Any) -> bool | list[int] | None:
        """解析 ``tile`` 的 bool / int / ``[h, w]`` / 数组字符串写法。

        旧版界面允许在可编辑下拉框里手写 ``"[1024, 1024]"``，
        保存后是字符串，这里一并兼容。数组按 ultralytics 约定为
        ``[高, 宽]``。

        Args:
            raw: 原始值。

        Returns:
            ``True`` 表示开启并跟随 imgsz；``False`` 表示关闭；
            列表为 ``[高, 宽]``；无法解析时返回 ``None``。
        """
        if isinstance(raw, bool):
            return raw
        if raw is None:
            return False
        if isinstance(raw, (list, tuple)):
            if len(raw) >= 2:
                try:
                    height, width = int(float(raw[0])), int(float(raw[1]))
                except (TypeError, ValueError):
                    return None
                return [height, width] if height > 0 and width > 0 else None
            return None
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return False
            lowered = text.lower()
            if lowered in ("true", "yes", "1"):
                return True
            if lowered in ("false", "no", "0", "none", "null"):
                return False
            # 兼容 "[1024, 1024]" / "1024, 1024" / "1024"
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1]
            parts = [p.strip() for p in text.split(",") if p.strip()]
            try:
                sizes = [int(float(p)) for p in parts]
            except (TypeError, ValueError):
                return None
            if len(sizes) == 1:
                return [sizes[0], sizes[0]] if sizes[0] > 0 else None
            if len(sizes) >= 2:
                height, width = sizes[0], sizes[1]
                return [height, width] if height > 0 and width > 0 else None
            return None
        if isinstance(raw, (int, float)):
            size = int(raw)
            return [size, size] if size > 0 else False
        return None

    def _compose_scale(self, configs: dict[str, Any]) -> None:
        """将 ``scale_min`` / ``scale_max`` 合成 ultralytics 的 ``scale``。

        检测等任务传 ``(min, max)`` 绝对倍率；分类传浮点增益
        ``1 - scale_min``（``ClassificationDataset`` 再转成面积 ``[1-s, 1]``）。

        Args:
            configs: 参数字典，原地写入 ``scale`` 并移除上下限键。
        """
        if "scale_min" not in configs and "scale_max" not in configs:
            return
        try:
            lo = float(configs.pop("scale_min", 0.5))
            hi = float(configs.pop("scale_max", 1.5))
        except (TypeError, ValueError):
            configs.pop("scale_min", None)
            configs.pop("scale_max", None)
            LOGGER.warning("缩放范围无效，已跳过合成 scale")
            return
        if lo > hi:
            lo, hi = hi, lo
        task = str(
            configs.get("task")
            or (self._params._values.get("task") if self._params is not None else "")
            or ""
        )
        if task == "classify":
            # 面积下限 ≈ scale_min（钳制到 [0, 1]）→ 增益 s = 1 - 下限
            area_lo = max(0.0, min(1.0, lo))
            configs["scale"] = float(max(0.0, min(1.0, 1.0 - area_lo)))
        else:
            configs["scale"] = (lo, hi)

    def _compose_imgsz(self, configs: dict[str, Any], param_group: str) -> int | list[int]:
        """将 imgsz_w / imgsz_h 组合为 ultralytics 的 imgsz 参数。

        检测等任务：宽高取整到模型 stride 最近倍数。
        分类任务：``ClassificationModel`` 无 stride 约束，保持用户设定值。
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
        model_path = str(configs.get("model", ""))
        task = str(
            configs.get("task")
            or (self._params._values.get("task") if self._params is not None else "")
            or ""
        )
        # 分类无 stride 约束；其余任务按模型 stride 取整
        if task != "classify" and "cls" not in Path(model_path).name.lower():
            stride = self._resolve_stride(model_path)
            imgsz_w = round_to_stride(imgsz_w, stride)
            imgsz_h = round_to_stride(imgsz_h, stride)
        if param_group in ("train", "val"):
            return max(imgsz_w, imgsz_h)
        return [imgsz_h, imgsz_w]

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
        .pt/.pth 相对文件名 → 实验 weights 目录，其次内置 weights 目录。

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
            # 内置 YOLOE 权重不进实验目录，需回退到程序根 weights/
            resolved = resolve_pt_path(model_path)
            if resolved is None:
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            configs["model"] = resolved
            return
        if not Path(model_path).exists():
            raise FileNotFoundError(f"模型文件 {model_path} 不存在")
        configs["model"] = model_path

    def _resolve_scale_model_path(self, model: str, scale: str) -> str:
        """解析模型路径，支持 yaml 配置复制和模型尺度选择 (n/s/m/l/x)。

        若 model 为 yaml 配置，复制到实验路径下并重命名。

        Args:
            model: 模型路径或配置名。
            scale: 模型尺度。

        Returns:
            最终模型路径。
        """
        from openly.modules.training.models.yolo.ultralytics.nn.tasks import guess_model_scale
        from openly.modules.training.models.yolo.ultralytics.utils.checks import check_yaml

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

                new_model_path = PATHES.get_models_dir() / new_model.name
                if not new_model_path.parent.exists():
                    new_model_path.parent.mkdir(parents=True, exist_ok=True)
                write_yaml(new_model_path, model_cfg)
                return str(new_model_path)
            except Exception:
                LOGGER.exception(f"解析scale模型路径失败 model={model} scale={scale}")
                return model
        return model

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
