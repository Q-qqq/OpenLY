"""YOLO/Ultralytics 工具函数 —— .pt checkpoint 读取、模型 stride、路径解析等。

提取自 ``yolo_param_schema.py`` 和 ``yolo_model.py``，统一入口避免重复代码。
"""

from __future__ import annotations

from pathlib import Path

from openly.share import LOGGER, ROOT
from openly.share.enums.tasks import canonical_task
from openly.share.Pathes import PATHES
from openly.share.file_io import read_yaml


# ═══════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════

# ultralytics cfg/models/ 目录（用于训练模式模型选项和 stride 推导）
_ULTRA_MODELS_DIR = (
    Path(__file__).resolve().parent.parent / "models" / "yolo" / "ultralytics" / "cfg" / "models"
)


# ═══════════════════════════════════════════════════════
# 权重目录
# ═══════════════════════════════════════════════════════

# 权重档位顺序（模型下拉列表按此排序）
_SCALE_ORDER = ("n", "s", "m", "l", "x")

# 内置 weights 目录只分发 YOLO 系权重；sam2 / mobileclip 等辅助权重不进模型选项
_YOLO_FAMILY_KEYS = ("yolo", "rtdetr")

# 非 YOLO 训练产物的辅助权重（SAM 预标注、CLIP 文本编码器等）
_AUX_WEIGHT_KEYS = ("sam2", "sam3", "mobileclip", "clip")


def is_aux_weight(name: str) -> bool:
    """是否为辅助权重（SAM / CLIP 等），不可作为训练或推理模型选项。"""
    stem = Path(name).stem.lower()
    return any(key in stem for key in _AUX_WEIGHT_KEYS)


def is_yoloe_name(name: str) -> bool:
    """文件名（无路径）是否为 YOLOE 模型。"""
    return "yoloe" in Path(name).stem.lower()


def pt_task_kind(name: str) -> str:
    """按文件名推断权重所属任务，供模型下拉列表归类。

    后缀约定与 ``ultralytics cfg/models/`` 的 yaml 命名一致：
    ``-seg`` 分割、``-cls`` 分类、``-pose`` 姿态、``-obb`` 旋转框、
    ``-sem`` 语义分割，其余为检测。RT-DETR 归入检测，架构另由
    ``is_rtdetr_model`` 判断。

    Args:
        name: 权重文件名（可带路径）。

    Returns:
        任务名（detect / segment / yoloe / ...）；非 YOLO 系权重
        （如 ``sam2_hiera_small.pt``）或开放词汇检测权重返回空字符串。
    """
    stem = Path(name).stem.lower()
    if not any(key in stem for key in _YOLO_FAMILY_KEYS):
        return ""
    if "yoloe" in stem:
        return "yoloe"
    if "world" in stem:
        # 开放词汇检测权重不在任何项目任务中直接可选
        return ""
    if "-cls" in stem:
        return "classify"
    if "-pose" in stem:
        return "pose"
    if "-obb" in stem:
        return "obb"
    if "-sem" in stem:
        return "semantic"
    if "-seg" in stem:
        return "segment"
    return "detect"


def is_rtdetr_model(model_path: str) -> bool:
    """模型是否为 RT-DETR 架构。

    yaml 和预训练权重看文件名是否含 ``rtdetr``。``best.pt`` / ``last.pt``
    文件名不含架构，再读 checkpoint 的 ``train_args.model`` 或模型类名。

    Args:
        model_path: 模型 yaml / 权重路径，可以是未解析的文件名。

    Returns:
        是 RT-DETR 时为 True。
    """
    if not model_path:
        return False
    if "rtdetr" in Path(model_path).stem.lower():
        return True
    if not str(model_path).lower().endswith((".pt", ".pth")):
        return False
    resolved = resolve_pt_path(model_path) or model_path
    if not Path(resolved).is_file():
        return False
    ckpt = _load_pt_checkpoint(str(resolved))
    if not ckpt:
        return False
    train_args = ckpt.get("train_args") or {}
    if isinstance(train_args, dict):
        origin = str(train_args.get("model", ""))
        if origin and "rtdetr" in Path(origin).stem.lower():
            return True
    model_obj = ckpt.get("ema") or ckpt.get("model")
    if model_obj is not None and "RTDETR" in type(model_obj).__name__.upper():
        return True
    yaml = getattr(model_obj, "yaml", None)
    if isinstance(yaml, dict):
        head = yaml.get("head") or []
        if head and isinstance(head[-1], (list, tuple)) and len(head[-1]) >= 2:
            if "rtdetr" in str(head[-1][-2]).lower():
                return True
    return False


def get_builtin_weights_dir() -> Path:
    """内置权重目录：``<程序根>/weights/``。

    YOLOE 预训练权重固定放在这里，不复制进实验目录。
    """
    return ROOT / "weights"


def get_experiment_weights_dir() -> Path | None:
    """当前实验的 weights 目录；未绑定实验时返回 None。"""
    exp_dir = PATHES.experiment_dir
    if not exp_dir or str(exp_dir) in ("", "."):
        return None
    return PATHES.get_weights_dir()


# Windows 文件名非法字符（含路径分隔符，防止用户写出目录层级）
_ILLEGAL_NAME_CHARS = '<>:"/\\|?*'


def sanitize_export_name(name: str) -> str:
    """清洗用户输入的导出文件名（不含扩展名）。

    去掉路径分隔符与 Windows 非法字符，避免导出产物写到自己目录之外；
    处理空白后为空时返回空字符串，由调用方回退到默认文件名。

    Args:
        name: 用户在「导出文件名」中输入的文本。

    Returns:
        可安全用于 ``weights/<name>.<后缀>`` 的文件名主干。
    """
    text = str(name or "").strip()
    if not text:
        return ""
    cleaned = "".join("_" if ch in _ILLEGAL_NAME_CHARS else ch for ch in text)
    cleaned = cleaned.strip().strip(".")
    for suffix in (".pt", ".pth", ".onnx", ".engine", ".torchscript"):
        if cleaned.lower().endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
    if cleaned != text:
        LOGGER.info(f"导出文件名已清洗 old={text!r} new={cleaned!r}")
    return cleaned


# 界面「导出格式」与 ultralytics format 参数 → 产物后缀（扩展名或目录名后缀）
_EXPORT_FORMAT_SUFFIX: dict[str, str] = {
    "pytorch": ".pt",
    "pt": ".pt",
    "torchscript": ".torchscript",
    "onnx": ".onnx",
    "openvino": "_openvino_model",
    "tensorrt": ".engine",
    "trt": ".engine",
    "engine": ".engine",
    "coreml": ".mlpackage",
    "coreai": ".mlpackage",
    "tensorflow savemodel": "_saved_model",
    "tensorflow savedmodel": "_saved_model",
    "saved_model": "_saved_model",
    "tensorflow graphdef": ".pb",
    "pb": ".pb",
    "tensorflow lite": ".tflite",
    "tflite": ".tflite",
    "litert": ".tflite",
    "tensorflow edge tpu": "_edgetpu.tflite",
    "edgetpu": "_edgetpu.tflite",
    "tensorflow.js": ".tflite",
    "tfjs": ".tflite",
    "paddlepaddle": "_paddle_model",
    "paddle": "_paddle_model",
    "mnn": ".mnn",
    "ncnn": "_ncnn_model",
    "imx": "_imx_model",
    "rknn": "_rknn_model",
    "executorch": ".pte",
    "axelera": "_axelera_model",
    "deepx": "_deepx_model",
    "qnn": "_qnn_model",
    "hailo": "_hailo_model",
    "ascend": "_ascend_model",
    "xilinx": "_xilinx_model",
    "stedgeai": "_stedgeai_model",
}


def export_format_suffix(fmt: str) -> str:
    """把导出格式显示名解析成产物后缀。

    Args:
        fmt: 界面下拉项（如 ``ONNX``）或 ultralytics 的 format 参数。

    Returns:
        如 ``.onnx``、``.engine``、``_openvino_model``。无法识别时返回空字符串。
    """
    key = " ".join(str(fmt or "").strip().lower().split())
    return _EXPORT_FORMAT_SUFFIX.get(key, "")


def _quantize_is_int8(value: object) -> bool:
    """量化精度是否会让 ONNX 另存为 ``*_int8``。"""
    return str(value if value is not None else "").strip().lower() in {"8", "int8"}


def existing_export_artifacts(
    export_name: str,
    model_name: str,
    fmt: str,
    quantize: object = None,
) -> list[Path]:
    """当前实验 weights 下，本次导出会覆盖的已有产物。

    文件名与真正导出时一致：优先用「导出文件名」，留空则沿用所选权重的主干。
    只检查当前格式会写出的文件或目录；同名的其它格式（例如已有 ``.onnx``
    再导出 ``.engine``）不会被这次导出替换，因此不算冲突。
    ONNX 的 int8 会先写 ``.onnx`` 再另存 ``_int8.onnx`` 并删掉中间文件，
    两个路径只要已存在都算会被覆盖。

    Args:
        export_name: 界面「导出文件名」，可为空。
        model_name: 所选权重文件名或路径。
        fmt: 导出格式。
        quantize: 量化精度。

    Returns:
        已存在的文件或目录。未绑定实验、名称为空或没有同名产物时为空列表。
    """
    weights_dir = get_experiment_weights_dir()
    if weights_dir is None or not weights_dir.is_dir():
        return []
    stem = sanitize_export_name(export_name) or Path(str(model_name or "")).stem
    if not stem:
        return []
    suffix = export_format_suffix(fmt)
    if not suffix:
        LOGGER.warning(f"无法识别导出格式，跳过同名检查 format={fmt!r}")
        return []
    names = [f"{stem}{suffix}"]
    if suffix == ".onnx" and _quantize_is_int8(quantize):
        names.insert(0, f"{stem}_int8.onnx")
    found: list[Path] = []
    for name in names:
        path = weights_dir / name
        if path.exists():
            found.append(path)
    return found


def _list_pt_names(directory: Path | None) -> list[str]:
    """列出目录下的 .pt 文件名。

    Args:
        directory: 权重目录；None 或不存在时返回空列表。

    Returns:
        排序后的文件名列表。
    """
    if directory is None or not directory.exists():
        return []
    return sorted(p.name for p in directory.glob("*.pt"))


def list_builtin_weights(task: str) -> list[str]:
    """内置 weights 目录下属于指定任务的预训练权重，按档位排序。

    Args:
        task: 任务名（detect / segment / yoloe / classify / pose / obb / semantic）。
            只有文件名归类与之一致的权重才会列出，避免跨任务误选。

    Returns:
        权重文件名列表；目录不存在或没有匹配项时为空列表。
    """
    names = [
        name for name in _list_pt_names(get_builtin_weights_dir())
        if pt_task_kind(name) == task
    ]
    return sorted(names, key=_scale_key)


def _scale_key(name: str) -> tuple[int, str]:
    """权重排序键：按 n/s/m/l/x 档位，未知档位排最后。"""
    stem = Path(name).stem.lower()
    for idx, scale in enumerate(_SCALE_ORDER):
        if f"{scale}-" in stem or stem.endswith(scale):
            return (idx, stem)
    return (len(_SCALE_ORDER), stem)


def list_experiment_checkpoints(task: str = "") -> list[str]:
    """当前实验 weights 目录下可用于恢复训练的 .pt。

    恢复训练需要含 epoch 与 optimizer 的 checkpoint，内置预训练权重不满足，
    故只列实验目录；再按任务过滤掉遗留的其它任务副本与 SAM/CLIP 辅助权重。

    Args:
        task: 项目任务。空字符串时只过滤辅助权重。

    Returns:
        权重文件名列表。
    """
    return list_experiment_weights(task)


def list_experiment_weights(task: str = "") -> list[str]:
    """当前实验训练产出的权重文件名。

    只保留无任务标识的 checkpoint（``best.pt`` / ``last.pt`` 等）与当前
    任务的权重，过滤掉其它任务遗留的副本和 SAM/CLIP 辅助权重。

    Args:
        task: 项目任务。空字符串时不过滤。

    Returns:
        权重文件名列表。
    """
    names = _list_pt_names(get_experiment_weights_dir())
    if not task:
        return [n for n in names if not is_aux_weight(n)]
    return [
        n for n in names
        if pt_task_kind(n) in ("", task) and not is_aux_weight(n)
    ]


def list_weight_names(task: str = "") -> list[str]:
    """列出验证/预测/导出可选的权重文件名。

    只列当前实验 ``weights/`` 下的训练产出（best.pt / last.pt 等）：

    - ``best.pt`` / ``last.pt`` 这类无任务标识的 checkpoint 一律保留；
    - 带其它任务标识的（例如旧实验遗留的 YOLOE 副本）、以及 SAM/CLIP
      辅助权重都不列出。

    YOLOE 是开放词汇任务，内置 ``weights/`` 里的 YOLOE 权重可直接用于
    推理，故额外并入；其它任务的内置权重类别数不同，只能经 ``pretrained``
    迁移，不在此列出。

    Args:
        task: 项目任务。空字符串时只列实验目录权重。

    Returns:
        去重后的文件名列表。
    """
    exp_names = list_experiment_weights(task)
    if not task:
        return exp_names
    if task == "yoloe":
        builtin = list_builtin_weights(task)
        exp_names = [n for n in exp_names if n not in builtin] + builtin
    return exp_names

# ═══════════════════════════════════════════════════════
# .pt checkpoint 读取（内部共享）
# ═══════════════════════════════════════════════════════

def _load_pt_checkpoint(model_path: str) -> dict | None:
    """加载 .pt checkpoint 的完整字典（模型 + train_args）。

    使用 ``torch_safe_load`` 的惰性 import 避免循环依赖。

    Args:
        model_path: .pt 模型文件的完整路径。

    Returns:
        checkpoint 字典，加载失败返回 None。
    """
    try:
        from openly.modules.training.models.yolo.ultralytics.nn.tasks import (
            torch_safe_load,
        )
        ckpt, _ = torch_safe_load(model_path)
        return ckpt if isinstance(ckpt, dict) else None
    except Exception:
        return None


# ═══════════════════════════════════════════════════════
# .pt checkpoint 信息提取
# ═══════════════════════════════════════════════════════

def get_pt_model_info(model_path: str) -> dict | None:
    """从 .pt 模型文件中提取训练时的 imgsz 和 stride。

    通过 ``torch_safe_load`` 加载 checkpoint 字典，
    从 ``train_args`` 中读取训练分辨率，从模型对象中读取 stride。

    分类模型 ``ClassificationModel.stride=1``（无空间约束）会原样返回 1，
    调用方应对 classify 跳过 stride 取整，勿强行抬到 32。

    Args:
        model_path: .pt 模型文件的完整路径。

    Returns:
        ``{"imgsz": int, "stride": int}``，加载失败返回 None。
    """
    ckpt = _load_pt_checkpoint(model_path)
    if ckpt is None:
        return None

    train_args = ckpt.get("train_args", {})
    imgsz = train_args.get("imgsz")
    if imgsz is None:
        return None
    # train_args 偶发为 [h, w] 列表，统一为标量供 UI / 校验使用
    if isinstance(imgsz, (list, tuple)):
        imgsz = int(max(imgsz)) if imgsz else 640
    else:
        imgsz = int(imgsz)

    # 从 checkpoint 中的模型对象提取 stride
    stride = 32
    model_data = ckpt.get("ema") or ckpt.get("model")
    if model_data is not None and hasattr(model_data, "stride"):
        s = model_data.stride
        if hasattr(s, "max"):
            stride = int(s.max().item())
        elif hasattr(s, "__len__"):
            stride = int(max(s))
        else:
            stride = int(s)

    return {"imgsz": imgsz, "stride": stride}


def get_pt_task(model_path: str) -> str:
    """从 .pt checkpoint 中提取训练时的 task 类型。

    对于 .pt 模型文件，通过 ``torch_safe_load`` 读取 ``train_args`` 中的
    ``task`` 字段。非 .pt 文件或读取失败时回退到 ``"detect"``。

    Args:
        model_path: 模型权重文件路径（.pt / .pth）。

    Returns:
        任务类型字符串（detect / segment / classify / pose）。
    """
    if not model_path.endswith((".pt", ".pth")):
        return "detect"

    ckpt = _load_pt_checkpoint(model_path)
    if ckpt is None:
        return "detect"

    return ckpt.get("train_args", {}).get("task", "detect")


def infer_weight_task(model_path: str) -> str:
    """用 Ultralytics 自己的任务判断读取 .pt 所属任务。

    ``load_checkpoint`` 会把 ``model.task`` 设为权重里已有的任务，
    没有该属性时调用 ``guess_model_task``，按检测头类型区分
    detect / segment / semantic / classify / pose / obb。
    Ultralytics 没有 ``yoloe`` 这个任务名，``YOLOEModel`` 在这里映射为 ``yoloe``。
    直接把路径交给 ``guess_model_task`` 只会看文件名，认不出 ``best.pt``。

    Args:
        model_path: 权重路径或文件名。

    Returns:
        规范任务名；非权重或加载失败时为空字符串。
    """
    path = Path(model_path)
    if path.suffix.lower() not in {".pt", ".pth"}:
        return ""
    if not path.is_file():
        resolved = resolve_pt_path(path.name)
        if resolved is None:
            return ""
        path = Path(resolved)
    try:
        from openly.modules.training.models.yolo.ultralytics.nn.tasks import (
            guess_model_task,
            load_checkpoint,
        )
        model, _ = load_checkpoint(str(path))
        # guess_model_task 把 YOLOE 分割头判成 segment。权重反序列化的类
        # 来自 ultralytics.nn.tasks，与本文件导入的类不是同一对象，不能 isinstance。
        if any("YOLOE" in cls.__name__ for cls in type(model).__mro__):
            return "yoloe"
        task = str(getattr(model, "task", "") or "").strip().lower()
        if not task:
            task = str(guess_model_task(model) or "").strip().lower()
    except Exception:
        LOGGER.exception(f"读取权重任务失败 path={path}", show_popups=False)
        return ""
    return canonical_task(task) if task else ""


def resolve_pt_path(model_name: str) -> str | None:
    """将 .pt 模型名解析为完整路径。

    依次尝试：直接路径 → 实验 weights 目录 → 内置 weights 目录。

    Args:
        model_name: 模型文件名（如 ``best.pt``）。

    Returns:
        解析后的完整路径，解析失败返回 None。
    """
    if not model_name or not model_name.endswith((".pt", ".pth")):
        return None
    # 直接是完整路径
    if Path(model_name).exists():
        return model_name
    # 依次在实验 weights、内置 weights 目录下查找
    for directory in (get_experiment_weights_dir(), get_builtin_weights_dir()):
        if directory is None:
            continue
        candidate = directory / model_name
        if candidate.exists():
            return str(candidate)
    return None


def check_resume_checkpoint(
    model_path: str,
    *,
    experiment_dir: Path | str | None = None,
) -> tuple[list[str], list[str]]:
    """检测 .pt 是否满足 ultralytics 恢复训练条件。

    与 ``YOLO.train`` 中 ``resume=True`` 分支一致：需要 checkpoint 含
    ``epoch >= 0`` 且带 ``optimizer`` 状态。另检查是否属于当前实验、
    训练是否已完成。

    Args:
        model_path: .pt 权重完整路径。
        experiment_dir: 当前实验目录；提供时校验 ``train_args.save_dir``。

    Returns:
        ``(errors, warnings)`` 文案列表；均可为空表示可安全恢复。
    """
    errors: list[str] = []
    warnings: list[str] = []

    ckpt = _load_pt_checkpoint(model_path)
    if ckpt is None:
        errors.append(
            f"无法加载权重文件「{Path(model_path).name}」，"
            f"请确认文件完整且为有效的 YOLO 训练 checkpoint。"
        )
        return errors, warnings

    epoch = ckpt.get("epoch", -1)
    try:
        epoch_i = int(epoch)
    except (TypeError, ValueError):
        epoch_i = -1
    has_optimizer = ckpt.get("optimizer") is not None

    # 与 ultralytics/engine/model.py resume=True 判定对齐
    if epoch_i < 0 or not has_optimizer:
        missing: list[str] = []
        if epoch_i < 0:
            missing.append("epoch（训练轮次）")
        if not has_optimizer:
            missing.append("optimizer（优化器状态）")
        warnings.append(
            f"所选模型「{Path(model_path).name}」不是可恢复的训练 checkpoint"
            f"（缺少: {', '.join(missing)}）。"
            f"常见于仅导出的推理权重或未完整保存的节点。"
            f"引擎侧可能无法恢复优化器与轮次，而改为继承该 .pt 权重开训；"
            f"建议改选含完整训练状态的 last.pt，或取消勾选「恢复训练」。"
        )

    train_args = ckpt.get("train_args") or {}
    if not isinstance(train_args, dict):
        train_args = {}

    # 训练已跑满 epochs → resume 无意义（对齐 trainer.resume_training assert）
    total_epochs = train_args.get("epochs")
    if (
        has_optimizer
        and epoch_i >= 0
        and isinstance(total_epochs, (int, float))
        and int(total_epochs) > 0
        and epoch_i + 1 >= int(total_epochs)
    ):
        warnings.append(
            f"所选模型已完成全部 {int(total_epochs)} 轮训练"
            f"（当前 epoch={epoch_i + 1}），没有可继续的轮次。"
            f"建议取消勾选「恢复训练」，或将目标 epochs 调大后再恢复。"
        )

    # 权重须来自当前实验目录
    if experiment_dir is not None:
        ckpt_save = train_args.get("save_dir")
        if ckpt_save:
            try:
                if Path(ckpt_save).resolve() != Path(experiment_dir).resolve():
                    errors.append(
                        f"所选权重不属于当前实验。\n"
                        f"checkpoint 实验: {ckpt_save}\n"
                        f"当前实验: {experiment_dir}\n"
                        f"请选择当前实验 weights 目录下的模型。"
                    )
            except OSError:
                warnings.append(
                    f"无法比较 checkpoint 实验路径与当前实验 "
                    f"（checkpoint={ckpt_save}），请确认所选权重来自本实验。"
                )

    return errors, warnings


# ═══════════════════════════════════════════════════════
# 模型 stride 推导
# ═══════════════════════════════════════════════════════

def get_model_stride(model_name: str) -> int:
    """从模型 YAML 中自动推导最大 stride。

    策略（按优先级）：
    1. YAML 显式声明 ``max_stride`` → 直接使用
    2. 分析 backbone 中 stride=2 的 Conv 层数量 → 2^count
    3. 以上均失败 → 默认 32

    标准 YOLO P5 检测头有 5 层 x2 下采样 → stride=32，
    P6 头有 6 层 → stride=64。

    Args:
        model_name: 模型文件名（如 ``yolo11.yaml``）。

    Returns:
        模型的最大 stride 值。
    """
    if not model_name or not _ULTRA_MODELS_DIR.exists():
        return 64

    matches = list(_ULTRA_MODELS_DIR.rglob(model_name))
    if not matches:
        return 64

    try:
        data = read_yaml(matches[0])
        # 1. 显式声明优先
        if "max_stride" in data:
            return int(data["max_stride"])

        # 2. 统计 backbone 中 stride=2 的 Conv 层
        #    backbone 格式: [[from, repeats, module, args], ...]
        #    Conv 类 args: [out_ch, kernel, stride]
        stride_count = 0
        for layer in data.get("backbone", []):
            if len(layer) < 4:
                continue
            module_name = layer[2]
            args = layer[3]
            # Conv / DWConv / GhostConv / Focus 的 args[2] 是 stride
            if isinstance(args, list) and len(args) >= 3 and args[2] == 2:
                stride_count += 1
            # ADown / SCDown 等非标准下采样模块也算一层 stride=2
            elif module_name in ("ADown", "SCDown"):
                stride_count += 1

        if stride_count > 0:
            return 2 ** stride_count

        # 解析失败或 backbone 中无识别到的下采样层 → 保守默认 64
        return 64
    except Exception:
        return 64


# ═══════════════════════════════════════════════════════
# 图像尺寸取整
# ═══════════════════════════════════════════════════════

def round_to_stride(imgsz: int | list[int], stride: int) -> int | list[int]:
    """将图像尺寸取整到 stride 的最近整数倍，最小不低于 stride。

    Args:
        imgsz: 图像尺寸，单值或 [w, h] 列表。
        stride: 模型最大 stride。

    Returns:
        调整后的尺寸，类型与输入一致。
    """
    if isinstance(imgsz, list):
        return [max(stride, round(v / stride) * stride) for v in imgsz]
    return max(stride, round(imgsz / stride) * stride)
