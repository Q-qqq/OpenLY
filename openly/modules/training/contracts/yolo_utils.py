"""YOLO/Ultralytics 工具函数 —— .pt checkpoint 读取、模型 stride、路径解析等。

提取自 ``yolo_param_schema.py`` 和 ``yolo_model.py``，统一入口避免重复代码。
"""

from __future__ import annotations

from pathlib import Path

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


def resolve_pt_path(model_name: str) -> str | None:
    """将 .pt 模型名解析为完整路径。

    依次尝试：直接路径 → weights 目录。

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
    # 在 weights 目录下查找
    weights_dir = PATHES.get_weights_dir()
    candidate = weights_dir / model_name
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
