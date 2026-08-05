"""模型加载工具模块。

提供 ``attempt_load_one_weight`` 等模型权重加载相关的工具函数。
"""

from __future__ import annotations

import torch

from openly.modules.training.models.yolo.ultralytics.nn.tasks import (
    guess_model_task,
    torch_safe_load,
)


def attempt_load_one_weight(
    weight: str,
    device: str | torch.device | None = None,
    inplace: bool = True,
    fuse: bool = False,
) -> tuple[torch.nn.Module, dict]:
    """加载单个模型权重文件。

    从 .pt 文件加载 checkpoint，构建模型并推断任务类型。

    Args:
        weight: 模型权重文件路径（.pt）。
        device: 目标设备，默认 CPU。
        inplace: 是否原地操作。
        fuse: 是否融合模型层。

    Returns:
        ``(model, ckpt)`` 元组 —— model 为加载后的 PyTorch 模型，
        ckpt 为原始 checkpoint 字典。
    """
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**(ckpt.get("train_args", {}))}  # combine model and default args
    model = (ckpt.get("ema") or ckpt["model"]).to(device).float()  # FP32 model

    # 模型兼容性更新
    model.args = {k: v for k, v in args.items()}  # attach args to model
    model.pt_path = weight  # attach *.pt file path to model
    model.task = guess_model_task(model)
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval()  # model in eval mode

    # Module updates
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace

    return model, ckpt
