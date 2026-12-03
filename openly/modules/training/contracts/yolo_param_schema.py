"""YOLO/Ultralytics 参数配置 Schema。

``YOLOParamSchema`` 将所有 YOLO 训练/验证/预测/导出参数定义为类变量，
每个变量是 ``ParamDef`` 实例。通过 ``get(key)`` 按属性名查找。

``level_params`` 和 ``section_params`` 从每个 ParamDef 的
``min_level`` / ``operations`` / ``section`` 字段自动聚合生成。

``operations`` 表示参数被哪些操作使用（train/val/predict/export），
支持逗号分隔多值（如 ``"train,val,predict"``）或 ``"All"``。
在对话框中按当前 param_group 过滤：仅当 param_group 出现在
operations 中时才显示该参数。

用法::

    schema = YOLOParamSchema()
    schema.get("epochs")            # → ParamDef(name="学习周期", default=100, ...)
    schema.on_value_changed("task", "segment")  # → ParamUpdates(refresh_items={"model"})
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.Pathes import PATHES
from openly.share.file_io import read_yaml
from openly.modules.training.contracts.param_schema import (
    Level,
    ParamDef,
    ParamSchema,
    ParamUpdates,
    ParamValidationResult,
)
from openly.modules.training.contracts.yolo_utils import (
    _ULTRA_MODELS_DIR,
    check_resume_checkpoint,
    get_model_stride,
    get_pt_model_info,
    is_yoloe_name,
    list_builtin_weights,
    list_experiment_checkpoints,
    list_experiment_weights,
    list_weight_names,
    pt_task_kind,
    resolve_pt_path,
    round_to_stride,
)

_TASK_ITEMS: dict[str, list[str]] = {
    "detect": ["detect"],
    "segment": ["segment", "detect"],
    "yoloe": ["yoloe"],
    "semantic": ["semantic"],
    "classify": ["classify"],
    "obb": ["obb", "detect"],
    "pose": ["pose", "detect"],
}

# 检测系任务（不含 classify）：分类训练走 torchvision 增强管线，
# mosaic / degrees 等检测仿射增强对其无效，应用此范围隐藏。
_DET_AUG_TASKS = "detect,segment,yoloe,obb,pose,semantic"

# 已知的任务后缀（用于归类 detect 时排除）
_KNOWN_TASK_SUFFIXES = ("-seg", "-pose", "-cls", "-obb", "-world", "-sem")


def _collect_train_models() -> dict[str, list[str]]:
    """遍历 ultralytics cfg/models/ 目录，按任务归类所有模型 YAML 文件。

    YOLOE 仅归入 ``yoloe``（须同时含 ``yoloe`` 与 ``-seg``）；
    检测头 yaml（如 ``yoloe-11.yaml``）不进入任何任务列表。

    Returns:
        {任务名: [模型文件名列表]} 的字典。
    """
    if not _ULTRA_MODELS_DIR.exists():
        return {}

    all_yamls = sorted(_ULTRA_MODELS_DIR.rglob("*.yaml"))
    seen: set[str] = set()
    files: list[str] = []
    for p in all_yamls:
        if p.name not in seen:
            seen.add(p.name)
            files.append(p.name)

    result: dict[str, list[str]] = {}

    # detect：不含任何已知任务后缀，且排除 yoloe
    result["detect"] = [
        f for f in files
        if not any(s in Path(f).stem for s in _KNOWN_TASK_SUFFIXES)
        and not is_yoloe_name(f)
    ]
    # segment：-seg 且排除 yoloe
    result["segment"] = [
        f for f in files
        if "-seg" in Path(f).stem and not is_yoloe_name(f)
    ]
    # yoloe：文件名同时含 yoloe 与 -seg
    result["yoloe"] = [
        f for f in files
        if is_yoloe_name(f) and "-seg" in Path(f).stem
    ]
    # semantic
    result["semantic"] = [f for f in files if "-sem" in Path(f).stem]
    # pose
    result["pose"] = [f for f in files if "-pose" in Path(f).stem]
    # classify
    result["classify"] = [f for f in files if "-cls" in Path(f).stem]
    # obb
    result["obb"] = [f for f in files if "-obb" in Path(f).stem]
    # RT-DETR（rtdetr-l.yaml、yolov8-rtdetr.yaml）归入 detect，不单列任务

    return result


def _get_model_scales(model_name: str) -> list[str]:
    """从指定模型 YAML 中读取可用的 scales（n/s/m/l/x 等）。

    权重文件（``.pt`` / ``.pth``）结构已固定，没有可选尺寸。
    已存在的 yaml 直接读取；纯文件名则在 ultralytics 模型目录中按文件名查找。
    ``Path.rglob`` 不接受带盘符的绝对路径，浏览得到的路径不能原样传入。

    Args:
        model_name: 模型文件名或路径（如 ``yolo12.yaml``、浏览得到的 .pt 路径）。

    Returns:
        模型支持的 scale 列表；非 yaml 或解析失败时返回空列表。
    """
    if not model_name:
        return []

    path = Path(model_name)
    suffix = path.suffix.lower()
    # 权重已含完整结构，model_scale 只对 yaml 结构定义有意义
    if suffix in {".pt", ".pth"}:
        return []

    yaml_path: Path | None = None
    if suffix in {".yaml", ".yml", ".yam"} and path.is_file():
        yaml_path = path
    elif _ULTRA_MODELS_DIR.exists():
        # 只用文件名：绝对路径交给 rglob 会抛 Non-relative patterns
        name = path.name
        if name and not Path(name).is_absolute():
            matches = list(_ULTRA_MODELS_DIR.rglob(name))
            if matches:
                yaml_path = matches[0]

    if yaml_path is None:
        return []

    try:
        data = read_yaml(yaml_path)
        scales = data.get("scales", {})
        if isinstance(scales, dict):
            return list(scales.keys())
    except Exception:
        LOGGER.exception(f"读取模型尺寸失败 path={yaml_path}", show_popups=False)

    return []


def _unique_extend(*groups: list) -> list:
    """按顺序合并多组选项，去掉重复项（按 ``str`` 比较）。

    Args:
        *groups: 各组选项列表，可以混有 ``False`` / ``None`` / 文件名。

    Returns:
        去重后的合并列表，保留首次出现的顺序。
    """
    seen: set[str] = set()
    result: list = []
    for group in groups:
        for item in group:
            key = str(item)
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
    return result


# ═══════════════════════════════════════════════════════
# YOLOParamSchema
# ═══════════════════════════════════════════════════════

class YOLOParamSchema(ParamSchema):
    """YOLO/Ultralytics 参数配置 schema。

    所有 ~80 个参数定义为类变量（``ParamDef`` 实例），
    通过 ``get(key)`` 按属性名查找。

    ``min_level`` / ``operations`` / ``section`` 内聚在每个 ParamDef 中，
    ``level_params`` 和 ``section_params`` 由基类自动聚合生成。
    """
    # ── 分组显示顺序 ──
    section_order = [
        "任务与模型", "基础参数", "切分参数", "验证配置",
        "超参数", "数据增强", "预测配置", "可视化", "导出配置",
    ]

    #region 参数定义
    # ── 任务 & 模型 ──────────────────────────────

    task = ParamDef(
        key="task", name="任务",
        description="训练任务类型，包括目标检测、实例分割、图像分类、姿态估计等",
        widget_type="QComboBox", param_type="string", default="detect",
        edit=False, task="All",
        min_level=Level.BEGINNER, operations="train", section="任务与模型",
    )

    model_scale = ParamDef(
        key="model_scale", name="模型尺寸",
        description="选择适合的模型尺寸以平衡精度和速度",
        widget_type="QComboBox", param_type="string", default="n",
        edit=False, task="All",
        items=["n", "s", "m", "l", "x"],
        min_level=Level.BEGINNER, operations="train", section="任务与模型",
    )

    model = ParamDef(
        key="model", name="模型",
        description="模型文件路径，支持预训练权重(.pt)或模型结构定义(.yaml)文件",
        widget_type="QComboBox", param_type="string", default="yolo26.yaml",
        edit=True, task="All", browsable=True,
        file_filter="模型文件 (*.pt *.pth *.yaml *.yml)",
        min_level=Level.BEGINNER, operations="All", section="基础参数",
    )

    # ── 切片参数 ────────────────────────────────

    slice = ParamDef(
        key="slice", name="切分",
        description="是否对大图做在线切片（detect/segment/semantic/yoloe）；export 写入 ONNX metadata",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="detect,segment,semantic,yoloe", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict,export", section="切分参数",
    )

    slice_w = ParamDef(
        key="slice_w", name="小图宽度",
        description="切片后每个小图像的宽度（像素）",
        widget_type="QSpinBox", param_type="int", default=512,
        min=32, max=10000, task="detect,segment,semantic,yoloe", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict,export", section="切分参数",
    )

    slice_h = ParamDef(
        key="slice_h", name="小图高度",
        description="切片后每个小图像的高度（像素）",
        widget_type="QSpinBox", param_type="int", default=512,
        min=32, max=10000, task="detect,segment,semantic,yoloe", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict,export", section="切分参数",
    )

    slice_overlap_w_r = ParamDef(
        key="slice_overlap_w_r", name="重叠宽度",
        description="相邻切片水平重叠比例，须 < 1（=1 会导致死循环）",
        widget_type="QDoubleSpinBox", param_type="float", default=0.25,
        min=0.0, max=0.99, decimal=3, step=0.05, task="detect,segment,semantic,yoloe", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict,export", section="切分参数",
    )

    slice_overlap_h_r = ParamDef(
        key="slice_overlap_h_r", name="重叠高度",
        description="相邻切片垂直重叠比例，须 < 1（=1 会导致死循环）",
        widget_type="QDoubleSpinBox", param_type="float", default=0.25,
        min=0.0, max=0.99, decimal=3, step=0.05, task="detect,segment,semantic,yoloe", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict,export", section="切分参数",
    )

    bg_scale = ParamDef(
        key="bg_scale", name="背景样本比例",
        description="训练时对无标签空切片按此比例抽样；验证剔除全部空切片，仅保留有标签切片",
        widget_type="QDoubleSpinBox", param_type="float", default=0.4,
        min=0.0, max=1.0, decimal=3, step=0.1, task="detect,segment,semantic,yoloe", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="切分参数",
    )

    slice_conf = ParamDef(
        key="slice_conf", name="切片置信度",
        description="检测/实例分割：切片后处理低阈值，合并后再按 conf 过滤。语义分割忽略此参数",
        widget_type="QDoubleSpinBox", param_type="float", default=0.01,
        min=0.001, max=0.5, decimal=3, step=0.01, task="detect,segment,yoloe", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict,export", section="切分参数",
    )

    slice_match_metric = ParamDef(
        key="slice_match_metric", name="合并度量",
        description="检测/实例分割 Greedy-NMM 度量（IOS/IOU）。语义分割忽略此参数",
        widget_type="QComboBox", param_type="string", default="IOS",
        items=["IOS", "IOU"], task="detect,segment,yoloe", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict,export", section="切分参数",
    )

    slice_match_threshold = ParamDef(
        key="slice_match_threshold", name="合并阈值",
        description="检测/实例分割 Greedy-NMM 匹配阈值。语义分割忽略此参数",
        widget_type="QDoubleSpinBox", param_type="float", default=0.5,
        min=0.05, max=0.95, decimal=3, step=0.05, task="detect,segment,yoloe", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict,export", section="切分参数",
    )

    # ── 训练基础参数 ────────────────────────────

    epochs = ParamDef(
        key="epochs", name="学习周期",
        description="训练总轮数，每个epoch表示模型遍历完整个训练数据集一次",
        widget_type="QSpinBox", param_type="int", default=100,
        min=0, max=10000, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="基础参数",
    )

    time = ParamDef(
        key="time", name="训练时间（h）",
        description="最大训练时长（小时），达到设定时间后训练将自动停止，优先级高于epochs",
        widget_type="QDoubleSpinBox", param_type="float", default=0,
        min=0.0, max=10000.0, decimal=3, step=1.0, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    patience = ParamDef(
        key="patience", name="早停周期数",
        description="早停机制的容忍周期数，若连续指定轮数验证指标无提升则提前终止训练",
        widget_type="QSpinBox", param_type="int", default=100,
        min=0, max=10000, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    batch = ParamDef(
        key="batch", name="批大小",
        description="批处理大小，每次迭代处理的样本数量，影响训练速度和模型性能",
        widget_type="QSpinBox", param_type="int", default=8,
        min=-1, max=10000, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="基础参数",
    )

    imgsz_w = ParamDef(
        key="imgsz_w", name="图像宽度",
        description="模型输入图像宽度；检测等任务须为模型 stride 倍数，分类无此约束；train/val 时与高度保持一致，predict/export 与高度组合使用",
        widget_type="QLineEdit", param_type="int", default=640,
        task="All", browsable=False,
        min_level=Level.BEGINNER, operations="All", section="基础参数",
    )
    imgsz_h = ParamDef(
        key="imgsz_h", name="图像高度",
        description="模型输入图像高度；检测等任务须为模型 stride 倍数，分类无此约束；train/val 时与宽度保持一致，predict/export 与宽度组合使用",
        widget_type="QLineEdit", param_type="int", default=640,
        task="All", browsable=False,
        min_level=Level.BEGINNER, operations="All", section="基础参数",
    )

    save = ParamDef(
        key="save", name="保存",
        description="是否保存训练检查点和推理结果",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    save_period = ParamDef(
        key="save_period", name="保存周期",
        description="模型保存间隔（epoch），每隔指定轮数保存一次模型，-1表示禁用定期保存",
        widget_type="QSpinBox", param_type="int", default=-1,
        min=-1, max=10000, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    cache = ParamDef(
        key="cache", name="缓存",
        description="是否缓存数据集，加速训练（True=内存，ram/disk=指定方式）",
        widget_type="QComboBox", param_type="bool | string", default=True,
        edit=True, task="All", browsable=False,
        items=[False, True, "ram", "disk"],
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    device = ParamDef(
        key="device", name="驱动",
        description="运行驱动，可选CUDA:0或CPU，使用多GPU训练时也可自定义0,1,2,3..",
        widget_type="QComboBox", param_type="string", default="CUDA:0",
        edit=True, task="All", browsable=False,
        items=["CUDA:0", "CPU"],
        min_level=Level.BEGINNER, operations="All", section="基础参数",
    )

    cfg = ParamDef(
        key="cfg", name="自定义配置",
        description="自定义 YAML 配置文件路径，用于覆盖默认参数值",
        widget_type="QLineEdit", param_type="string", default="",
        edit=False, task="All", browsable=True,
        file_filter="YAML 文件 (*.yaml *.yml)",
        min_level=Level.ADVANCED, operations="All", section="基础参数",
    )

    pretrained = ParamDef(
        key="pretrained", name="预训练",
        description=(
            "预训练权重：可从内置 weights 目录选择同任务的预训练模型，"
            "或浏览自定义 .pt 文件。权重按形状与类别名迁移到当前网络，"
            "类别数不同时不会直接覆盖分类头。"
        ),
        widget_type="QComboBox", param_type="bool | string", default=False,
        edit=True, task="All", browsable=True,
        file_filter="预训练模型 (*.pt *.pth)",
        items=[False],
        min_level=Level.BEGINNER, operations="train", section="基础参数",
    )

    cls_remap = ParamDef(
        key="cls_remap", name="类别映射微调",
        description="跨数据集微调时，按类别名称匹配自动重新映射预训练模型的分类头",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    optimizer = ParamDef(
        key="optimizer", name="优化器",
        description="优化器类型选择，不同优化器适用于不同训练场景",
        widget_type="QComboBox", param_type="string", default="auto",
        edit=True, task="All", browsable=False,
        items=["SGD", "MuSGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp", "auto"],
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    verbose = ParamDef(
        key="verbose", name="详细输出",
        description="是否输出详细训练日志信息",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    seed = ParamDef(
        key="seed", name="随机种子",
        description="使用相同的随机种子，确保可再现性，随机种子固定随机器的初始状态，可获取相同的随机序列",
        widget_type="QSpinBox", param_type="int", default=0,
        min=0, max=10000, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    deterministic = ParamDef(
        key="deterministic", name="确定性",
        description="确保在相同数据集和算法参数的情况下，得到同样的模型结果",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    single_cls = ParamDef(
        key="single_cls", name="单一种类",
        description="单类别模式开关，将所有类别视为同一类别进行训练",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    rect = ParamDef(
        key="rect", name="长边适应",
        description="训练时是否对图像缩放使用长边适应缩放算法，保持图像长宽比例，长边适应img_size和stride，短边适应stride并少量填充",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    cos_lr = ParamDef(
        key="cos_lr", name="学习率余弦化",
        description="余弦退火学习率调度，训练初期学习率高，后期逐渐降低以精细调优",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    resume = ParamDef(
        key="resume", name="恢复训练",
        description=(
            "从所选 .pt 训练节点恢复（须含 epoch 与 optimizer 状态）。"
            "开启后默认选用 last.pt。将沿用上次训练参数；除 imgsz_w/imgsz_h、"
            "batch、device、close_mosaic 外，本次修改的其它参数可能无效。"
            "不满足条件时仅提醒用户；建议选用含完整训练状态的 last.pt。"
        ),
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="基础参数",
    )

    amp = ParamDef(
        key="amp", name="自动混合精度",
        description=(
            "训练精度：True/'fp16' 启用 AMP（默认半精度）；"
            "'bf16' 使用 bfloat16；False/'fp32' 关闭。验证在 AMP 开启时仍用 FP16"
        ),
        widget_type="QComboBox", param_type="bool | string", default=True,
        edit=True, task="All", browsable=False,
        items=[True, False, "fp16", "bf16", "fp32"],
        min_level=Level.INTERMEDIATE, operations="train", section="基础参数",
    )

    fraction = ParamDef(
        key="fraction", name="数据集使用比例",
        description=(
            "数据集使用比例或数量：1=全部；0~1 为比例；大于 1 的整数为样本数；"
            "也可传列表分别控制各 split（test 为 0 表示不用）"
        ),
        widget_type="QDoubleSpinBox", param_type="float | int | list", default=1.0,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    profile = ParamDef(
        key="profile", name="推理分析",
        description="推理性能分析开关，用于分析模型推理速度（ONNX/TensorRT）",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    freeze = ParamDef(
        key="freeze", name="冻结",
        description="网络层冻结设置，可冻结前n层或指定索引列表的层以进行微调",
        widget_type="QLineEdit", param_type="int | list[int] | optional", default=None,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    multi_scale = ParamDef(
        key="multi_scale", name="多尺度缩放",
        description="多尺度缩放范围（图像尺寸的分数），0 表示禁用，如 0.5 表示 [0.5*imgsz, 1.5*imgsz]",
        widget_type="QDoubleSpinBox", param_type="float", default=0.0,
        min=0.0, max=1.0, decimal=2, step=0.1, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    compile = ParamDef(
        key="compile", name="模型编译",
        description=(
            "启用 torch.compile()（backend='inductor'）："
            "True 等同 default；False 关闭；或指定 default / reduce-overhead / max-autotune-no-cudagraphs"
        ),
        widget_type="QComboBox", param_type="bool | string", default=False,
        edit=True, task="All", browsable=False,
        items=[False, True, "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    channels_last = ParamDef(
        key="channels_last", name="channels_last",
        description=(
            "NHWC 内存布局更贴合 GPU Tensor Core 的访存特性，卷积计算时缓存命中率更高，"
            "**在支持的 NVIDIA 显卡上训练速度会变快**，一般能拿到 5%~15% 提速，默认None，自动最优"
        ),
        widget_type="QComboBox", param_type="bool | optional", default=None,
        edit=False, task="All", browsable=False,
        items=[None, True, False],
        min_level=Level.ADVANCED, operations="train,predict", section="基础参数",
    )

    # ── 分割参数 ────────────────────────────────

    overlap_mask = ParamDef(
        key="overlap_mask", name="掩膜叠加(seg)",
        description="分割任务掩膜叠加开关，将每个样本的所有掩膜叠加到单个图像中",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="segment,yoloe", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    mask_ratio = ParamDef(
        key="mask_ratio", name="掩膜下采样(seg)",
        description="分割任务掩膜下采样比例，用于控制掩膜分辨率",
        widget_type="QSpinBox", param_type="int", default=4,
        min=0, max=10000, task="segment,yoloe", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    retina_masks = ParamDef(
        key="retina_masks", name="高精度掩膜",
        description="如果为True，将输出box和输出mask图像都填充缩放至输入图像大小，在裁剪mask在box内；如果为False，输出掩膜时，将输出box同比适应至输出mask图像大小，再裁剪mask在box内，然后缩放mask和box至输入图像大小",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="segment,yoloe", browsable=False,
        min_level=Level.ADVANCED, operations="predict", section="预测配置",
    )

    # ── 分类参数 ────────────────────────────────

    dropout = ParamDef(
        key="dropout", name="随机失活(cls)",
        description="对分类网络层进行随机失活的概率，未失活的则会除以1-dropout，减少过拟合，只用于分类任务",
        widget_type="QDoubleSpinBox", param_type="float", default=0,
        min=0.0, max=1.0, decimal=3, step=0.1, task="classify", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="基础参数",
    )

    # ── 验证参数 ────────────────────────────────

    val = ParamDef(
        key="val", name="验证",
        description="验证开关，是否在训练过程中使用验证集评估模型性能，如果为False，则跳过验证阶段，只在最后一个epoch进行验证",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="验证配置",
    )

    split = ParamDef(
        key="split", name="验证集名称",
        description="要评估的数据集划分：val / test / train，须在数据配置中存在",
        widget_type="QComboBox", param_type="string", default="val",
        edit=True, task="All", browsable=False,
        items=["val", "test", "train"],
        min_level=Level.BEGINNER, operations="train,val", section="验证配置",
    )

    save_json = ParamDef(
        key="save_json", name="保存为JSON文件",
        description=(
            "保存 COCO JSON（detect/segment/pose）、计算检测尺度指标，"
            "或语义分割时保存 PNG 掩膜"
        ),
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="val", section="验证配置",
    )

    conf = ParamDef(
        key="conf", name="置信度",
        description=(
            "置信度阈值；留空时验证默认 0.001（obb 为 0.01），预测默认 0.25。"
            "YOLOv8 以上也表示分类分数"
        ),
        widget_type="QDoubleSpinBox", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=4, step=0.01, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict", section="验证配置",
    )

    iou = ParamDef(
        key="iou", name="Iou",
        description=(
            "NMS 的 IoU 阈值；留空时验证默认 0.7，预测/导出默认 0.5"
        ),
        widget_type="QDoubleSpinBox", param_type="float | optional", default=0.7,
        min=0.0, max=1.0, decimal=4, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train,val,predict", section="验证配置",
    )

    max_det = ParamDef(
        key="max_det", name="最大检测数量",
        description="每张图像最大检测目标数量限制",
        widget_type="QSpinBox", param_type="int", default=300,
        min=0, max=10000, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict", section="验证配置",
    )

    quantize = ParamDef(
        key="quantize", name="量化精度",
        description=(
            "精度设置（替代已弃用的 half/int8）："
            "predict/val 的 16/fp16 或 32/fp32/None 控制 pt/torchscript 计算（CPU 上为 FP32）；"
            "导出另支持 8/int8 与 w8a8|w16a16|w8a16|w8a32；"
            "训练时 8/int8 用于量化感知训练（QAT）"
        ),
        widget_type="QComboBox", param_type="int | string | optional", default=None,
        edit=True, task="All", browsable=False,
        items=[None, 16, 32, "fp16", "fp32", 8, "int8", "w8a8", "w16a16", "w8a16", "w8a32"],
        min_level=Level.ADVANCED, operations="train,val,predict,export", section="验证配置",
    )

    dnn = ParamDef(
        key="dnn", name="dnn推理",
        description="OpenCV DNN后端推理开关，用于ONNX模型推理",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="val,predict", section="验证配置",
    )

    plots = ParamDef(
        key="plots", name="保存结果曲线",
        description="训练曲线保存开关，保存损失、精度等指标的变化曲线图",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        edit=False, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val", section="验证配置",
    )

    nms = ParamDef(
        key="nms", name="NMS模式",
        description=(
            "None：推理后做外部 NMS（默认）。"
            "False：模型支持时使用端到端 NMS-free 检测头。"
            "True：导出时把 NMS 写入模型"
        ),
        widget_type="QComboBox", param_type="bool | optional", default=None,
        edit=False, task="All", browsable=False,
        items=[None, False, True],
        min_level=Level.ADVANCED, operations="All", section="验证配置",
    )

    tile = ParamDef(
        key="tile", name="原生切窗",
        description=(
            "ultralytics 原生大图切窗：开启后按「切窗宽度 / 高度」把原图分成重叠窗口，"
            "逐窗推理或训练后再合并。与自定义「切分」互斥，开启切分时会忽略本参数"
        ),
        widget_type="ToggleSwitch", param_type="bool", default=False,
        edit=False, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict", section="验证配置",
    )

    tile_w = ParamDef(
        key="tile_w", name="切窗宽度",
        description="原生切窗的窗口宽度（源图像素）；仅「原生切窗」开启时生效",
        widget_type="QSpinBox", param_type="int", default=640,
        min=32, max=10000, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict", section="验证配置",
    )

    tile_h = ParamDef(
        key="tile_h", name="切窗高度",
        description="原生切窗的窗口高度（源图像素）；仅「原生切窗」开启时生效",
        widget_type="QSpinBox", param_type="int", default=640,
        min=32, max=10000, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict", section="验证配置",
    )

    tile_overlap = ParamDef(
        key="tile_overlap", name="切窗重叠",
        description="相邻切窗共享的比例：0 表示不重叠，越接近 1 重叠越多（须 < 1）",
        widget_type="QDoubleSpinBox", param_type="float", default=0.2,
        min=0.0, max=0.99, decimal=3, step=0.05, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train,val,predict", section="验证配置",
    )

    # ── 预测参数 ────────────────────────────────

    source = ParamDef(
        key="source", name="预测源",
        description="预测数据源，从数据集中选择要预测的图像子集：train=训练集、val=验证集、not_train=非训练集、all=全部数据（train+val+not_train）",
        widget_type="QComboBox", param_type="string", default="val",
        edit=False, task="All", browsable=False,
        items=["train", "val", "not_train", "all"],
        min_level=Level.BEGINNER, operations="predict", section="预测配置",
    )

    vid_stride = ParamDef(
        key="vid_stride", name="视频帧间隔",
        description="视频源处理帧间隔，跳过指定数量的帧以提高处理速度",
        widget_type="QSpinBox", param_type="int", default=1,
        min=0, max=10000, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="预测配置",
    )

    stream_buffer = ParamDef(
        key="stream_buffer", name="流缓冲",
        description="流缓冲开关，对网络流和摄像头流进行缓冲以避免卡顿",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="预测配置",
    )

    visualize = ParamDef(
        key="visualize", name="可视化",
        description="预测时保存类别激活热图；验证时可视化 TP/FP/FN 混淆情况",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="val,predict", section="预测配置",
    )

    augment = ParamDef(
        key="augment", name="增强",
        description="数据增强预测开关，对输入图像进行增强后再预测以提高精度",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="预测配置",
    )

    agnostic_nms = ParamDef(
        key="agnostic_nms", name="NMS无视种类",
        description="类别无关的NMS开关，不区分类别进行非极大值抑制",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="预测配置",
    )

    classes = ParamDef(
        key="classes", name="使用种类",
        description="类别过滤设置，仅输出指定类别的预测结果",
        widget_type="QLineEdit", param_type="int | list[int] | optional", default=None,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="预测配置",
    )

    embed = ParamDef(
        key="embed", name="指定层输出",
        description="预测时不直接输出结果，而是返回一个指定网络层输出的迭代器，每一次输出都是某层的平均池化图像（特征向量）",
        widget_type="QLineEdit", param_type="List[int]", default=None,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="predict", section="预测配置",
    )

    # ── 可视化参数 ──────────────────────────────

    show = ParamDef(
        key="show", name="显示",
        description="实时显示开关，在支持的环境中实时显示预测结果",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        hidden=True,  # 不在任何等级中暴露，由代码内部控制
    )

    save_frames = ParamDef(
        key="save_frames", name="保存每帧",
        description="帧保存开关，保存预测过程中的每一帧图像",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="可视化",
    )

    save_txt = ParamDef(
        key="save_txt", name="保存结果文本",
        description="文本结果保存开关，将预测结果保存为文本文件",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        hidden=True,  # 由代码内部控制，不暴露给用户
    )

    save_conf = ParamDef(
        key="save_conf", name="保存置信度",
        description="将检测结果的置信度分数保存到输出文本文件中",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="可视化",
    )

    save_crop = ParamDef(
        key="save_crop", name="保存目标裁图",
        description="目标裁剪保存开关，将检测到的目标从原图中裁剪并保存",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="可视化",
    )

    show_labels = ParamDef(
        key="show_labels", name="显示信息标签",
        description="在预测图像的每个目标上显示id name的标签",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="可视化",
    )

    show_conf = ParamDef(
        key="show_conf", name="显示置信度",
        description="在预测图像每个目标的信息标签上添加置信度-id name conf",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="可视化",
    )

    show_boxes = ParamDef(
        key="show_boxes", name="显示目标框",
        description="检测框显示开关，控制是否显示目标边界框",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="predict", section="可视化",
    )

    line_width = ParamDef(
        key="line_width", name="线宽",
        description="检测框线宽；None 表示随图像尺寸自动缩放",
        widget_type="QComboBox", param_type="int | optional", default=None,
        edit=True, task="All", browsable=False,
        items=[None, 1, 2, 3, 4, 5, 8, 10],
        min_level=Level.ADVANCED, operations="predict", section="可视化",
    )

    tracker = ParamDef(
        key="tracker", name="追踪器配置",
        description="目标追踪器配置：botsort / bytetrack / ocsort / deepocsort / fasttrack / tracktrack",
        widget_type="QComboBox", param_type="string", default="tracktrack.yaml",
        edit=True, task="All", browsable=True,
        file_filter="YAML 文件 (*.yaml *.yml)",
        items=["tracktrack.yaml", "botsort.yaml", "bytetrack.yaml", "ocsort.yaml", "deepocsort.yaml", "fasttrack.yaml"],
        min_level=Level.ADVANCED, operations="predict", section="可视化",
    )

    # ── 导出参数 ────────────────────────────────

    export_name = ParamDef(
        key="export_name", name="导出文件名",
        description="导出产物的文件名，不含扩展名（扩展名由导出格式决定）；留空时沿用所选权重的文件名。"
                    "导出产物统一保存到当前实验的 weights 目录，与所选权重所在的目录无关",
        widget_type="QLineEdit", param_type="string", default="",
        edit=False, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="export", section="导出配置",
    )

    export_copy_path = ParamDef(
        key="export_copy_path", name="模型副本导出路径",
        description="导出完成后，用导出模型直接替换此模型文件。必须选择一个已经存在的模型；"
                    "文件不存在时会报错并停止导出。留空则不替换",
        widget_type="QLineEdit", param_type="string", default="",
        edit=False, task="All", browsable=True,
        file_filter="模型文件 (*.onnx *.engine *.pt *.pth *.torchscript *.tflite *.pb);;所有文件 (*)",
        min_level=Level.BEGINNER, operations="export", section="导出配置",
    )

    format = ParamDef(
        key="format", name="导出格式",
        description=(
            "导出目标格式，如 torchscript / onnx / openvino / engine / coreml / "
            "coreai / saved_model / pb / edgetpu / litert / paddle / mnn / ncnn / "
            "imx / rknn / executorch / axelera / deepx / qnn / hailo / ascend / xilinx / stedgeai"
        ),
        widget_type="QComboBox", param_type="string", default="ONNX",
        edit=True, task="All", browsable=False,
        items=[
            "Pytorch", "TorchScript", "ONNX", "OpenVINO", "TensorRT",
            "CoreML", "CoreAI", "TensorFlow SaveModel", "TensorFlow GraphDef",
            "TensorFlow Lite", "LiteRT", "TensorFlow Edge TPU", "TensorFlow.js",
            "PaddlePaddle", "MNN", "NCNN", "IMX", "RKNN", "ExecuTorch",
            "Axelera", "DeepX", "QNN", "Hailo", "Ascend", "Xilinx", "STEdgeAI",
        ],
        min_level=Level.BEGINNER, operations="export", section="导出配置",
    )

    optimize = ParamDef(
        key="optimize", name="optimize",
        description="仅 DeepX：提高编译器优化等级（编译更慢，推理更快）",
        widget_type="ToggleSwitch", param_type="bool", default=False,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="export", section="导出配置",
    )

    dynamic = ParamDef(
        key="dynamic", name="dynamic",
        description="动态形状：torchscript / onnx / openvino / engine / coreml / mnn，支持可变输入尺寸",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="export", section="导出配置",
    )

    simplify = ParamDef(
        key="simplify", name="simplify",
        description="对支持的 ONNX 系导出简化中间 ONNX 图",
        widget_type="ToggleSwitch", param_type="bool", default=True,
        task="All", browsable=False,
        min_level=Level.ADVANCED, operations="export", section="导出配置",
    )

    opset = ParamDef(
        key="opset", name="opset",
        description="支持的 ONNX 系导出：中间 ONNX opset 版本；None 使用 ultralytics 默认",
        widget_type="QComboBox", param_type="int | optional", default=None,
        edit=True, task="All", browsable=False,
        items=[None, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        min_level=Level.ADVANCED, operations="export", section="导出配置",
    )

    workspace = ParamDef(
        key="workspace", name="workspace",
        description="仅 TensorRT engine：工作空间大小（GiB）；None 使用默认",
        widget_type="QComboBox", param_type="float | optional", default=None,
        edit=True, task="All", browsable=False,
        items=[None, 1.0, 2.0, 4.0, 8.0, 16.0],
        min_level=Level.ADVANCED, operations="export", section="导出配置",
    )

    # ── 超参数 ──────────────────────────────────

    lr0 = ParamDef(
        key="lr0", name="初始学习率",
        description="初始学习率，表示训练开始的初始速率，例如SGD优化器初始学习率0.01，Adam优化器初始学习率0.001",
        widget_type="QDoubleSpinBox", param_type="float", default=0.01,
        min=0.0, max=1.0, decimal=10, step=0.01, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    lrf = ParamDef(
        key="lrf", name="最终学习率",
        description="最终学习率比例，决定学习率衰减的最终值(lr0 * lrf)",
        widget_type="QDoubleSpinBox", param_type="float", default=0.01,
        min=0.0, max=1.0, decimal=10, step=0.01, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    momentum = ParamDef(
        key="momentum", name="动量",
        description="基于momentum的梯度下降算法。在梯度更新时，使用指数加权平均法对之前更新的梯度向量进行计算，获取新的平均梯度更新方向，可消除梯度摆动，加速收敛；为0时，将退化为没有momentum的梯度下降，收敛速度大幅度下降；为1时，表示完全没有摩擦，将是无效的训练；0.9是比较合适的值，因为0.9的60次方约等于0.001，相当于仅考虑最近60次迭代产生的梯度值",
        widget_type="QDoubleSpinBox", param_type="float", default=0.937,
        min=0.0, max=1.0, decimal=3, step=0.001, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    weight_decay = ParamDef(
        key="weight_decay", name="权重衰减",
        description="在损失函数上添加L2正则化项（loss+(wd*||w||^2)/2，其中wd为weight_decay）。当weight_decay接近于0时，前向传播将近似于0；反向传播时，将会对参数进行一个权重衰减（1-ŋ*wd）*w - ŋ*(dloss/dw)，这可以抑制较大的权重，防止过拟合，且慢慢减小权重，使其保持在一个较小的范围内",
        widget_type="QDoubleSpinBox", param_type="float", default=0.0005,
        min=0.0, max=1.0, decimal=10, step=0.0001, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    warmup_epochs = ParamDef(
        key="warmup_epochs", name="预热周期",
        description="学习率预热轮数，训练初期逐步增加学习率以稳定训练，可以为小数，表示预热训练总batch数的百分比",
        widget_type="QDoubleSpinBox", param_type="float", default=3,
        min=0.0, max=1000.0, decimal=3, step=1.0, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    warmup_momentum = ParamDef(
        key="warmup_momentum", name="预热动量",
        description="预热初始动量，在预热阶段逐步调整动量值从warmup_momentum逐渐增加至momentum",
        widget_type="QDoubleSpinBox", param_type="float", default=0.8,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    warmup_bias_lr = ParamDef(
        key="warmup_bias_lr", name="预热bias学习率",
        description="预热初始偏置学习率，在预热阶段逐步变化至lr0",
        widget_type="QDoubleSpinBox", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=10, step=0.01, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    distill_model = ParamDef(
        key="distill_model", name="知识蒸馏模型",
        description="知识蒸馏教师模型路径，用于训练时指导学生模型学习",
        widget_type="QLineEdit", param_type="string", default="",
        edit=False, task="All", browsable=True,
        file_filter="模型文件 (*.pt *.pth)",
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    dis = ParamDef(
        key="dis", name="蒸馏损失权重",
        description="知识蒸馏损失权重，控制蒸馏损失在总损失中的比重",
        widget_type="QDoubleSpinBox", param_type="float", default=6.0,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    # ── 损失权重 ────────────────────────────────

    box = ParamDef(
        key="box", name="预测框Iou损失增益",
        description="边界框IOU损失增益系数，控制边界框损失在总损失中的权重（也用于分割掩膜损失）",
        widget_type="QDoubleSpinBox", param_type="float", default=7.5,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    cls = ParamDef(
        key="cls", name="种类损失增益",
        description="分类损失增益系数，控制分类损失在总损失中的权重",
        widget_type="QDoubleSpinBox", param_type="float", default=0.5,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    dfl = ParamDef(
        key="dfl", name="预测框dfl损失增益",
        description=(
            "框距离损失增益：reg_max>1 时为 DFL；"
            "无 DFL 的 YOLO26 上为 L1"
        ),
        widget_type="QDoubleSpinBox", param_type="float", default=1.5,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="超参数",
    )

    pose = ParamDef(
        key="pose", name="关键点位置损失增益",
        description="关键点位置损失增益系数，控制关键点位置损失在总损失中的权重；通过计算真实点和预测点的距离和真实点外接矩形的面积的公式获取关键点的位置损失",
        widget_type="QDoubleSpinBox", param_type="float", default=12,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="pose", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    kobj = ParamDef(
        key="kobj", name="关键点可见性损失增益",
        description="关键点可见性损失增益系数，控制关键点可见性损失在总损失中的权重",
        widget_type="QDoubleSpinBox", param_type="float", default=1.0,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="pose", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    rle = ParamDef(
        key="rle", name="RLE 损失增益(pose)",
        description="关键点 RLE 损失增益系数，只用于姿态估计任务",
        widget_type="QDoubleSpinBox", param_type="float", default=1.0,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="pose", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    angle = ParamDef(
        key="angle", name="旋转框角度损失(obb)",
        description="旋转框角度损失增益系数，只用于旋转目标检测任务",
        widget_type="QDoubleSpinBox", param_type="float", default=1.0,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="obb", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    dlog = ParamDef(
        key="dlog", name="深度 SILog 损失(depth)",
        description="深度估计 SILog（对数）损失增益",
        widget_type="QDoubleSpinBox", param_type="float", default=1.0,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="depth", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    dgrad = ParamDef(
        key="dgrad", name="深度梯度损失(depth)",
        description="深度估计梯度损失增益",
        widget_type="QDoubleSpinBox", param_type="float", default=0.5,
        min=0.0, max=1000.0, decimal=3, step=0.1, task="depth", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    dlam = ParamDef(
        key="dlam", name="深度 SILog 方差焦点(depth)",
        description="深度 SILog 方差焦点：1.0=尺度不变，0.0=log-RMSE",
        widget_type="QDoubleSpinBox", param_type="float", default=1.0,
        min=0.0, max=1.0, decimal=3, step=0.1, task="depth", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    cls_pw = ParamDef(
        key="cls_pw", name="类别权重幂次",
        description=(
            "类别不平衡时的类别权重幂次：0.0=关闭；1.0=完整逆频率加权"
            "（标准逆频率，权重与样本数成反比）；"
            "0 < cls_pw < 1 为平方根级别的温和加权，通常比 1.0 更稳，不容易因极稀有类产生爆炸性梯度"
        ),
        widget_type="QDoubleSpinBox", param_type="float", default=0.0,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    nbs = ParamDef(
        key="nbs", name="标准批数量",
        description=(
            "名义批量大小；优化器每 round(nbs/batch) 个 batch 更新一次 "
            "（梯度累积）。例如 batch=8、nbs=16 → 每 2 个 batch 更新一次"
        ),
        widget_type="QSpinBox", param_type="int", default=64,
        min=1, max=10000, task="All", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="超参数",
    )

    # ── 数据增强 ────────────────────────────────

    close_mosaic = ParamDef(
        key="close_mosaic", name="数据增强关闭周期数",
        description="最后多少轮关闭 Mosaic 等检测系数据增强",
        widget_type="QSpinBox", param_type="int", default=10,
        min=0, max=10000, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.ADVANCED, operations="train", section="数据增强",
    )

    hsv_h = ParamDef(
        key="hsv_h", name="随机色相",
        description="HSV色相增强强度，随机调整图像色相值",
        widget_type="SliderInput", param_type="float", default=0.0,
        min=0.0, max=1.0, decimal=3, step=0.01, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    hsv_s = ParamDef(
        key="hsv_s", name="随机饱和度",
        description="HSV饱和度增强强度，随机调整图像饱和度值",
        widget_type="SliderInput", param_type="float", default=0.0,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    hsv_v = ParamDef(
        key="hsv_v", name="随机色调",
        description="HSV明度增强强度，随机调整图像明度值",
        widget_type="SliderInput", param_type="float", default=0.5,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    degrees = ParamDef(
        key="degrees", name="随机旋转角度",
        description="图像随机旋转角度范围，增强模型对旋转的鲁棒性，旋转范围[-180,180]",
        widget_type="SliderInput", param_type="float", default=60.0,
        min=0.0, max=180.0, decimal=3, step=1.0, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    translate = ParamDef(
        key="translate", name="随机平移比例",
        description="图像随机平移比例，沿水平和垂直方向随机平移图像，平移范围[0.5-t, 0.5+t]",
        widget_type="SliderInput", param_type="float", default=0.2,
        min=0.0, max=0.5, decimal=3, step=0.1, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    scale_min = ParamDef(
        key="scale_min", name="缩放下限",
        description=(
            "随机缩放下限。检测等任务为仿射绝对倍率（与上限组成 (min, max)）；"
            "分类任务表示 RandomResizedCrop 裁剪面积下限"
        ),
        widget_type="SliderInput", param_type="float", default=0.5,
        min=0.0, max=2.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    scale_max = ParamDef(
        key="scale_max", name="缩放上限",
        description=(
            "随机缩放上限。检测等任务为仿射绝对倍率；"
            "须 ≥ 缩放下限。分类几何若已换 letterbox 则主要影响兼容路径"
        ),
        widget_type="SliderInput", param_type="float", default=1.5,
        min=0.0, max=2.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    shear = ParamDef(
        key="shear", name="随机斜切角度",
        description="图像随机斜切角度，对图像进行斜切变换增强，斜切范围[-180, 180]",
        widget_type="SliderInput", param_type="float", default=0.1,
        min=0.0, max=180.0, decimal=3, step=1.0, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    perspective = ParamDef(
        key="perspective", name="随机透视变换",
        description="图像随机透视变换强度，增加透视变换数据增强，透射范围[0, 0.001]",
        widget_type="SliderInput", param_type="float", default=0,
        min=0.0, max=0.001, decimal=5, step=0.0001, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    flipud = ParamDef(
        key="flipud", name="上下翻转概率",
        description="图像上下翻转概率，随机对图像进行上下翻转",
        widget_type="SliderInput", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    fliplr = ParamDef(
        key="fliplr", name="左右翻转概率",
        description="图像左右翻转概率，随机对图像进行左右翻转",
        widget_type="SliderInput", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=3, step=0.1, task="All", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    bgr = ParamDef(
        key="bgr", name="BGR图像概率",
        description="RGB转BGR概率，随机将RGB图像转换为BGR格式",
        widget_type="SliderInput", param_type="float", default=0.01,
        min=0.0, max=1.0, decimal=3, step=0.1, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.ADVANCED, operations="train", section="数据增强",
    )

    mosaic = ParamDef(
        key="mosaic", name="图像拼接概率",
        description="马赛克数据增强概率，将四张图像拼接成一张进行训练",
        widget_type="SliderInput", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=3, step=0.1, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="数据增强",
    )

    mixup = ParamDef(
        key="mixup", name="图像叠加概率",
        description="MixUp数据增强概率，将两张图像按权重叠加，权重随机",
        widget_type="SliderInput", param_type="float", default=0.01,
        min=0.0, max=1.0, decimal=3, step=0.1, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="数据增强",
    )

    cutmix = ParamDef(
        key="cutmix", name="CutMix 概率",
        description="CutMix 数据增强概率，将两张图像按随机区域裁剪并拼接",
        widget_type="SliderInput", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=3, step=0.1, task=_DET_AUG_TASKS, browsable=False,
        min_level=Level.INTERMEDIATE, operations="train", section="数据增强",
    )

    copy_paste_mode = ParamDef(
        key="copy_paste_mode", name="复制黏贴模式",
        description="segment / semantic / obb 的 copy-paste 策略：flip 或 mixup",
        widget_type="QComboBox", param_type="string", default="flip",
        edit=True, task="segment,semantic,yoloe,obb", browsable=False,
        items=["flip", "mixup"],
        min_level=Level.ADVANCED, operations="train", section="数据增强",
    )

    copy_paste = ParamDef(
        key="copy_paste", name="复制黏贴概率",
        description=(
            "segment / semantic / obb：按比例对可复制目标做 copy-paste；"
            "flip 模式下左右翻转后粘贴到对侧"
        ),
        widget_type="SliderInput", param_type="float", default=0.1,
        min=0.0, max=1.0, decimal=3, step=0.1, task="segment,semantic,yoloe,obb", browsable=False,
        min_level=Level.ADVANCED, operations="train", section="数据增强",
    )

    auto_augment = ParamDef(
        key="auto_augment", name="分类自动增强",
        description="只适用于分类任务的自动增强策略，自动随机选取多项增强方式对图像进行增强，"
        "有 randaugment、augmix、autoaugment 可选；启用时 hsv_h/hsv_s/hsv_v 不生效",
        widget_type="QComboBox", param_type="string", default="randaugment",
        edit=True, task="classify", browsable=False,
        items=["randaugment", "augmix", "autoaugment", "False"],
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )

    erasing = ParamDef(
        key="erasing", name="随机擦除概率",
        description="随机擦除增强概率，随机遮挡图像部分区域（仅分类任务）",
        widget_type="SliderInput", param_type="float", default=0.4,
        min=0.0, max=1.0, decimal=3, step=0.1, task="classify", browsable=False,
        min_level=Level.BEGINNER, operations="train", section="数据增强",
    )
    #endregion

    # ── 动态选项解析 ──────────────────────────

    def get(self, key: str, param_group: str = "train", task: str = "detect") -> ParamDef | None:
        """获取参数定义，已根据上下文解析动态选项。

        只读：仅解析 items，不改写 ``_values``。动态值校正见 ``sync_dynamic_values``。
        """
        param = super().get(key, param_group, task)
        if param is None:
            return None

        # 动态选项
        if key == "task":
            items = _TASK_ITEMS.get(task)
        elif key == "model":
            items = self._resolve_model_items(param_group, task)
        elif key == "pretrained":
            items = self._resolve_pretrained_items(self._values.get("task", task))
        elif key == "model_scale":
            items = _get_model_scales(str(self._values.get("model", ""))) or []
        else:
            return param

        if items is not None:
            param = dataclasses.replace(param, items=items)
        return param

    def _resolve_model_items(self, param_group: str, task: str) -> list[str]:
        """按当前 param_group / task / resume 解析 model 下拉选项。

        ``model`` 是网络的结构起点，也可直接选用程序根 ``weights/`` 里
        与当前任务匹配的 .pt：

        - 训练：模型 yaml + 内置 weights 中该任务的 .pt + 当前实验产出的 .pt
          （YOLOE 内置权重放在 yaml 之前，因其本身即可作为结构起点）
        - 恢复训练：当前实验的 checkpoint（内置预训练权重不含优化器状态）
        - 验证/预测/导出：当前实验训练产出 + 内置 weights 中该任务的 .pt
        """
        model_task = self._values.get("task", task)
        exp_pts = list_experiment_weights(model_task)
        if param_group == "train":
            if self._values.get("resume"):
                # last.pt 放首位：开启恢复训练时下拉回退与默认选中都落在它上面
                items = list_experiment_checkpoints(model_task)
                if "last.pt" in items:
                    items = ["last.pt", *[name for name in items if name != "last.pt"]]
                return items
            yamls = _collect_train_models().get(model_task, [])
            builtin = list_builtin_weights(model_task)
            if model_task == "yoloe":
                # YOLOE 权重不复制进实验，预训练权重即结构起点；其后补 yaml 支持从零构建
                return _unique_extend(builtin, yamls, exp_pts)
            return _unique_extend(yamls, builtin, exp_pts)
        # 验证/预测/导出：实验产出在前，同任务的内置权重附在后面
        return _unique_extend(list_weight_names(task), list_builtin_weights(task))

    def _resolve_pretrained_items(self, task: str) -> list:
        """解析 pretrained 下拉选项：关闭项 + 内置权重 + 当前实验 .pt。

        内置权重同时出现在 ``model`` 中，可直接作为结构起点；这里仍保留，
        供从 yaml 构建时做预训练迁移（``YOLO.load()`` 按形状与类名重映射）。
        YOLOE 的内置权重本身即可作结构起点，无需在 pretrained 里重复；
        实验产出的 .pt 仍可作为继续微调的预训练来源。

        Args:
            task: 当前任务类型。

        Returns:
            选项列表，首项恒为 ``False``（不使用预训练）。
        """
        exp_pts = list_experiment_weights(task)
        if task == "yoloe":
            return [False, *exp_pts]
        return [False, *_unique_extend(list_builtin_weights(task), exp_pts)]

    def _coerce_combo_value(self, key: str, items: list, preferred: Any = None) -> bool:
        """若当前值不在选项中，回退到 preferred 或第一项。

        Args:
            key: 参数键。
            items: 合法选项列表（可含 ``False`` 等非字符串项）。
            preferred: 优先回退值（须在 items 中）。

        Returns:
            True 表示发生了回退。
        """
        if not items:
            return False
        current = self._values.get(key)
        if current in items:
            return False
        fallback = preferred if preferred in items else items[0]
        LOGGER.warning(
            f"参数值不在当前选项中 key={key} current={current!r} "
            f"count={len(items)}，已回退为 {fallback!r}"
        )
        self._values[key] = fallback
        return True

    def _is_custom_model_path(self, model_name: str) -> bool:
        """判断 model 是否为用户自定义路径，应保留而不回退。

        带目录的路径一律视为用户指定。裸文件名只在该文件属于「模型可选来源」时
        保留：实验 weights 下的 checkpoint，或内置 weights 中属于当前任务的权重。
        其余裸文件名（如库存 yaml 被切到别的任务后残留）回退到当前任务首项。
        """
        if not model_name:
            return False
        path = Path(model_name)
        if path.is_absolute() or len(path.parts) > 1:
            return True
        current_task = str(self._values.get("task", ""))
        if model_name in list_experiment_weights(current_task):
            return True
        return model_name in list_builtin_weights(current_task)

    @classmethod
    def default_values_for_task(cls, task: str) -> dict[str, Any]:
        """生成新建实验的训练参数：schema 默认值叠加上该任务的预设。

        预设未写的键保持 schema 默认值。``imgsz_w`` / ``imgsz_h`` 不接受预设改写。
        旧预设里的浮点 ``scale`` 会展开为 ``scale_min`` / ``scale_max``。
        最后强制 ``task`` 为项目任务，并按依赖链校正 model / pretrained 等动态项。

        Args:
            task: 项目任务或历史别名。

        Returns:
            可直接写入 ``params_train.json`` 的 ``values`` 字典。
        """
        from openly.share.enums.tasks import canonical_task
        from openly.modules.training.contracts.param_preset import task_default_preset

        name = canonical_task(task) if task else "detect"
        schema = cls()
        preset = task_default_preset(name)
        if preset is not None:
            for key, raw in preset.values.items():
                if key in ("imgsz_w", "imgsz_h"):
                    continue
                if key == "scale":
                    lo, hi = cls._legacy_scale_to_range(raw)
                    if lo is not None and hi is not None:
                        schema.set_value("scale_min", lo)
                        schema.set_value("scale_max", hi)
                    continue
                if schema.has_param(key):
                    schema.set_value(key, raw)
            LOGGER.info(f"新建实验默认参数套用任务预设 preset={preset.key} task={name}")
        schema.set_value("task", name)
        schema.sync_dynamic_values("train", name)
        return schema.get_values()

    @staticmethod
    def _legacy_scale_to_range(raw: Any) -> tuple[float | None, float | None]:
        """旧版浮点增益 ``scale`` 或 ``(min, max)`` 转为上下限。

        浮点 ``s`` 对应仿射区间 ``[1-s, 1+s]``。

        Args:
            raw: 旧值。

        Returns:
            ``(scale_min, scale_max)``；无法解析时为 ``(None, None)``。
        """
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            try:
                lo, hi = float(raw[0]), float(raw[1])
            except (TypeError, ValueError):
                return None, None
            return (lo, hi) if lo <= hi else (hi, lo)
        try:
            gain = float(raw)
        except (TypeError, ValueError):
            return None, None
        lo = max(0.0, 1.0 - gain)
        hi = 1.0 + gain
        return lo, hi

    def sync_dynamic_values(
        self, param_group: str = "train", task: str = "detect",
    ) -> ParamUpdates:
        """按依赖链校正动态选项的当前值：task → model → model_scale → imgsz。

        必须由调用方传入**项目任务**（如对话框 VM 的 ``task``），
        不能在 ``get()`` 中调用：``get()`` 的 ``task`` 常为默认 ``detect``。

        典型场景：分类项目首次打开时 ``_values["task"]`` 仍是默认 ``detect``，
        不在 ``_TASK_ITEMS["classify"]`` 中，必须连同 model 一起纠正。
        ``model`` 为可编辑 ComboBox：用户指定的路径予以保留。

        imgsz 仅做 stride 取整校正；与训练尺寸不一致等提交前检查见 ``validate``。

        Returns:
            同步过程中产生的级联更新（不含提交前警告/错误）。
        """
        task_items = _TASK_ITEMS.get(task)
        if task_items:
            self._coerce_combo_value("task", task_items, preferred=task)

        model_items = self._resolve_model_items(param_group, task)
        current_model = str(self._values.get("model", ""))
        if not self._is_custom_model_path(current_model):
            # 已保存的 resume 若仍指向 yaml，回退时优先 last.pt
            preferred_model = (
                "last.pt"
                if param_group == "train" and self._values.get("resume")
                else None
            )
            self._coerce_combo_value("model", model_items, preferred=preferred_model)

        scale_items = _get_model_scales(str(self._values.get("model", ""))) or []
        self._coerce_combo_value("model_scale", scale_items)

        # 恢复训练与预训练迁移互斥：resume 开启时强制关闭预训练
        if self._values.get("resume") and self._values.get("pretrained") is not False:
            self._values["pretrained"] = False

        pretrained_items = self._resolve_pretrained_items(str(self._values.get("task", task)))
        current_pretrained = self._values.get("pretrained")
        keep_custom_pretrained = False
        if isinstance(current_pretrained, str) and current_pretrained:
            pretrained_path = Path(current_pretrained)
            keep_custom_pretrained = (
                pretrained_path.is_absolute() or len(pretrained_path.parts) > 1
            )
        if not keep_custom_pretrained:
            self._coerce_combo_value("pretrained", pretrained_items, preferred=False)

        updates = ParamUpdates()
        self._validate_imgsz_for_model(
            str(self._values.get("model", "")), updates, task=task,
        )
        return updates

    def validate(
        self, param_group: str = "train", task: str = "detect",
    ) -> ParamValidationResult:
        """提交前校验：依次执行各检查项，汇总 warning / error。

        后续新增检查在此追加调用即可。

        Args:
            param_group: 当前参数分组。
            task: 当前任务类型。

        Returns:
            汇总后的校验结果。
        """
        result = super().validate(param_group, task)
        self._check_imgsz_mismatch(result)
        self._check_tile(result)
        self._check_resume(result, param_group)
        self._check_yaml_freeze(result, param_group)
        self._check_export_copy_path(result, param_group)
        return result

    def _check_tile(self, result: ParamValidationResult) -> None:
        """原生切窗与自定义切分互斥，同时开启时给出提示。

        Args:
            result: 校验结果，警告写入其中。
        """
        if not self._values.get("tile"):
            return
        if self._values.get("slice"):
            result.add_warning(
                "「原生切窗」与自定义「切分」互斥，开启切分时会忽略原生切窗。"
            )

    def _check_export_copy_path(
        self, result: ParamValidationResult, param_group: str,
    ) -> None:
        """导出副本路径必须指向已经存在的模型文件。

        留空表示不替换。填了路径但文件不存在时，阻止导出并让对话框报错。

        Args:
            result: 校验结果，错误写入其中。
            param_group: 当前参数分组。
        """
        if param_group != "export":
            return
        text = str(self._values.get("export_copy_path", "") or "").strip()
        if not text:
            return
        if not Path(text).is_file():
            result.add_error(
                f"要替换的模型不存在：{text}",
                param_key="export_copy_path",
            )

    def _check_resume(
        self, result: ParamValidationResult, param_group: str,
    ) -> None:
        """启用恢复训练时校验 checkpoint 是否可 resume，并写入 error/warning。

        对齐 ultralytics ``YOLO.train`` 对 ``resume=True`` 的判定
        （需 ``epoch >= 0`` 且含 ``optimizer``）；不满足时仅 warning 提醒，不改写 resume。
        """
        if param_group != "train" or not self._values.get("resume"):
            return

        model_name = str(self._values.get("model", "") or "")
        if not model_name.endswith((".pt", ".pth")):
            result.add_error(
                "已启用「恢复训练」，模型必须选择 .pt 权重文件，"
                "不能使用 .yaml 配置。",
                param_key="model",
            )
            return

        pt_path = resolve_pt_path(model_name)
        if pt_path is None:
            result.add_error(
                f"已启用「恢复训练」，但找不到模型文件「{model_name}」。"
                f"请确认文件位于当前实验的 weights 目录。",
                param_key="model",
            )
            return

        exp_dir = PATHES.experiment_dir
        errors, warnings = check_resume_checkpoint(
            pt_path,
            experiment_dir=exp_dir if exp_dir and str(exp_dir) else None,
        )
        for msg in errors:
            result.add_error(msg, param_key="model")
        for msg in warnings:
            result.add_warning(msg)

    def _check_yaml_freeze(
        self, result: ParamValidationResult, param_group: str,
    ) -> None:
        """YAML 结构模型与层冻结冲突时写入 error。

        从 .yaml 构建的是未训练结构，层冻结只适用于已有权重的微调。
        两者同时设置时阻止提交，让用户清空冻结或改用 .pt。

        Args:
            result: 校验结果，错误写入其中。
            param_group: 当前参数分组。冻结仅训练使用。
        """
        if param_group != "train":
            return
        model_name = str(self._values.get("model", "") or "")
        if Path(model_name).suffix.lower() not in {".yaml", ".yml", ".yam"}:
            return
        if not self._freeze_is_set(self._values.get("freeze")):
            return
        result.add_error(
            "模型选择了 YAML 结构文件，同时设置了「冻结」，两者冲突。"
            "请清空「冻结」，或改用 .pt 权重文件后再提交。",
            param_key="freeze",
        )

    @staticmethod
    def _freeze_is_set(value: Any) -> bool:
        """冻结是否会实际冻住网络层。

        None、空字符串、字面 ``None`` / ``null``，以及 ``0``（``range(0)``，
        不冻结任何层）视为未冻结。空列表和正整数、层索引列表仍算已设置。

        Args:
            value: 当前冻结值。

        Returns:
            会冻结层时返回 True。
        """
        if value is None:
            return False
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0:
            return False
        if isinstance(value, str):
            return value.strip().lower() not in {"", "none", "null", "0", "0.0"}
        return True

    def _uses_slice_size(self) -> bool:
        """切片开启时，模型实际输入是切片尺寸。

        仅 detect / segment / semantic / yoloe 会把切片送进网络；
        此时尺寸校验应比对切片宽高，而不是整图 imgsz。
        """
        if not self._values.get("slice"):
            return False
        task = str(self._values.get("task", ""))
        return task in {"detect", "segment", "semantic", "yoloe"}

    def _check_imgsz_mismatch(self, result: ParamValidationResult) -> None:
        """检查输入尺寸与 .pt 模型训练尺寸是否一致，不一致则写入 warning。

        未切分时比对 ``imgsz_w`` / ``imgsz_h``。切分训练、验证、预测、导出时
        网络吃的是切片，改为比对 ``slice_w`` / ``slice_h``。
        """
        model_name = str(self._values.get("model", ""))
        pt_path = resolve_pt_path(model_name)
        if pt_path is None:
            return
        info = get_pt_model_info(pt_path)
        if info is None:
            return
        train_imgsz = info["imgsz"]
        # 分类无 stride 约束，直接与训练尺寸比较；检测等仍先按 stride 取整再比
        task = str(self._values.get("task", ""))
        if self._uses_slice_size():
            pairs = (("slice_w", "切片宽度"), ("slice_h", "切片高度"))
        else:
            pairs = (("imgsz_w", "图像宽度"), ("imgsz_h", "图像高度"))
        for key, label in pairs:
            current = self._values.get(key)
            if current is None:
                continue
            current_i = int(current)
            compare = (
                current_i if task == "classify"
                else round_to_stride(current_i, info["stride"])
            )
            if compare != train_imgsz:
                if self._uses_slice_size():
                    result.add_warning(
                        f"当前{label} ({compare}) 与模型训练尺寸 ({train_imgsz}) "
                        f"不一致。切片训练、验证、预测、导出时应以切片尺寸对齐模型尺寸，"
                        f"建议将切片宽高调整为 {train_imgsz}。"
                    )
                else:
                    result.add_warning(
                        f"当前{label} ({compare}) 与模型训练时的 "
                        f"图像尺寸 ({train_imgsz}) 不一致，建议使用训练时的 "
                        f"图像尺寸以获得最佳推理效果。"
                    )
                return

    # ── 参数变化事件处理 ──────────────────────────

    @staticmethod
    def _is_classify_task(task: str, model_name: str = "") -> bool:
        """分类任务不要求 imgsz 为 stride 倍数（ClassificationModel.stride=1）。"""
        if task == "classify":
            return True
        name = model_name.lower()
        return "cls" in name or "classify" in name

    def on_value_changed(self, key: str, new_value: Any, param_group: str, task: str) -> ParamUpdates:  # noqa: ARG002
        """统一处理所有参数值变化，返回受影响的参数更新。

        model ↔ imgsz_w / imgsz_h 互相校验：检测等任务图像宽高须为 stride 倍数；
        分类任务无此约束。
        """
        updates = super().on_value_changed(key, new_value, param_group, task)
        if key == "task":
            updates.refresh_items.add("model")
            updates.refresh_items.add("pretrained")
        elif key == "resume":
            # resume 切换时刷新 model 选项（只显示 checkpoint / 全部模型）
            updates.refresh_items.add("model")
            # 恢复训练与预训练迁移互斥：开启时强制关闭预训练并禁用编辑
            resume_on = bool(new_value)
            updates.set_editable["pretrained"] = not resume_on
            if resume_on and self._values.get("pretrained") is not False:
                self._values["pretrained"] = False
                updates.set_value["pretrained"] = False
            if resume_on and param_group == "train":
                self._apply_resume_default_model(updates, task)
        elif key == "pretrained":
            # resume 开启期间不允许改回预训练权重
            if self._values.get("resume") and new_value is not False:
                self._values["pretrained"] = False
                updates.set_value["pretrained"] = False
                updates.set_editable["pretrained"] = False
        elif key == "model":
            # model 变化时刷新 model_scale，并校验 imgsz_w / imgsz_h 是否兼容新模型 stride
            updates.refresh_items.add("model_scale")
            self._validate_imgsz_for_model(str(new_value), updates, task=task)
        elif key in ("imgsz_w", "imgsz_h"):
            # imgsz_w / imgsz_h 变化时校验是否能被当前模型 stride 整除
            self._validate_imgsz(key, new_value, updates, param_group, task)
        elif key in ("scale_min", "scale_max"):
            self._normalize_scale_range(key, new_value, updates)
        return updates

    def _normalize_scale_range(
        self, key: str, new_value: Any, updates: ParamUpdates,
    ) -> None:
        """保证 ``scale_min`` ≤ ``scale_max``，越界时交换并写回。

        Args:
            key: 刚变化的键（``scale_min`` / ``scale_max``）。
            new_value: 新值。
            updates: 累积 UI 更新。
        """
        try:
            lo = float(self._values.get("scale_min", 0.5))
            hi = float(self._values.get("scale_max", 1.5))
        except (TypeError, ValueError):
            LOGGER.warning(f"缩放范围无效 key={key} value={new_value!r}，已忽略")
            return
        if key == "scale_min":
            lo = float(new_value)
        else:
            hi = float(new_value)
        if lo <= hi:
            return
        self._values["scale_min"] = hi
        self._values["scale_max"] = lo
        updates.set_value["scale_min"] = hi
        updates.set_value["scale_max"] = lo
        LOGGER.warning(
            f"缩放上下限已交换 scale_min={hi} scale_max={lo}"
        )

    def _apply_resume_default_model(self, updates: ParamUpdates, task: str) -> None:
        """恢复训练开启时把模型默认设为 last.pt。

        当前实验权重里没有 last.pt 时保持原模型，由提交校验提示。

        Args:
            updates: 累积更新对象，写入 model / model_scale / imgsz。
            task: 当前任务类型。
        """
        items = self._resolve_model_items("train", task)
        if "last.pt" not in items:
            LOGGER.warning(
                f"恢复训练未找到 last.pt task={self._values.get('task', task)}，保持当前模型"
            )
            return
        if self._values.get("model") == "last.pt":
            return
        self._values["model"] = "last.pt"
        updates.set_value["model"] = "last.pt"
        updates.refresh_items.add("model_scale")
        self._validate_imgsz_for_model("last.pt", updates, task=task)

    def _validate_imgsz_for_model(
        self, model_name: str, updates: ParamUpdates, *, task: str = "",
    ) -> None:
        """校验 imgsz_w / imgsz_h 是否兼容模型 stride（必要时取整）。

        在 model 切换与参数面板初始同步时调用。
        分类任务跳过 stride 取整。尺寸与训练值不一致的警告由 ``validate`` 检查。

        Args:
            model_name: 模型文件名。
            updates: 累积更新对象，必要时写入 set_value。
            task: 当前任务类型。
        """
        pt_path = resolve_pt_path(model_name)
        train_imgsz: int | None = None
        if pt_path is not None:
            # .pt 模型：从 checkpoint 提取训练 imgsz 和 stride
            info = get_pt_model_info(pt_path)
            if info is not None:
                train_imgsz = info["imgsz"]
                stride = info["stride"]
            else:
                # checkpoint 加载失败 → 使用默认 stride
                stride = 32
        else:
            stride = get_model_stride(model_name)

        skip_stride = self._is_classify_task(task, model_name)
        for key in ("imgsz_w", "imgsz_h"):
            current_imgsz = self._values.get(key)
            if current_imgsz is None:
                # 未设置过图像尺寸 → 自动使用训练分辨率
                if train_imgsz is not None:
                    self._values[key] = train_imgsz
                    updates.set_value[key] = train_imgsz
                continue
            if skip_stride:
                continue
            # 将当前值取整到 stride 倍数
            adjusted = round_to_stride(current_imgsz, stride)
            if adjusted != current_imgsz:
                self._values[key] = adjusted
                updates.set_value[key] = adjusted

    def _validate_imgsz(
        self,
        key: str,
        new_value: Any,
        updates: ParamUpdates,
        param_group: str,
        task: str = "",
    ) -> None:
        """imgsz_w / imgsz_h 变化时校验是否能被当前模型 stride 整除。

        对于 .pt 模型，从 checkpoint 中读取 stride；
        对于 .yaml 模型，通过 YAML 解析推导 stride。
        分类任务无 stride 约束，不取整。
        train/val 时宽高必须相等：改一边同步另一边。
        尺寸与训练值不一致的警告由 ``validate`` 在确定时检查。

        Args:
            key: 发生变化的参数键（imgsz_w / imgsz_h）。
            new_value: 用户输入的新图像尺寸值。
            updates: 累积更新对象，必要时写入 set_value。
            param_group: 当前参数分组（train/val/predict/export）。
            task: 当前任务类型。
        """
        if new_value is None:
            # 输入被清空 → 回退为该参数默认值
            new_value = getattr(type(self), key).default
            self._values[key] = new_value
            updates.set_value[key] = new_value
        model_name = str(self._values.get("model", ""))
        if self._is_classify_task(task or str(self._values.get("task", "")), model_name):
            adjusted = new_value
        else:
            pt_path = resolve_pt_path(model_name)
            if pt_path is not None:
                info = get_pt_model_info(pt_path)
                stride = info["stride"] if info is not None else 32
            else:
                stride = get_model_stride(model_name)
            adjusted = round_to_stride(new_value, stride)
            if adjusted != new_value:
                self._values[key] = adjusted
                updates.set_value[key] = adjusted
        # train/val 要求方形输入：改一边时同步另一边
        if param_group in ("train", "val"):
            other_key = "imgsz_h" if key == "imgsz_w" else "imgsz_w"
            if self._values.get(other_key) != adjusted:
                self._values[other_key] = adjusted
                updates.set_value[other_key] = adjusted



# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    s = YOLOParamSchema()

    # ── 参数计数 ──
    all_params = s.all_paramDefs()
    print(f"Params (visible): {len(all_params)}")

    # ── level_params 自动聚合 ──
    lp = s.level_params
    print(f"Levels: {list(lp.keys())}")
    print(f"初学: {len(lp['初学'])}")
    print(f"熟练: {len(lp['熟练'])}")
    print(f"专业: {len(lp['专业'])}")

    # ── 验证累积关系 ──
    assert set(lp["初学"]).issubset(set(lp["熟练"])), "初学应为熟练的子集"
    assert set(lp["熟练"]).issubset(set(lp["专业"])), "熟练应为专业的子集"
    print("✓ 等级累积关系正确")

    # ── section_params 自动聚合 ──
    sp = s.section_params
    print(f"Sections: {list(sp.keys())}")
    for sec, keys in sp.items():
        print(f"  {sec}: {len(keys)} params")

    # ── get 静态选项 ──
    d = s.get("epochs")
    assert d is not None
    print(f"epochs: name={d.name}, default={d.default}, min_level={d.min_level}")

    # ── get 动态选项 ──
    d = s.get("task")
    assert d is not None
    print(f"task.items: {d.items}")

    # ── _values["task"] 不在当前项目 items 中时回退并级联 model ──
    s_cls = YOLOParamSchema()
    assert s_cls._values["task"] == "detect"
    s_cls.sync_dynamic_values("train", "classify")
    assert s_cls._values["task"] == "classify"
    d = s_cls.get("task", param_group="train", task="classify")
    assert d is not None
    assert d.items == ["classify"]
    assert d.current_value == "classify"
    cls_models = _collect_train_models().get("classify", [])
    if cls_models:
        assert s_cls._values["model"] in cls_models
    print(f"✓ classify 回退: task={s_cls._values['task']} model={s_cls._values['model']}")

    # ── get() 只读，默认 task=detect 不得改写 classify 的 _values ──
    s_ro = YOLOParamSchema()
    s_ro.set_value("task", "classify")
    s_ro.set_value("model", "yolo11-cls-resnet18.yaml")
    s_ro.get("task")  # 默认 task="detect"
    assert s_ro._values["task"] == "classify"
    assert s_ro._values["model"] == "yolo11-cls-resnet18.yaml"
    print("✓ get() 只读，不误回退")

    d = s.get("model", param_group="train", task="detect")
    assert d is not None
    print(f"model.items (train/detect): {d.items[:3]}... ({len(d.items)} total)")

    d = s.get("nonexistent")
    print(f"nonexistent: {d}")
    assert d is None

    # ── freeze 默认 None，reset 后仍为 None ──
    s_fz = YOLOParamSchema()
    assert s_fz._values["freeze"] is None
    s_fz.set_value("freeze", 10)
    assert s_fz._values["freeze"] == 10
    s_fz.reset_values()
    assert s_fz._values["freeze"] is None
    print("✓ freeze 重置为 None")

    # ── yaml 模型与 freeze 互斥 ──
    s_yaml_fz = YOLOParamSchema()
    s_yaml_fz.set_value("model", "yolo26.yaml")
    s_yaml_fz.set_value("freeze", 10)
    bad_fz = s_yaml_fz.validate("train", "detect")
    assert bad_fz.errors and "冻结" in bad_fz.errors[0]
    assert bad_fz.error_params.get("freeze")
    s_yaml_fz.set_value("freeze", None)
    assert not any("冻结" in e for e in s_yaml_fz.validate("train", "detect").errors)
    s_yaml_fz.set_value("freeze", "")
    assert not any("冻结" in e for e in s_yaml_fz.validate("train", "detect").errors)
    s_yaml_fz.set_value("model", "yolo26n.pt")
    s_yaml_fz.set_value("freeze", [0, 1])
    assert not any("冻结" in e for e in s_yaml_fz.validate("train", "detect").errors)
    s_yaml_fz.set_value("model", "custom.yml")
    s_yaml_fz.set_value("freeze", 0)
    assert not any("冻结" in e for e in s_yaml_fz.validate("train", "detect").errors)
    s_yaml_fz.set_value("freeze", "0")
    assert not any("冻结" in e for e in s_yaml_fz.validate("train", "detect").errors)
    s_yaml_fz.set_value("freeze", 1)
    assert any("冻结" in e for e in s_yaml_fz.validate("train", "detect").errors)
    assert not any("冻结" in e for e in s_yaml_fz.validate("val", "detect").errors)
    print("✓ yaml 模型与 freeze 互斥")

    # ── 实验 .pt 写入 model / pretrained 选项 ──
    assert _unique_extend(["a.pt", "b.pt"], ["b.pt", "c.pt"]) == ["a.pt", "b.pt", "c.pt"]
    assert _unique_extend([False], [False, "a.pt"]) == [False, "a.pt"]
    _orig_exp = list_experiment_weights
    try:
        # 本模块全局名在方法体内按名查找，替换后即可注入实验权重
        globals()["list_experiment_weights"] = lambda task="": ["best.pt", "last.pt"]
        s_exp = YOLOParamSchema()
        model_items = s_exp._resolve_model_items("train", "detect")
        assert "best.pt" in model_items and "last.pt" in model_items
        pre_items = s_exp._resolve_pretrained_items("detect")
        assert pre_items[0] is False
        assert "best.pt" in pre_items and "last.pt" in pre_items
        yoloe_pre = s_exp._resolve_pretrained_items("yoloe")
        assert yoloe_pre[0] is False
        assert "best.pt" in yoloe_pre
        print("✓ 实验 .pt 已写入 model / pretrained 选项")
    finally:
        globals()["list_experiment_weights"] = _orig_exp

    # ── on_value_changed ──
    u = s.on_value_changed("task", "segment", "train", "detect")
    assert "model" in u.refresh_items
    assert "pretrained" in u.refresh_items
    print(f"task->segment: refresh={u.refresh_items}")

    s.set_value("pretrained", "yolo11n.pt")
    u = s.on_value_changed("resume", True, "train", "detect")
    assert u.set_editable.get("pretrained") is False
    assert u.set_value.get("pretrained") is False
    assert s._values["pretrained"] is False
    print(f"resume->True: editable={u.set_editable} pretrained={s._values['pretrained']}")

    _orig_ckpt = list_experiment_checkpoints
    try:
        globals()["list_experiment_checkpoints"] = lambda task="": ["best.pt", "last.pt"]
        s_resume = YOLOParamSchema()
        s_resume.set_value("model", "yolo26.yaml")
        u = s_resume.on_value_changed("resume", True, "train", "detect")
        assert s_resume._resolve_model_items("train", "detect")[0] == "last.pt"
        assert s_resume._values["model"] == "last.pt"
        assert u.set_value.get("model") == "last.pt"
        print("✓ 恢复训练默认模型为 last.pt")
    finally:
        globals()["list_experiment_checkpoints"] = _orig_ckpt

    _orig_resolve = resolve_pt_path
    _orig_info = get_pt_model_info
    try:
        globals()["resolve_pt_path"] = (
            lambda name: "fake.pt" if str(name).endswith(".pt") else None
        )
        globals()["get_pt_model_info"] = lambda path: {"imgsz": 256, "stride": 32}
        s_slice = YOLOParamSchema()
        s_slice.set_value("model", "best.pt")
        s_slice.set_value("task", "detect")
        s_slice.set_value("slice", True)
        s_slice.set_value("slice_w", 256)
        s_slice.set_value("slice_h", 256)
        s_slice.set_value("imgsz_w", 640)
        s_slice.set_value("imgsz_h", 640)
        for group in ("train", "val", "predict", "export"):
            matched = s_slice.validate(group, "detect")
            assert not matched.warnings, f"{group} 切片尺寸已对齐却出现警告: {matched.warnings}"
        s_slice.set_value("slice_w", 512)
        mismatched = s_slice.validate("val", "detect")
        assert mismatched.warnings and "切片宽度" in mismatched.warnings[0]
        s_slice.set_value("slice", False)
        s_slice.set_value("imgsz_w", 640)
        s_slice.set_value("imgsz_h", 640)
        plain = s_slice.validate("predict", "detect")
        assert plain.warnings and "图像宽度" in plain.warnings[0]
        print("✓ 切片开启时按切片尺寸与模型尺寸比对")
    finally:
        globals()["resolve_pt_path"] = _orig_resolve
        globals()["get_pt_model_info"] = _orig_info
    u = s.on_value_changed("resume", False, "train", "detect")
    assert u.set_editable.get("pretrained") is True
    assert "pretrained" not in u.set_value
    print(f"resume->False: editable={u.set_editable}")

    # ── get_values ──
    vals = s.get_values()
    assert vals["epochs"] == 100
    assert vals["task"] == "segment"
    print(f"get_values: epochs={vals['epochs']}, task={vals['task']}")

    # ── 实例隔离（初始化时 _values 已预填充默认值）──
    s2 = YOLOParamSchema()
    assert s2._values["epochs"] == 100  # 默认值已加载
    s2.on_value_changed("device", "CPU", "train", "detect")
    assert s2._values["device"] == "CPU"
    assert s._values.get("device") == "CUDA:0"  # s 不受影响
    print("✓ 多实例隔离")

    # ── hidden 参数不出现在聚合中 ──
    all_keys = set(all_params.keys())
    assert "show" not in all_keys, "show 应为 hidden"
    assert "save_txt" not in all_keys, "save_txt 应为 hidden"
    print("✓ hidden 参数已排除")

    print("\n✓ YOLOParamSchema 自检全部通过!")
