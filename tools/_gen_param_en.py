"""生成参数名/分组/说明的英文映射，写入 tools/_param_en.py。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tools/_param_en.py"

NAME_EN: dict[str, str] = {
    "BGR图像概率": "BGR Prob",
    "CutMix 概率": "CutMix Prob",
    "NMS无视种类": "NMS Agnostic",
    "NMS模式": "NMS Mode",
    "RLE 损失增益(pose)": "RLE Loss (pose)",
    "dnn推理": "DNN",
    "上下翻转概率": "Flip UD",
    "任务": "Task",
    "优化器": "Optimizer",
    "使用种类": "Classes",
    "保存": "Save",
    "保存为JSON文件": "Save JSON",
    "保存周期": "Save Period",
    "保存每帧": "Save Frames",
    "保存目标裁图": "Save Crop",
    "保存结果文本": "Save TXT",
    "保存结果曲线": "Save Plots",
    "保存置信度": "Save Conf",
    "关键点位置损失增益": "Pose Loss",
    "关键点可见性损失增益": "Kobj Loss",
    "冻结": "Freeze",
    "分类自动增强": "AutoAugment",
    "切分": "Slice",
    "切片置信度": "Slice Conf",
    "切窗宽度": "Slice W",
    "切窗重叠": "Slice Overlap",
    "切窗高度": "Slice H",
    "初始学习率": "LR0",
    "动量": "Momentum",
    "单一种类": "Single Class",
    "原生切窗": "Native Slice",
    "可视化": "Plots",
    "合并度量": "Merge Metric",
    "合并阈值": "Merge Thresh",
    "图像叠加概率": "MixUp",
    "图像宽度": "Width",
    "图像拼接概率": "Mosaic",
    "图像高度": "Height",
    "增强": "Augment",
    "复制黏贴概率": "Copy-Paste",
    "复制黏贴模式": "Copy-Paste Mode",
    "多尺度缩放": "Multi-scale",
    "学习周期": "Epochs",
    "学习率余弦化": "Cos LR",
    "导出文件名": "Export Name",
    "导出格式": "Format",
    "小图宽度": "Tile W",
    "小图高度": "Tile H",
    "左右翻转概率": "Flip LR",
    "恢复训练": "Resume",
    "批大小": "Batch",
    "指定层输出": "Embed",
    "推理分析": "Profile",
    "掩膜下采样(seg)": "Mask Ratio",
    "掩膜叠加(seg)": "Overlap Mask",
    "数据增强关闭周期数": "Close Mosaic",
    "数据集使用比例": "Fraction",
    "旋转框角度损失(obb)": "OBB Angle Loss",
    "早停周期数": "Patience",
    "显示": "Show",
    "显示信息标签": "Show Labels",
    "显示目标框": "Show Boxes",
    "显示置信度": "Show Conf",
    "最大检测数量": "Max Det",
    "最终学习率": "LRF",
    "权重衰减": "Weight Decay",
    "标准批数量": "NBS",
    "模型": "Model",
    "模型副本导出路径": "Export Path",
    "模型尺寸": "Model Size",
    "模型编译": "Compile",
    "流缓冲": "Stream Buffer",
    "深度 SILog 损失(depth)": "SILog Loss",
    "深度 SILog 方差焦点(depth)": "SILog Focus",
    "深度梯度损失(depth)": "Depth Grad Loss",
    "知识蒸馏模型": "Teacher",
    "确定性": "Deterministic",
    "种类损失增益": "Cls Loss",
    "类别映射微调": "Class Map FT",
    "类别权重幂次": "Cls Weight Power",
    "线宽": "Line Width",
    "缓存": "Cache",
    "缩放上限": "Scale Max",
    "缩放下限": "Scale Min",
    "置信度": "Conf",
    "背景样本比例": "BG Ratio",
    "自动混合精度": "AMP",
    "自定义配置": "Custom CFG",
    "蒸馏损失权重": "Distill Weight",
    "视频帧间隔": "Vid Stride",
    "训练时间（h）": "Time (h)",
    "详细输出": "Verbose",
    "追踪器配置": "Tracker",
    "重叠宽度": "Overlap W",
    "重叠高度": "Overlap H",
    "量化精度": "Int8",
    "长边适应": "Letterbox",
    "随机失活(cls)": "Dropout",
    "随机平移比例": "Translate",
    "随机擦除概率": "Erasing",
    "随机斜切角度": "Shear",
    "随机旋转角度": "Degrees",
    "随机种子": "Seed",
    "随机色相": "HSV-H",
    "随机色调": "HSV-V",
    "随机透视变换": "Perspective",
    "随机饱和度": "HSV-S",
    "预测框Iou损失增益": "Box IoU Gain",
    "预测框dfl损失增益": "DFL Gain",
    "预测源": "Source",
    "预热bias学习率": "Warmup Bias LR",
    "预热动量": "Warmup Momentum",
    "预热周期": "Warmup Epochs",
    "预训练": "Pretrained",
    "驱动": "Device",
    "验证": "Val",
    "验证集名称": "Split",
    "高精度掩膜": "Retina Masks",
}

SECTION_EN: dict[str, str] = {
    "任务与模型": "Task & Model",
    "切分参数": "Slicing",
    "可视化": "Visualization",
    "基础参数": "Basic",
    "导出配置": "Export",
    "数据增强": "Augmentation",
    "超参数": "Hyperparameters",
    "预测配置": "Predict",
    "验证配置": "Validation",
}

DESC_EN: dict[str, str] = {
    "CutMix 数据增强概率，将两张图像按随机区域裁剪并拼接":
        "CutMix probability: crop and paste regions between two images",
    "HSV明度增强强度，随机调整图像明度值":
        "HSV value (brightness) augmentation strength",
    "HSV色相增强强度，随机调整图像色相值":
        "HSV hue augmentation strength",
    "HSV饱和度增强强度，随机调整图像饱和度值":
        "HSV saturation augmentation strength",
    "MixUp数据增强概率，将两张图像按权重叠加，权重随机":
        "MixUp probability: blend two images with a random weight",
    "OpenCV DNN后端推理开关，用于ONNX模型推理":
        "Use OpenCV DNN backend for ONNX inference",
    "RGB转BGR概率，随机将RGB图像转换为BGR格式":
        "Probability of converting RGB images to BGR",
    "segment / semantic / obb 的 copy-paste 策略：flip 或 mixup":
        "Copy-paste mode for segment/semantic/obb: flip or mixup",
    "仅 DeepX：提高编译器优化等级（编译更慢，推理更快）":
        "DeepX only: higher compiler optimization (slower build, faster infer)",
    "仅 TensorRT engine：工作空间大小（GiB）；None 使用默认":
        "TensorRT only: workspace size in GiB; None uses default",
    "优化器类型选择，不同优化器适用于不同训练场景":
        "Optimizer type for different training scenarios",
    "余弦退火学习率调度，训练初期学习率高，后期逐渐降低以精细调优":
        "Cosine LR schedule: high early, decay later for fine-tuning",
    "使用相同的随机种子，确保可再现性，随机种子固定随机器的初始状态，可获取相同的随机序列":
        "Random seed for reproducibility",
    "关键点 RLE 损失增益系数，只用于姿态估计任务":
        "Keypoint RLE loss gain (pose only)",
    "关键点位置损失增益系数，控制关键点位置损失在总损失中的权重；通过计算真实点和预测点的距离和真实点外接矩形的面积的公式获取关键点的位置损失":
        "Keypoint position loss gain (pose)",
    "关键点可见性损失增益系数，控制关键点可见性损失在总损失中的权重":
        "Keypoint visibility loss gain (pose)",
    "分割任务掩膜下采样比例，用于控制掩膜分辨率":
        "Segmentation mask downsample ratio",
    "分割任务掩膜叠加开关，将每个样本的所有掩膜叠加到单个图像中":
        "Overlap masks into one image per sample (segment)",
    "分类损失增益系数，控制分类损失在总损失中的权重":
        "Classification loss gain",
    "切片后每个小图像的宽度（像素）":
        "Tile width after slicing (pixels)",
    "切片后每个小图像的高度（像素）":
        "Tile height after slicing (pixels)",
    "初始学习率，表示训练开始的初始速率，例如SGD优化器初始学习率0.01，Adam优化器初始学习率0.001":
        "Initial learning rate (e.g. SGD 0.01, Adam 0.001)",
    "动态形状：torchscript / onnx / openvino / engine / coreml / mnn，支持可变输入尺寸":
        "Dynamic shapes for supported export formats",
    "单类别模式开关，将所有类别视为同一类别进行训练":
        "Treat all classes as one during training",
    "原生切窗的窗口宽度（源图像素）；仅「原生切窗」开启时生效":
        "Native slice window width (source pixels)",
    "原生切窗的窗口高度（源图像素）；仅「原生切窗」开启时生效":
        "Native slice window height (source pixels)",
    "只适用于分类任务的自动增强策略，自动随机选取多项增强方式对图像进行增强，有 randaugment、augmix、autoaugment 可选；启用时 hsv_h/hsv_s/hsv_v 不生效":
        "Classification-only auto augment (randaugment, augmix, or autoaugment). HSV settings are ignored while it is on.",
    "图像上下翻转概率，随机对图像进行上下翻转":
        "Probability of vertical flip",
    "图像左右翻转概率，随机对图像进行左右翻转":
        "Probability of horizontal flip",
    "图像随机平移比例，沿水平和垂直方向随机平移图像，平移范围[0.5-t, 0.5+t]":
        "Random translate fraction",
    "图像随机斜切角度，对图像进行斜切变换增强，斜切范围[-180, 180]":
        "Random shear angle",
    "图像随机旋转角度范围，增强模型对旋转的鲁棒性，旋转范围[-180,180]":
        "Random rotation degrees",
    "图像随机透视变换强度，增加透视变换数据增强，透射范围[0, 0.001]":
        "Random perspective strength",
    "在损失函数上添加L2正则化项（loss+(wd*||w||^2)/2，其中wd为weight_decay）。当weight_decay接近于0时，前向传播将近似于0；反向传播时，将会对参数进行一个权重衰减（1-ŋ*wd）*w - ŋ*(dloss/dw)，这可以抑制较大的权重，防止过拟合，且慢慢减小权重，使其保持在一个较小的范围内":
        "Adds an L2 term to the loss: loss + (wd * ||w||^2) / 2, where wd is weight_decay. Near zero, this term vanishes. Backprop applies (1 - lr * wd) * w - lr * (dloss/dw), which shrinks large weights and helps prevent overfitting.",
    "在预测图像每个目标的信息标签上添加置信度-id name conf":
        "Show confidence on prediction labels",
    "在预测图像的每个目标上显示id name的标签":
        "Show class id/name labels on predictions",
    "基于momentum的梯度下降算法。在梯度更新时，使用指数加权平均法对之前更新的梯度向量进行计算，获取新的平均梯度更新方向，可消除梯度摆动，加速收敛；为0时，将退化为没有momentum的梯度下降，收敛速度大幅度下降；为1时，表示完全没有摩擦，将是无效的训练；0.9是比较合适的值，因为0.9的60次方约等于0.001，相当于仅考虑最近60次迭代产生的梯度值":
        "SGD momentum (typically 0.9)",
    "多尺度缩放范围（图像尺寸的分数），0 表示禁用，如 0.5 表示 [0.5*imgsz, 1.5*imgsz]":
        "Multi-scale range as fraction of image size; 0 disables",
    "如果为True，将输出box和输出mask图像都填充缩放至输入图像大小，在裁剪mask在box内；如果为False，输出掩膜时，将输出box同比适应至输出mask图像大小，再裁剪mask在box内，然后缩放mask和box至输入图像大小":
        "High-quality (retina) masks vs faster mask path",
    "学习率预热轮数，训练初期逐步增加学习率以稳定训练，可以为小数，表示预热训练总batch数的百分比":
        "Warmup epochs (fraction of batches allowed)",
    "实时显示开关，在支持的环境中实时显示预测结果":
        "Show live predictions when supported",
    "对分类网络层进行随机失活的概率，未失活的则会除以1-dropout，减少过拟合，只用于分类任务":
        "Dropout probability for classification",
    "对支持的 ONNX 系导出简化中间 ONNX 图":
        "Simplify ONNX graph for supported exporters",
    "导出产物的文件名，不含扩展名（扩展名由导出格式决定）；留空时沿用所选权重的文件名。导出产物统一保存到当前实验的 weights 目录，与所选权重所在的目录无关":
        "Export filename without extension; empty keeps the weight name. The file is always saved in this experiment's weights folder.",
    "导出完成后，用导出模型直接替换此模型文件。必须选择一个已经存在的模型；文件不存在时会报错并停止导出。留空则不替换":
        "After export, replace this existing model file. A missing file stops the export. Leave empty to skip replacement.",
    "将检测结果的置信度分数保存到输出文本文件中":
        "Save confidence scores into output text files",
    "帧保存开关，保存预测过程中的每一帧图像":
        "Save every frame during prediction",
    "批处理大小，每次迭代处理的样本数量，影响训练速度和模型性能":
        "Batch size per iteration",
    "推理性能分析开关，用于分析模型推理速度（ONNX/TensorRT）":
        "Profile inference speed (ONNX/TensorRT)",
    "支持的 ONNX 系导出：中间 ONNX opset 版本；None 使用 ultralytics 默认":
        "ONNX opset version; None uses Ultralytics default",
    "数据增强预测开关，对输入图像进行增强后再预测以提高精度":
        "Augment inputs during prediction",
    "文本结果保存开关，将预测结果保存为文本文件":
        "Save prediction results as text",
    "旋转框角度损失增益系数，只用于旋转目标检测任务":
        "OBB angle loss gain",
    "早停机制的容忍周期数，若连续指定轮数验证指标无提升则提前终止训练":
        "Early-stop patience in epochs",
    "是否保存训练检查点和推理结果":
        "Save checkpoints and inference results",
    "是否对大图做在线切片（detect/segment/semantic/yoloe）；export 写入 ONNX metadata":
        "Online slicing for large images; export writes ONNX metadata",
    "是否缓存数据集，加速训练（True=内存，ram/disk=指定方式）":
        "Cache dataset in memory or on disk",
    "是否输出详细训练日志信息":
        "Verbose training logs",
    "最后多少轮关闭 Mosaic 等检测系数据增强":
        "Disable mosaic (and related) for the last N epochs",
    "最大训练时长（小时），达到设定时间后训练将自动停止，优先级高于epochs":
        "Max training hours; stops before epochs if reached",
    "最终学习率比例，决定学习率衰减的最终值(lr0 * lrf)":
        "Final LR factor (lr0 * lrf)",
    "检测/实例分割 Greedy-NMM 匹配阈值。语义分割忽略此参数":
        "Greedy-NMM merge threshold (ignored for semantic)",
    "检测/实例分割 Greedy-NMM 度量（IOS/IOU）。语义分割忽略此参数":
        "Greedy-NMM metric IOS/IOU (ignored for semantic)",
    "检测/实例分割：切片后处理低阈值，合并后再按 conf 过滤。语义分割忽略此参数":
        "Post-slice low confidence before merge (ignored for semantic)",
    "检测框显示开关，控制是否显示目标边界框":
        "Show detection boxes",
    "检测框线宽；None 表示随图像尺寸自动缩放":
        "Box line width; None scales with image size",
    "模型保存间隔（epoch），每隔指定轮数保存一次模型，-1表示禁用定期保存":
        "Checkpoint every N epochs; -1 disables",
    "模型文件路径，支持预训练权重(.pt)或模型结构定义(.yaml)文件":
        "Model path (.pt weights or .yaml architecture)",
    "模型输入图像宽度；检测等任务须为模型 stride 倍数，分类无此约束；train/val 时与高度保持一致，predict/export 与高度组合使用":
        "Input width; detect tasks need stride multiple",
    "模型输入图像高度；检测等任务须为模型 stride 倍数，分类无此约束；train/val 时与宽度保持一致，predict/export 与宽度组合使用":
        "Input height; detect tasks need stride multiple",
    "每张图像最大检测目标数量限制":
        "Max detections per image",
    "流缓冲开关，对网络流和摄像头流进行缓冲以避免卡顿":
        "Buffer network/camera streams",
    "深度 SILog 方差焦点：1.0=尺度不变，0.0=log-RMSE":
        "Depth SILog focus: 1.0 scale-invariant, 0.0 log-RMSE",
    "深度估计 SILog（对数）损失增益":
        "Depth SILog loss gain",
    "深度估计梯度损失增益":
        "Depth gradient loss gain",
    "目标裁剪保存开关，将检测到的目标从原图中裁剪并保存":
        "Save cropped detections",
    "目标追踪器配置：botsort / bytetrack / ocsort / deepocsort / fasttrack / tracktrack":
        "Tracker config name",
    "相邻切片垂直重叠比例，须 < 1（=1 会导致死循环）":
        "Vertical slice overlap ratio (< 1)",
    "相邻切片水平重叠比例，须 < 1（=1 会导致死循环）":
        "Horizontal slice overlap ratio (< 1)",
    "相邻切窗共享的比例：0 表示不重叠，越接近 1 重叠越多（须 < 1）":
        "Shared overlap between windows (< 1)",
    "知识蒸馏损失权重，控制蒸馏损失在总损失中的比重":
        "Knowledge-distillation loss weight",
    "知识蒸馏教师模型路径，用于训练时指导学生模型学习":
        "Teacher model path for distillation",
    "确保在相同数据集和算法参数的情况下，得到同样的模型结果":
        "Deterministic training for reproducible results",
    "类别无关的NMS开关，不区分类别进行非极大值抑制":
        "Class-agnostic NMS",
    "类别过滤设置，仅输出指定类别的预测结果":
        "Filter predictions to selected classes",
    "网络层冻结设置，可冻结前n层或指定索引列表的层以进行微调":
        "Freeze first N layers or listed indices",
    "自定义 YAML 配置文件路径，用于覆盖默认参数值":
        "Custom YAML path overriding defaults",
    "要评估的数据集划分：val / test / train，须在数据配置中存在":
        "Dataset split to evaluate: val/test/train",
    "视频源处理帧间隔，跳过指定数量的帧以提高处理速度":
        "Video frame stride to skip frames",
    "训练任务类型，包括目标检测、实例分割、图像分类、姿态估计等":
        "Training task type",
    "训练总轮数，每个epoch表示模型遍历完整个训练数据集一次":
        "Total training epochs",
    "训练时对无标签空切片按此比例抽样；验证剔除全部空切片，仅保留有标签切片":
        "Sample empty slices in train; drop empty slices in val",
    "训练时是否对图像缩放使用长边适应缩放算法，保持图像长宽比例，长边适应img_size和stride，短边适应stride并少量填充":
        "Letterbox resize keeping aspect ratio",
    "训练曲线保存开关，保存损失、精度等指标的变化曲线图":
        "Save training metric plots",
    "跨数据集微调时，按类别名称匹配自动重新映射预训练模型的分类头":
        "Remap class head by name when fine-tuning across datasets",
    "边界框IOU损失增益系数，控制边界框损失在总损失中的权重（也用于分割掩膜损失）":
        "Box IoU loss gain (also used for masks)",
    "运行驱动，可选CUDA:0或CPU，使用多GPU训练时也可自定义0,1,2,3..":
        "Device: CUDA:0, CPU, or multi-GPU 0,1,2,3",
    "选择适合的模型尺寸以平衡精度和速度":
        "Model size balancing accuracy and speed",
    "随机擦除增强概率，随机遮挡图像部分区域（仅分类任务）":
        "Random erasing probability (classify only)",
    "预测数据源，从数据集中选择要预测的图像子集：train=训练集、val=验证集、not_train=非训练集、all=全部数据（train+val+not_train）":
        "Predict source: train/val/not_train/all",
    "预测时不直接输出结果，而是返回一个指定网络层输出的迭代器，每一次输出都是某层的平均池化图像（特征向量）":
        "Return embeddings from a chosen layer instead of detections",
    "预测时保存类别激活热图；验证时可视化 TP/FP/FN 混淆情况":
        "Save class activation maps / confusion visuals",
    "预热初始偏置学习率，在预热阶段逐步变化至lr0":
        "Warmup bias learning rate",
    "预热初始动量，在预热阶段逐步调整动量值从warmup_momentum逐渐增加至momentum":
        "Warmup starting momentum",
    "马赛克数据增强概率，将四张图像拼接成一张进行训练":
        "Mosaic probability (4-image collage)",
    "验证开关，是否在训练过程中使用验证集评估模型性能，如果为False，则跳过验证阶段，只在最后一个epoch进行验证":
        "Validate during training; if False, only on last epoch",
    "从所选 .pt 训练节点恢复（须含 epoch 与 optimizer 状态）。开启后默认选用 last.pt。将沿用上次训练参数；除 imgsz_w/imgsz_h、batch、device、close_mosaic 外，本次修改的其它参数可能无效。不满足条件时仅提醒用户；建议选用含完整训练状态的 last.pt。":
        "Resume from a .pt that contains epoch and optimizer state. Defaults to last.pt and reuses the previous run. Besides image size, batch, device, and close_mosaic, other edits may be ignored. A warning is shown if the checkpoint is incomplete.",
    "保存 COCO JSON（detect/segment/pose）、计算检测尺度指标，或语义分割时保存 PNG 掩膜":
        "Save COCO JSON (detect/segment/pose) and scale metrics, or PNG masks for semantic segmentation.",
    "启用 torch.compile()（backend='inductor'）：True 等同 default；False 关闭；或指定 default / reduce-overhead / max-autotune-no-cudagraphs":
        "Enable torch.compile (inductor). True uses default mode; False turns it off; or pick default / reduce-overhead / max-autotune-no-cudagraphs.",
    "名义批量大小；优化器每 round(nbs/batch) 个 batch 更新一次 （梯度累积）。例如 batch=8、nbs=16 → 每 2 个 batch 更新一次":
        "Nominal batch size. The optimizer steps every round(nbs/batch) batches (gradient accumulation). Example: batch=8 and nbs=16 updates every 2 batches.",
    "导出目标格式，如 torchscript / onnx / openvino / engine / coreml / coreai / saved_model / pb / edgetpu / litert / paddle / mnn / ncnn / imx / rknn / executorch / axelera / deepx / qnn / hailo / ascend / xilinx / stedgeai":
        "Export format, such as torchscript, onnx, openvino, engine, coreml, or another supported backend.",
    "随机缩放下限。检测等任务为仿射绝对倍率（与上限组成 (min, max)）；分类任务表示 RandomResizedCrop 裁剪面积下限":
        "Random scale lower bound. Detection uses an absolute affine factor with the upper bound. Classification is the RandomResizedCrop area lower bound.",
    "随机缩放上限。检测等任务为仿射绝对倍率；须 ≥ 缩放下限。分类几何若已换 letterbox 则主要影响兼容路径":
        "Random scale upper bound (absolute affine factor for detection). Must be at least the lower bound. With classification letterbox, this mainly affects the compatibility path.",
    "框距离损失增益：reg_max>1 时为 DFL；无 DFL 的 YOLO26 上为 L1":
        "Box distance loss gain: DFL when reg_max > 1; L1 on YOLO26 models without DFL.",
    "数据集使用比例或数量：1=全部；0~1 为比例；大于 1 的整数为样本数；也可传列表分别控制各 split（test 为 0 表示不用）":
        "Dataset fraction or count: 1 uses all; 0–1 is a fraction; an integer above 1 is a sample count. A list can set each split (0 skips test).",
    "None：推理后做外部 NMS（默认）。False：模型支持时使用端到端 NMS-free 检测头。True：导出时把 NMS 写入模型":
        "None: external NMS after inference (default). False: end-to-end NMS-free head when supported. True: bake NMS into the exported model.",
    "NMS 的 IoU 阈值；留空时验证默认 0.7，预测/导出默认 0.5":
        "NMS IoU threshold. Empty uses 0.7 for validation and 0.5 for predict/export.",
    "ultralytics 原生大图切窗：开启后按「切窗宽度 / 高度」把原图分成重叠窗口，逐窗推理或训练后再合并。与自定义「切分」互斥，开启切分时会忽略本参数":
        "Ultralytics native tiling: split the image into overlapping windows, then merge. Mutually exclusive with custom Slice; Slice ignores this.",
    "精度设置（替代已弃用的 half/int8）：predict/val 的 16/fp16 或 32/fp32/None 控制 pt/torchscript 计算（CPU 上为 FP32）；导出另支持 8/int8 与 w8a8|w16a16|w8a16|w8a32；训练时 8/int8 用于量化感知训练（QAT）":
        "Precision (replaces deprecated half/int8). Predict/val: 16/fp16 or 32/fp32/None for pt/torchscript (CPU stays FP32). Export also accepts 8/int8 and w8a8, w16a16, w8a16, w8a32. During training, 8/int8 enables QAT.",
    "置信度阈值；留空时验证默认 0.001（obb 为 0.01），预测默认 0.25。YOLOv8 以上也表示分类分数":
        "Confidence threshold. Empty uses 0.001 for validation (0.01 for OBB) and 0.25 for predict. On YOLOv8 and later this is also the class score.",
    "类别不平衡时的类别权重幂次：0.0=关闭；1.0=完整逆频率加权（标准逆频率，权重与样本数成反比）；0 < cls_pw < 1 为平方根级别的温和加权，通常比 1.0 更稳，不容易因极稀有类产生爆炸性梯度":
        "Class-imbalance weight power: 0 disables it; 1 is full inverse-frequency weighting; values between 0 and 1 are milder and usually more stable.",
    "预训练权重：可从内置 weights 目录选择同任务的预训练模型，或浏览自定义 .pt 文件。权重按形状与类别名迁移到当前网络，类别数不同时不会直接覆盖分类头。":
        "Pretrained weights from built-in weights or a custom .pt. Loaded by shape and class name; a different class count does not overwrite the classification head.",
    "训练精度：True/'fp16' 启用 AMP（默认半精度）；'bf16' 使用 bfloat16；False/'fp32' 关闭。验证在 AMP 开启时仍用 FP16":
        "Precision: True or fp16 enables AMP; bf16 uses bfloat16; False or fp32 disables it. Validation stays FP16 when AMP is on.",
    "NHWC 内存布局更贴合 GPU Tensor Core 的访存特性，卷积计算时缓存命中率更高，**在支持的 NVIDIA 显卡上训练速度会变快**，一般能拿到 5%~15% 提速，默认None，自动最优":
        "NHWC layout fits GPU Tensor Cores and usually speeds training by 5%–15% on supported NVIDIA GPUs. None picks the best option automatically.",
    "segment / semantic / obb：按比例对可复制目标做 copy-paste；flip 模式下左右翻转后粘贴到对侧":
        "For segment, semantic, and OBB: copy-paste a fraction of objects. In flip mode, paste the horizontally flipped object on the other side.",
}


def main() -> None:
    lines = [
        '"""参数名/分组/说明英文字典（供 build_i18n 合并）。"""',
        "from __future__ import annotations",
        "",
        "PARAM_NAME_EN = {",
    ]
    for k, v in sorted(NAME_EN.items()):
        lines.append(f"    {k!r}: {v!r},")
    lines.append("}")
    lines.append("")
    lines.append("PARAM_SECTION_EN = {")
    for k, v in sorted(SECTION_EN.items()):
        lines.append(f"    {k!r}: {v!r},")
    lines.append("}")
    lines.append("")
    lines.append("PARAM_DESC_EN = {")
    for k, v in sorted(DESC_EN.items()):
        lines.append(f"    {k!r}: {v!r},")
    lines.append("}")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"wrote {OUT} names={len(NAME_EN)} "
        f"sections={len(SECTION_EN)} descs={len(DESC_EN)}"
    )


if __name__ == "__main__":
    main()
