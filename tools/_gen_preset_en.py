"""生成预设菜单英文字典，并写出 lupdate 字面量目录。

内置预设的名称与说明以 JSON 中文为源。自定义预设由用户命名，不在此登记。
与任务名、参数名撞车的条目必须沿用已有英文，避免覆盖其它界面。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tools" / "_preset_en.py"
CATALOG = (
    ROOT / "openly" / "modules" / "training" / "contracts" / "preset_i18n_strings.py"
)
PRESETS_DIR = ROOT / "resources" / "cfg" / "yolo"

# 源中文 → 英文。菜单分类与内置预设的名称、说明。
PRESET_EN: dict[str, str] = {
    # ── 菜单分类（与参数分组已有译文一致）──
    "综合": "Hybrid",
    "功能": "Functional",
    "收敛速度": "Speed",
    "数据增强": "Augmentation",
    "自定义": "Custom",
    # ── 名称 ──
    "CPU 训练": "CPU",
    "YOLOE 开放词汇": "yoloe",
    "实例分割": "segment",
    "实例粘贴": "Copy-Paste",
    "低显存 / 笔记本": "Low VRAM",
    "关闭增强": "No Augment",
    "分类任务": "classify",
    "分割高精度": "Segment HQ",
    "可复现 / 对标论文": "Reproducible",
    "固定朝向": "Fixed Orientation",
    "均衡（推荐）": "Balanced",
    "多尺度抖动": "Multi-scale",
    "姿态估计": "pose",
    "弱增强": "Mild Augment",
    "强几何变换": "Strong Geometry",
    "强增强": "Strong Augment",
    "强色彩扰动": "Strong Color",
    "强遮挡擦除": "Occlusion",
    "快速收敛": "Fast",
    "快速验证": "Quick Run",
    "恢复训练": "Resume",
    "夜间 / 低照度": "Low Light",
    "小样本从零训练": "Small Data",
    "小目标 / 工业": "Industrial Small",
    "小目标 / 航拍": "Aerial Small",
    "微调模型": "Fine-tune",
    "旋转框（OBB）": "obb",
    "混合增强": "Mix",
    "精度优先": "Accuracy",
    "继承训练": "Inherit",
    "稳妥收敛": "Stable",
    "精细收敛": "Fine",
    "语义分割": "semantic",
    "类别不平衡 / 长尾": "Imbalance",
    "目标检测": "detect",
    "默认增强": "Default Augment",
    "预测（高召回）": "High Recall",
    "验证（严格）": "Strict Val",
    # ── 说明 ──
    "数据增强·色彩扰动：只加大 hsv 与 BGR 通道随机，几何与 mosaic 等保持当前值。适合色温 / 白平衡多变":
        "Augmentation, color: raise HSV and random BGR only. Geometry and mosaic stay unchanged. For shifting color temperature or white balance.",
    "数据增强·组合混合：只提高 copy_paste（mixup 模式），其它增强保持当前值。主要用于检测 / 分割":
        "Augmentation, mix: raise copy-paste (mixup mode) only. Mainly for detection and segmentation.",
    "数据增强·增强强度：Ultralytics 常规几何/色彩增强（hsv、20° 旋转、mosaic=1）。只改增强相关键，训练超参保持当前值":
        "Augmentation, strength: Ultralytics defaults (HSV, 20° rotation, mosaic=1). Only augmentation keys change.",
    "数据增强·几何变换：只关闭旋转 / 斜切 / 透视 / 上下翻转，其它增强保持当前值。适合装配极性、文字朝向敏感的场景":
        "Augmentation, geometry: turn off rotation, shear, perspective, and vertical flip. For parts or text whose orientation matters.",
    "数据增强·几何变换：只加大旋转 / 平移 / 斜切 / 透视 / 上下翻转，其它增强保持当前值。适合拍摄角度多变":
        "Augmentation, geometry: stronger rotation, translation, shear, perspective, and vertical flip. For varied camera angles.",
    "数据增强·增强强度：降低旋转/平移/mosaic，适合预训练微调或快速验证，避免破坏已学特征。只改增强相关键":
        "Augmentation, strength: less rotation, translation, and mosaic. For fine-tuning or a quick run, so learned features stay intact.",
    "数据增强·组合混合：只提高 mosaic / mixup / cutmix / copy_paste，几何与色彩保持当前值。适合样本少、需增加组合多样性":
        "Augmentation, mix: raise mosaic, mixup, cutmix, and copy-paste. Geometry and color stay unchanged. For small datasets that need more combinations.",
    "数据增强·尺度变化：只开 multi_scale 并加大 scale，其它增强保持当前值。适合目标尺度跨度大":
        "Augmentation, scale: enable multi-scale and widen the scale range. For objects whose sizes vary a lot.",
    "数据增强·增强强度：关闭主要增强入口（mosaic / 几何 / 色彩 / 混合 / 擦除）。只写决定性开关，其它训练超参保持当前值":
        "Augmentation, strength: turn off mosaic, geometry, color, mixing, and erasing. Other training settings stay unchanged.",
    "数据增强·遮挡擦除：只提高随机擦除与轻度 cutmix，其它增强保持当前值。适合目标常被遮挡":
        "Augmentation, occlusion: raise random erasing and a little cutmix. For objects that are often blocked.",
    "数据增强·增强强度：更大尺度抖动 + shear + mixup/copy_paste + 多尺度；可叠加到纯功能性训练目标，或覆盖当前增强。只改增强相关键":
        "Augmentation, strength: wider scale jitter, shear, mixup, copy-paste, and multi-scale. Stack it on a functional goal, or replace the current augmentation.",
    "数据增强·场景光照：只加强明度 / 饱和度 / 色相、BGR 随机与随机擦除，几何与 mosaic 保持当前值":
        "Augmentation, lighting: stronger brightness, saturation, hue, random BGR, and erasing. Geometry and mosaic stay unchanged.",
    "功能性·运行环境：只切换到 CPU 并按其限制收敛资源（关 AMP/缓存、减小 batch）。训练轮次、超参数与增强保持当前值不变":
        "Functional, runtime: switch to CPU and shrink the workload (AMP and cache off, smaller batch). Epochs, hyperparameters, and augmentation stay unchanged.",
    "功能性·训练范式：冻结主干 + 低学习率 + 短周期。不改数据增强。必须先选好「预训练」权重；类别数不同时按名称重映射分类头":
        "Functional, training mode: freeze the backbone, low learning rate, short run. Augmentation stays unchanged. Select pretrained weights first; a different class count remaps the head by name.",
    "功能性·训练范式：用当前实验 best.pt 作为起点开新训练（不恢复优化器），并冻结前 10 层主干。超参与增强保持当前值不变；与「恢复训练」互斥，适合在已有最佳权重上继续拟合":
        "Functional, training mode: start a new run from this experiment's best.pt without restoring the optimizer, and freeze the first 10 backbone layers. Mutually exclusive with Resume.",
    "功能性·运行环境：只压缩显存占用（减小 batch、关闭 compile、长边适应）。训练策略与增强保持当前设置不变":
        "Functional, runtime: lower VRAM use (smaller batch, compile off, letterbox). Training strategy and augmentation stay unchanged.",
    "功能性·推理评估：低置信度 + 大 max_det + TTA，尽量不漏检，适合人工复核":
        "Functional, eval: low confidence, a large max detection count, and test-time augmentation, so fewer objects are missed. For manual review.",
    "功能性·运行环境：只锁定确定性相关开关（固定种子、确定性算法、关 AMP 与 RAM 缓存）。训练轮次与增强保持当前设置不变":
        "Functional, runtime: lock determinism (fixed seed, deterministic ops, AMP and RAM cache off). Epochs and augmentation stay unchanged.",
    "功能性·训练范式：从当前实验 last.pt 继续未完成的训练，关闭预训练以免覆盖优化器状态。超参与增强沿用 checkpoint；除 batch / device / close_mosaic 等少数项外，本次改写可能无效。须选用含 epoch 与 optimizer 的节点":
        "Functional, training mode: continue an unfinished run from last.pt and turn pretrained off so the optimizer state is kept. Besides batch, device, and close_mosaic, other edits may be ignored. The checkpoint must contain epoch and optimizer state.",
    "功能性·训练目标：少轮次 + 小数据比例，用于快速跑通流程或粗调参，不出最终模型。不改数据增强，建议再叠加「弱增强」以加快单轮":
        "Functional, goal: few epochs and a fraction of the data, to smoke-test or rough-tune. Not for a final model. Augmentation stays unchanged; stack Mild Augment to speed up each epoch.",
    "功能性·推理评估：官方评估口径 conf 0.001 + iou 0.7 + 保存 COCO JSON，用于横向对比实验指标":
        "Functional, eval: official-style conf 0.001, IoU 0.7, and COCO JSON, for comparing experiment metrics.",
    "综合配方·训练目标：长训练 + 余弦退火 + MuSGD 低学习率，配合强增强（尺度抖动 / shear / mixup / copy_paste），追求 mAP 上限，显存与时间开销大":
        "Hybrid, goal: long training, cosine schedule, and a low MuSGD learning rate, with strong augmentation (scale jitter, shear, mixup, copy-paste). Higher mAP, at a high cost in VRAM and time.",
    "综合配方·小目标场景：长训练超参 + 切片 640、重叠 0.25（航拍原图大，切片略大以免切片数过多）+ 全向旋转（无人机偏航）/ 大幅平移 / 上下翻转；mosaic 降至 0.5 并延长末段关增强。分辨率请按显存自行调高":
        "Hybrid, small objects: long training, 640 slices with 0.25 overlap, full rotation, large translation, and vertical flip. Mosaic is 0.5 and closed earlier near the end. Raise the image size if VRAM allows.",
    "综合配方·训练目标：Ultralytics 官方默认思路，中等轮次 + 常规优化器 + 默认几何/色彩增强，适合大多数项目作为起点":
        "Hybrid, goal: Ultralytics-style defaults. Medium epochs, a standard optimizer, and default geometry and color augmentation. A starting point for most projects.",
    "综合配方·任务专用：auto 优化器 + RandAugment / 随机擦除 / 水平翻转 / 随机裁剪缩放（scale），关闭检测系增强；学习率：auto 优化器（会忽略 lr0）；batch/nbs=8，手动切优化器时回退 lr0=0.01":
        "Hybrid, task: auto optimizer, RandAugment, erasing, horizontal flip, and random resized crop. Detection-style augmentation is off. The auto optimizer ignores lr0; switching optimizer falls back to lr0=0.01. batch/nbs=8.",
    "综合配方·任务专用：标准 box/cls/dfl 损失权重 + Mosaic/色彩/几何增强，适合大多数检测项目作为起点；学习率：MuSGD，batch/nbs=8，lr0=0.003 / lrf=0.88（YOLO26 缓衰减日程）":
        "Hybrid, task: standard box/cls/dfl gains plus mosaic, color, and geometry augmentation. A starting point for most detection projects. MuSGD, batch/nbs=8, lr0=0.003, lrf=0.88 (YOLO26 slow decay).",
    "综合配方·样本分布：长训练超参 + 损失权重（cls_pw / cls / box / dfl）+ mixup / cutmix / copy_paste，增加稀有类出现次数":
        "Hybrid, class balance: long training, loss gains (cls_pw, cls, box, dfl), plus mixup, cutmix, and copy-paste so rare classes show up more often.",
    "综合配方·小目标场景：长训练超参 + 切片 512、重叠 0.375（缺陷更小，提高重叠减少切边漏检）+ cls_pw，配合中等旋转（夹具约束）/ 平移 / 弱色彩 / copy_paste；关上下翻转（装配极性固定）":
        "Hybrid, small objects: long training, 512 slices with 0.375 overlap, cls_pw, moderate rotation, translation, mild color, and copy-paste. Vertical flip is off because part orientation is fixed.",
    "综合配方·任务专用：加强角度损失权重，搭配默认增强；关闭上下翻转，避免破坏旋转框角度语义；学习率：MuSGD，batch/nbs=8，lr0=0.003 / lrf=0.88":
        "Hybrid, task: higher angle-loss gain and default augmentation. Vertical flip is off so box angles stay meaningful. MuSGD, batch/nbs=8, lr0=0.003, lrf=0.88.",
    "综合配方·任务专用：提高 pose / kobj / rle 损失权重，搭配默认增强（关闭上下翻转，保护关键点朝向）；学习率：MuSGD，batch/nbs=8，lr0=0.003 / lrf=0.88":
        "Hybrid, task: higher pose, kobj, and rle gains, with default augmentation. Vertical flip is off to keep keypoint orientation. MuSGD, batch/nbs=8, lr0=0.003, lrf=0.88.",
    "综合配方·任务专用：开启 overlap_mask、mask_ratio=4，搭配默认增强并轻度 copy_paste 丰富实例；学习率：MuSGD，batch/nbs=8，lr0=0.003 / lrf=0.88":
        "Hybrid, task: overlap masks, mask_ratio=4, default augmentation, and light copy-paste. MuSGD, batch/nbs=8, lr0=0.003, lrf=0.88.",
    "综合配方·任务专用：mask_ratio=2 细化掩膜监督，长训练 + MuSGD，搭配强增强（关闭上下翻转）。显存约为默认 2~4 倍；学习率：MuSGD，batch/nbs=8，略低 lr0=0.002 / lrf=0.88，长训细抠":
        "Hybrid, task: mask_ratio=2 for finer mask supervision, long training, MuSGD, and strong augmentation without vertical flip. About 2–4× the default VRAM. Slightly lower lr0=0.002, lrf=0.88, batch/nbs=8.",
    "综合配方·任务专用：像素级类别加权（cls_pw）+ 长训练，搭配默认几何/色彩增强（整幅掩膜不做 copy_paste / mixup）；学习率：对齐官方 sem：MuSGD，batch/nbs=8，lr0=0.00325 / lrf=0.8":
        "Hybrid, task: pixel class weights (cls_pw) and long training, with default geometry and color augmentation. No copy-paste or mixup on full-image masks. MuSGD, batch/nbs=8, lr0=0.00325, lrf=0.8.",
    "综合配方·训练范式：无可用预训练时不冻结、加强正则，配合强增强弥补数据不足，防止过拟合":
        "Hybrid, training mode: no freeze and stronger regularization when pretrained weights are unavailable, plus strong augmentation so a small dataset overfits less.",
    "综合配方·任务专用：mask_ratio=4 与 proto 对齐，开启类别重映射，搭配默认增强并轻度 copy_paste。overlap_mask 由框架强制关闭故不写；学习率：MuSGD，batch/nbs=8，lr0=0.003 / lrf=0.88":
        "Hybrid, task: mask_ratio=4 aligned with the proto head, class remapping on, default augmentation, and light copy-paste. overlap_mask is forced off and is not set here. MuSGD, batch/nbs=8, lr0=0.003, lrf=0.88.",
    "收敛速度·收敛档位：MuSGD lr0=0.01 / lrf=0.1，起步冲得快，过大易震荡":
        "Convergence, fast: MuSGD lr0=0.01, lrf=0.1. Starts aggressively and can oscillate if the rate is too high.",
    "收敛速度·收敛档位：很低 lr0=0.0005 / lrf=0.88，适合接近收敛后的细调":
        "Convergence, fine: very low lr0=0.0005, lrf=0.88. For fine-tuning once the model is already close.",
    "收敛速度·收敛档位：较低 lr0=0.001 / lrf=0.1 + 更长预热，拟合更慢更稳":
        "Convergence, stable: lower lr0=0.001, lrf=0.1, and a longer warmup. Fits more slowly and more steadily.",
}


def _json_strings() -> set[str]:
    """内置预设 JSON 里的名称与说明。"""
    found: set[str] = set()
    for path in PRESETS_DIR.glob("*/*.json"):
        if path.parent.name == "custom":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        name = str(data.get("name") or "").strip()
        desc = str(data.get("description") or "").strip()
        if name:
            found.add(name)
        if desc:
            found.add(desc)
    return found


def _write_catalog() -> None:
    lines = [
        '"""预设菜单可翻译字符串目录（供 lupdate 抽取）。',
        "",
        '显示时用 ``tr("Preset", source)``；本文件仅登记字面量。',
        "自定义预设的名称由用户填写，不在此登记。",
        '由 ``tools/_gen_preset_en.py`` 生成，不要手改。',
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from PySide6.QtCore import QT_TRANSLATE_NOOP",
        "",
        "PRESET_TEXTS = (",
    ]
    for source in sorted(PRESET_EN):
        lines.append(f"    QT_TRANSLATE_NOOP('Preset', {source!r}),")
    lines.append(")")
    lines.append("")
    CATALOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_dict() -> None:
    lines = [
        '"""预设菜单英文字典（供 build_i18n 合并）。"""',
        "from __future__ import annotations",
        "",
        "PRESET_EN = {",
    ]
    for source, english in sorted(PRESET_EN.items()):
        lines.append(f"    {source!r}: {english!r},")
    lines.append("}")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    missing = sorted(_json_strings() - set(PRESET_EN))
    if missing:
        print("预设文案缺少英文：", file=sys.stderr)
        for text in missing:
            print(f"  {text}", file=sys.stderr)
        return 1
    _write_dict()
    _write_catalog()
    print(f"wrote {OUT} and {CATALOG} count={len(PRESET_EN)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
