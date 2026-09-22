#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""semantic（语义分割）任务全链路验证脚本（无 GPU）。

覆盖：
1. 新建 semantic 项目默认类别 [background, ignore] 并写盘
2. 锁定种类禁止删除 / 重命名 / 移动，普通种类操作正常
3. rasterize_semantic_masks 掩膜像素编码（background=0 / 普通类=索引 / ignore=255）
4. YoloSemantic._hook_ensure_semantic_masks 生成掩膜 + .dataset_semantic.yaml
5. 训练侧 dry-run：check_det_dataset + build_yolo_dataset → SemanticDataset
6. 推理钩子：_hook_extract_prediction 不崩、_collect_pred_cls 排除 {255, 0}
7. get_pt_task 从 ckpt 推导 "semantic"
"""

import shutil
import sys
import tempfile
import traceback
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import cv2
import numpy as np

from openly.share.Pathes import PATHES
from openly.share.file_io import read_yaml

FIXTURE: Path | None = None


# ═══════════════════════════════════════════════════════
# fixture 工具
# ═══════════════════════════════════════════════════════

def make_fixture() -> Path:
    """创建临时项目目录并设置 PATHES。"""
    global FIXTURE
    FIXTURE = Path(tempfile.mkdtemp(prefix="openly_semantic_test_"))
    PATHES.set_project_dir(str(FIXTURE))
    return FIXTURE


def make_image(path: Path, size=(64, 64), fill=128) -> None:
    """生成合成图像。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), fill, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def write_label(txt_path: Path, lines: list[str]) -> None:
    """写入 YOLO 格式多边形标签。"""
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ═══════════════════════════════════════════════════════
# 1. 默认类别
# ═══════════════════════════════════════════════════════

def test_default_classes() -> None:
    """新建 semantic 项目默认类别 [background, ignore] 并写盘。"""
    from openly.modules.datasets.models.dataset_model import DatasetModel

    model = DatasetModel()
    model.on_project_loaded("semantic")
    assert model.class_names == ["background", "ignore"], f"默认类别错误: {model.class_names}"

    yaml_path = PATHES.get_dataset_yaml_path()
    assert yaml_path.exists(), "dataset.yaml 未写盘"
    data = read_yaml(yaml_path)
    assert data["names"] == ["background", "ignore"]
    print("  [PASS] 默认类别 [background, ignore] 初始化并写盘")


# ═══════════════════════════════════════════════════════
# 2. 类别锁定
# ═══════════════════════════════════════════════════════

def test_crud_locked() -> None:
    """锁定种类禁止删除/重命名/移动；添加自动插到 ignore 前。"""
    from openly.modules.datasets.models.task_models.semantic_task_model import SemanticTaskModel

    tm = SemanticTaskModel(str(FIXTURE))
    assert tm.class_names == ["background", "ignore"]

    tm.on_add_class("A")
    tm.on_add_class("B")
    assert tm.class_names == ["background", "A", "B", "ignore"], f"添加类别位置错误: {tm.class_names}"

    # ── 锁定：删除 background(0) / ignore(3) ──
    for idx in (0, 3):
        try:
            tm.on_delete_class(idx, [])
            assert False, f"删除锁定种类 {idx} 应被拒绝"
        except ValueError:
            pass

    # ── 锁定：重命名 background(0) / ignore(3) ──
    for idx in (0, 3):
        try:
            tm.on_rename_class(idx, "x")
            assert False, f"重命名锁定种类 {idx} 应被拒绝"
        except ValueError:
            pass

    # ── 锁定：排序（移动锁定类 / 移到 background 前）──
    for args in ((0, 1, []), (1, 0, [])):
        try:
            tm.on_reorder_class(*args)
            assert False, f"排序 {args} 应被拒绝"
        except ValueError:
            pass

    # ── 普通操作正常 ──
    tm.on_rename_class(1, "A2")
    assert tm.class_names[1] == "A2"
    tm.on_delete_class(2, [])  # 删除 B
    assert tm.class_names == ["background", "A2", "ignore"], f"删除普通类后: {tm.class_names}"
    tm.on_add_class("B")
    assert tm.class_names == ["background", "A2", "B", "ignore"], f"添加后: {tm.class_names}"
    print("  [PASS] 锁定种类拒绝删除/重命名/移动，普通操作正常")


# ═══════════════════════════════════════════════════════
# 3. 掩膜栅格化
# ═══════════════════════════════════════════════════════

def test_rasterize_masks() -> None:
    """掩膜编码：background=0、普通类=索引、ignore=255、未覆盖=0。"""
    from openly.modules.training.models.yolo.taskmodels.yolo_semantic import rasterize_semantic_masks

    dataset = PATHES.get_dataset_dir()
    make_image(dataset / "train" / "images" / "img1.jpg")
    make_image(dataset / "train" / "images" / "img2.jpg")  # 无标签 → 跳过
    make_image(dataset / "val" / "images" / "val1.jpg")

    write_label(dataset / "train" / "labels" / "img1.txt", [
        "0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3",    # background 多边形（不绘制）
        "1 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6",    # A2
        "3 0.5 0.05 0.8 0.05 0.8 0.3 0.5 0.3",  # ignore
    ])
    write_label(dataset / "val" / "labels" / "val1.txt", [
        "2 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4",    # B
    ])

    im_files = [
        str(dataset / "train" / "images" / "img1.jpg"),
        str(dataset / "train" / "images" / "img2.jpg"),
        str(dataset / "val" / "images" / "val1.jpg"),
    ]
    count = rasterize_semantic_masks(im_files, ignore_class=3)
    assert count == 2, f"生成掩膜数应为 2（img2 无标签跳过），实际 {count}"

    mask1 = cv2.imread(str(dataset / "train" / "masks" / "img1.png"), cv2.IMREAD_GRAYSCALE)
    assert mask1[32, 32] == 1, f"A2 多边形中心应为 1，实际 {mask1[32, 32]}"
    assert mask1[11, 41] == 255, f"ignore 多边形中心应为 255，实际 {mask1[11, 41]}"
    assert mask1[12, 12] == 0, f"background 多边形区域应为 0，实际 {mask1[12, 12]}"
    assert mask1[5, 5] == 0, f"未覆盖区域应为 0，实际 {mask1[5, 5]}"
    assert not (dataset / "train" / "masks" / "img2.png").exists(), "无标签图不应生成掩膜"

    mask_val = cv2.imread(str(dataset / "val" / "masks" / "val1.png"), cv2.IMREAD_GRAYSCALE)
    assert mask_val[19, 19] == 2, f"B 多边形中心应为 2，实际 {mask_val[19, 19]}"
    print("  [PASS] 掩膜栅格化像素编码正确，无标签图跳过")


# ═══════════════════════════════════════════════════════
# 4. 训练 hook
# ═══════════════════════════════════════════════════════

def test_hook_ensure_masks() -> None:
    """hook 生成掩膜 + .dataset_semantic.yaml（names 去 ignore、masks_dir）。"""
    from openly.modules.training.models.yolo.taskmodels.yolo_semantic import YoloSemantic

    sem = YoloSemantic()
    data_yaml = str(PATHES.get_dataset_dir() / "dataset.yaml")
    sem_yaml = sem._hook_ensure_semantic_masks(data_yaml)

    assert sem_yaml.endswith(".dataset_semantic.yaml"), f"语义 yaml 路径错误: {sem_yaml}"
    sem_path = Path(sem_yaml)
    assert sem_path.exists()

    sem_data = read_yaml(sem_yaml)
    assert sem_data["masks_dir"] == "masks"
    assert sem_data["nc"] == 3, f"nc 应为 3（去掉 ignore），实际 {sem_data['nc']}"
    assert sem_data["names"] == {0: "background", 1: "A2", 2: "B"}, f"names 错误: {sem_data['names']}"
    assert sem_data["train"] == "train/images"
    assert sem_data["val"] == "val/images"

    # train 下生成 1 张掩膜（img2 无标签跳过）
    train_masks = list((PATHES.get_dataset_dir() / "train" / "masks").glob("*.png"))
    assert len(train_masks) == 1, f"train 掩膜应为 1 张，实际 {len(train_masks)}"
    print("  [PASS] _hook_ensure_semantic_masks 生成掩膜与训练专用 yaml")


# ═══════════════════════════════════════════════════════
# 5. 训练侧 dry-run
# ═══════════════════════════════════════════════════════

def test_build_semantic_dataset() -> None:
    """check_det_dataset + build_yolo_dataset → SemanticDataset，无掩膜图被过滤。"""
    # vendored ultralytics 内部以顶层 `ultralytics` 名导入（yolo 包注入 sys.path），
    # 测试须用同一模块名，避免双份类对象导致 isinstance 失败
    sys.path.insert(0, str(project_root / "openly" / "modules" / "training" / "models" / "yolo"))
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.dataset import SemanticDataset
    from ultralytics.data.utils import check_det_dataset

    sem_yaml = str(PATHES.get_dataset_dir() / ".dataset_semantic.yaml")
    data = check_det_dataset(sem_yaml)
    assert data["nc"] == 3
    assert data["names"] == {0: "background", 1: "A2", 2: "B"}

    # 基于真实默认配置构造 args（含完整 hyp 键，与训练器一致）
    cfg = get_cfg(overrides={
        "task": "semantic", "imgsz": 64, "fraction": 1.0,
        "rect": False, "cache": False, "single_cls": False, "classes": None,
    })
    ds = build_yolo_dataset(cfg, img_path=data["train"], batch=2, data=data, mode="train", stride=32)
    assert isinstance(ds, SemanticDataset), f"应构建 SemanticDataset，实际 {type(ds)}"
    assert len(ds) == 1, f"train 应有 1 张图（img2 无掩膜被过滤），实际 {len(ds)}"

    mask = ds.load_mask(0, (64, 64))
    assert mask.shape == (64, 64), f"掩膜形状错误: {mask.shape}"
    assert mask.dtype == np.uint8
    assert mask[32, 32] == 1, f"load_mask 输出 A2 中心应为 1，实际 {mask[32, 32]}"
    print("  [PASS] check_det_dataset + build_yolo_dataset 构建 SemanticDataset 成功")


# ═══════════════════════════════════════════════════════
# 6. 推理钩子
# ═══════════════════════════════════════════════════════

def test_predict_hooks() -> None:
    """语义结果（无 boxes）：_hook_extract_prediction 不崩，pred_cls 排除 {255, 0}。"""
    from types import SimpleNamespace

    from openly.modules.training.models.yolo.taskmodels.yolo_semantic import YoloSemantic

    sem = YoloSemantic()
    mask = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    result = SimpleNamespace(
        semantic_mask=mask,
        orig_shape=(64, 64),
        path="img1.jpg",
        names={0: "background", 1: "A2", 2: "B"},
    )

    anno = sem._hook_extract_prediction(result)
    assert anno.segments is None and len(anno.bboxes) == 0, "语义结果应返回空实例"
    assert anno.im_file == "img1.jpg"

    sem.pred_labels.clear()
    sem._collect_pred_cls(str(FIXTURE / "img1.jpg"), result)
    assert sem.pred_labels["img1.jpg"]["pred_cls"] == "1,2,", f"pred_cls 错误: {sem.pred_labels}"

    # 纯背景/ignore → 无 pred_cls 写入
    sem.pred_labels.clear()
    result2 = SimpleNamespace(
        semantic_mask=np.array([[0, 255]], dtype=np.uint8),
        orig_shape=(1, 2), path="y.jpg", names={0: "background"},
    )
    sem._collect_pred_cls(str(FIXTURE / "y.jpg"), result2)
    assert "y.jpg" not in sem.pred_labels, "纯背景/ignore 不应写入 pred_cls"
    print("  [PASS] 推理钩子：空实例 + pred_cls 排除 background/ignore")


# ═══════════════════════════════════════════════════════
# 7. get_pt_task
# ═══════════════════════════════════════════════════════

def test_get_pt_task() -> None:
    """get_pt_task 从 ckpt train_args 推导 "semantic"。"""
    import torch

    from openly.modules.training.contracts.yolo_utils import get_pt_task

    ckpt_path = FIXTURE / "fake_sem.pt"
    torch.save({"train_args": {"task": "semantic"}}, ckpt_path)
    assert get_pt_task(str(ckpt_path)) == "semantic"
    print("  [PASS] get_pt_task 推导 semantic 任务")


# ═══════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        make_fixture()
        test_default_classes()
        test_crud_locked()
        test_rasterize_masks()
        test_hook_ensure_masks()
        test_build_semantic_dataset()
        test_predict_hooks()
        test_get_pt_task()
        print("\n" + "=" * 50)
        print("[PASS] 全部 semantic 流程测试通过！")
        print("=" * 50)
    except Exception:
        print(f"\n[FAIL] 测试失败")
        traceback.print_exc()
        sys.exit(1)
    finally:
        if FIXTURE and FIXTURE.exists():
            shutil.rmtree(FIXTURE, ignore_errors=True)
