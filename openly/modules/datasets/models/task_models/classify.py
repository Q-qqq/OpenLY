"""图像分类任务模型。

与 YOLO 系列有根本性差异：
- 无独立 .txt 标签文件 —— 类别由图像所在目录名决定
- 图像按类别子目录存放：``train/<class>/``、``val/<class>/``
- 使用 ``dataset.yaml`` 而非 ``data.yaml``
- 类别重排和插入不支持
"""

from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path
from typing import Any, Callable

from ultralytics.data.utils import check_cls_dataset
from ultralytics.nn.autobackend import check_class_names

from openly.modules.datasets.models.task_models.base import BaseTaskModel


class ClassifyTaskModel(BaseTaskModel):
    """图像分类任务模型。

    覆写所有 YOLO 默认属性与方法，实现基于目录结构的分类数据集管理。
    """

    task: str = "classify"

    # ── 覆写识别属性 ──
    has_label_files: bool = False
    image_layout_is_flat: bool = False
    data_yaml_name: str = "dataset.yaml"

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    def get_train_path(self, data: dict) -> Path:
        """训练集图像目录：``<dataset>/train/``。"""
        p = Path(data.get("path", ".")) / "train"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_val_path(self, data: dict) -> Path:
        """验证集图像目录：``<dataset>/val/``。

        优先 ``val/``，其次 ``validation/``，回退到 ``val/``。
        """
        base = Path(data.get("path", "."))
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set

    def resolve_target_dir(
        self, im_file: str, base_data_path: Path, train_val: str,
    ) -> Path:
        """分类任务：图像按父目录名（类别）存入子目录。"""
        if train_val != "no_label":
            cls_name = Path(im_file).parent.name
            target = base_data_path / cls_name
        else:
            target = base_data_path
        target.mkdir(parents=True, exist_ok=True)
        return target

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def get_categories(self, label: str | list, classes: list[str]) -> str:
        """分类任务：类别名 = 图像父目录名。"""
        cls_name = Path(label).parent.name
        return cls_name if cls_name != "no_label" else ""

    def get_label(
        self,
        im_file: str,
        width: int,
        height: int,
        category: str,
        classes: list[str],
        exp_settings: Any | None,
    ) -> tuple[dict, dict | None]:
        """获取分类任务的标签数据。

        真实标签：类别由目录名决定。
        预测标签：解析 "conf,cls_id" 文本格式。
        """
        # ── 真实标签 ──
        true_label: dict = {
            "im_file": im_file,
            "cls": classes.index(category) if category else -1,
            "msg": "",
            "names": check_class_names(classes),
            "ori_shape": (height, width),
        }

        # ── 预测标签 ──
        pred_label = None
        if exp_settings is not None:
            pred_path = exp_settings.get_pred_path(im_file)
            if pred_path.exists():
                with open(pred_path) as f:
                    pred_lb = f.read()
                pred_label = copy.deepcopy(true_label)
                conf, cls = pred_lb.split(",")
                pred_label["cls"] = int(cls) if cls else -1
                pred_label["conf"] = float(conf) if conf else 0.0

        return true_label, pred_label

    def save_label(
        self,
        im_file: str,
        bboxes=None,
        segments=None,
        keypoints=None,
        obbs=None,
        classify=None,
        cls=None,
        cls_names=None,
        train_val: str = "no_label",
    ) -> None:
        """分类任务不写标签文件（类别由目录结构管理）。"""
        return

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    def split_dataset(
        self,
        dataset_path: str,
        classes: list[str],
        emit_cb: Callable[[str, str], None],
    ) -> tuple[list[str] | None, list[str] | None]:
        """通过 ``check_cls_dataset`` 解析分类数据集。"""
        try:
            data = check_cls_dataset(dataset_path)

            load_names = data["names"]
            assert len(load_names) <= len(classes), (
                f"加载数据集种类数量{len(load_names)}需小于或等于现有数量{len(classes)}"
            )
            assert all(classes[c] == load_names[c] for c in load_names), (
                "加载数据集种类名称需与现有数据集种类名称一一对应"
            )

            from openly.data.formats.labels import get_im_files
            train_files = get_im_files(data["train"])
            val_files = get_im_files(data["val"])
            return train_files, val_files
        except Exception as e:
            emit_cb("tip", str(e))
            return None, None

    def get_confusion_classes(self, classes: list[str]) -> list[str]:
        """分类混淆矩阵不含 "null" 背景类。"""
        return list(classes)

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD
    # ═══════════════════════════════════════════════════════

    def on_add_class(self, data: dict, cls_name: str) -> dict:
        """添加类别：更新 data dict 并在 train/ 下创建子目录。"""
        data["names"] = list(data.get("names", [])) + [cls_name]
        data["nc"] = len(data["names"])
        # 创建 train/<cls_name>/ 子目录
        train_path = self.get_train_path(data)
        (train_path / cls_name).mkdir(parents=True, exist_ok=True)
        return data

    def on_delete_class(
        self,
        data: dict,
        cls: int,
        db: Any,
        proj_settings: Any,
        save_cb: Callable[[dict], None],
    ) -> dict:
        """删除类别：迁移受影响图像到 no_label，删除类别目录。

        不修改 data dict（分类任务的类别名由目录推断）。
        """
        cls_name = data["names"][cls]
        train_path = self.get_train_path(data)
        val_path = self.get_val_path(data)

        # 迁移数据库中的图像 → no_label
        img_infos = db.query_images(f"WHERE categories LIKE '%{cls_name},%'")
        for info in img_infos:
            old_im_file = (
                Path(proj_settings.name) / info.image_path
                if not Path(info.image_path).is_absolute()
                else Path(info.image_path)
            )
            no_label_dir = Path(proj_settings.name) / "data" / "no_label"
            no_label_dir.mkdir(parents=True, exist_ok=True)
            if old_im_file.exists():
                shutil.move(str(old_im_file), str(no_label_dir))
            info.train_val = "no_label"

        # 清理类别目录
        for base in (train_path, val_path):
            try:
                os.rmdir(base / cls_name)
            except OSError:
                pass  # 目录非空时忽略

        # 分类任务不更新 data dict（类别名由目录推断）
        return data

    def on_rename_class(
        self,
        data: dict,
        cls: int,
        new_name: str,
        db: Any,
        proj_settings: Any,
    ) -> dict:
        """重命名类别：同时重命名 train/<old>/ 和 val/<old>/ 目录。"""
        old_name = data["names"][cls]
        data["names"][cls] = new_name

        train_path = self.get_train_path(data)
        val_path = self.get_val_path(data)
        try:
            os.rename(train_path / old_name, train_path / new_name)
        except OSError:
            pass
        try:
            os.rename(val_path / old_name, val_path / new_name)
        except OSError:
            pass
        return data

    def on_reorder_class(
        self,
        data: dict,
        cls: int,
        to: int,
        db: Any,
        proj_settings: Any,
    ) -> dict | None:
        """分类任务不支持类别重排。"""
        return None

    def on_insert_class(
        self,
        data: dict,
        index: int,
        cls_name: str,
        db: Any,
        proj_settings: Any,
    ) -> dict | None:
        """分类任务不支持插入类别。"""
        return None
