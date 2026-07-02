"""图像分类任务模型。

与 YOLO 系列有根本性差异：
- 无独立 .txt 标签文件 —— 类别由图像所在目录名决定
- 图像按类别子目录存放：``train/<class>/``、``val/<class>/``
- 使用 ``dataset.yaml`` 而非 ``data.yaml``
- 类别重排和插入不支持
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable

from ultralytics.data.utils import check_cls_dataset
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import yaml_load

from openly.modules.datasets.contracts.label_data import LabelData
from openly.modules.datasets.models.task_models.base import BaseTaskModel


class ClassifyTaskModel(BaseTaskModel):
    """图像分类任务模型。

    覆写所有 YOLO 默认属性与方法，实现基于目录结构的分类数据集管理。
    """

    task: str = "classify"

    # ── 覆写识别属性 ──
    data_yaml_name: str = "dataset.yaml"

    # ═══════════════════════════════════════════════════════
    # 数据加载（覆写基类：从目录结构推断类别名）
    # ═══════════════════════════════════════════════════════

    def load_data(self, root: str) -> None:
        """从目录结构与 YAML 文件加载分类数据集元数据。

        类别名由 train/ 子目录名动态推断。
        """
        self.root = root
        yaml_path = self._data_yaml_path()
        if yaml_path.exists():
            self.data = yaml_load(yaml_path)
        else:
            self.data = {"path": "./"}
        # 从 train/ 目录扫描类别名（覆盖 YAML 中的 names）
        train_dir = Path(root) / "train"
        if train_dir.exists():
            names = sorted([x.name for x in train_dir.iterdir() if x.is_dir()])
        else:
            names = []
        self.names = names
        self.nc = len(names)

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    def get_train_path(self) -> Path:
        """训练集图像目录：``<dataset>/train/``。"""
        p = Path(self.data.get("path", ".")) / "train"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_val_path(self) -> Path:
        """验证集图像目录：``<dataset>/val/``。

        优先 ``val/``，其次 ``validation/``，回退到 ``val/``。
        """
        base = Path(self.data.get("path", "."))
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set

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
        classes: list[str],
        exp_settings: Any | None = None,
    ) -> tuple[LabelData, LabelData | None]:
        """获取分类任务的标签数据。

        真实标签：类别由图像父目录名决定。
        预测标签：解析 "conf,cls_id" 文本格式。
        """
        category = Path(im_file).parent.name
        category = "" if category == "no_label" else category

        # ── 真实标签 ──
        true_label = LabelData(
            im_file=im_file,
            cls=classes.index(category) if category else -1,
            names=check_class_names(classes),
        )

        # ── 预测标签 ──
        pred_label = None
        if exp_settings is not None:
            pred_path = exp_settings.get_pred_path(im_file)
            if pred_path.exists():
                with open(pred_path) as f:
                    pred_lb = f.read()
                conf, cls = pred_lb.split(",")
                pred_label = LabelData(
                    im_file=im_file,
                    cls=int(cls) if cls else -1,
                    conf=float(conf) if conf else 0.0,
                    names=true_label.names,
                )

        return true_label, pred_label

    def save_label(
        self,
        im_file: str,
        label_data: LabelData,
        train_val: str = "no_label",
    ) -> None:
        """分类任务不写标签文件（类别由目录结构管理）。"""
        return

    # ═══════════════════════════════════════════════════════
    # 数据增删改（文件级 I/O）
    # ═══════════════════════════════════════════════════════

    def add_data(
        self,
        im_file: str,
        train_val_dir: Path,
        train_val: str,
    ) -> str:
        """复制图像到数据集目录（分类任务按类别分子目录，无标签文件）。"""
        import shutil
        if train_val != "no_label":
            cls_name = Path(im_file).parent.name
            target = train_val_dir / cls_name
        else:
            target = train_val_dir
        target.mkdir(parents=True, exist_ok=True)
        new_im_file = str(target / Path(im_file).name)
        shutil.copy(im_file, str(target))
        return new_im_file

    def delete_data(
        self,
        im_file: str,
        thumb_path: str,
    ) -> None:
        """删除图像及缩略图（分类任务无标签文件）。"""
        import os
        if Path(im_file).exists():
            os.remove(im_file)
        if Path(thumb_path).exists():
            os.remove(thumb_path)

    def change_data(
        self,
        img_info: Any,
        old_im_file: str,
        data_path: str,
        train_val: str,
    ) -> Any:
        """移动图像到新划分目录（分类任务按类别分子目录）。"""
        import copy
        import shutil

        if img_info.train_val == train_val:
            return img_info

        new_im_file = str(Path(data_path) / Path(old_im_file).name)
        shutil.move(old_im_file, new_im_file)
        img_info = copy.deepcopy(img_info)
        img_info.id = 0
        return img_info

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    def parse_external_dataset(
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
    # 类别 CRUD（操作目录与 data.yaml，不访问数据库）
    # ═══════════════════════════════════════════════════════

    def on_add_class(self, cls_name: str) -> None:
        """添加类别：更新 names 并在 train/ 下创建子目录。"""
        self.names = list(self.names) + [cls_name]
        self.nc = len(self.names)
        train_path = self.get_train_path()
        (train_path / cls_name).mkdir(parents=True, exist_ok=True)
        self.save_data()

    def on_delete_class(self, cls: int, im_files: list[str] = None) -> None:
        """删除类别：清理 train/<cls>/ 和 val/<cls>/ 目录。

        图像迁移（DB 查询 + 文件移动）由 ``DatasetModel`` 协调。

        Args:
            cls: 待删除的类别索引。
            im_files: 未使用（分类任务由目录结构管理）。
        """
        _ = im_files  # 分类任务无需标签重写
        cls_name = self.get_class_name(cls)
        train_path = self.get_train_path()
        val_path = self.get_val_path()
        for base in (train_path, val_path):
            try:
                os.rmdir(base / cls_name)
            except OSError:
                pass  # 目录非空时忽略
        # 分类任务不修改 names（类别名由目录推断）
        self.save_data()

    def on_rename_class(self, cls: int, new_name: str) -> None:
        """重命名类别：同时重命名 train/<old>/ 和 val/<old>/ 目录。

        Args:
            cls: 类别索引。
            new_name: 新类别名称。
        """
        old_name = self.get_class_name(cls)
        self.names[cls] = new_name

        train_path = self.get_train_path()
        val_path = self.get_val_path()
        try:
            os.rename(train_path / old_name, train_path / new_name)
        except OSError:
            pass
        try:
            os.rename(val_path / old_name, val_path / new_name)
        except OSError:
            pass
        self.save_data()

    def on_reorder_class(self, cls: int, to: int, im_files: list[str]) -> bool:
        """分类任务不支持类别重排。"""
        return False

    def on_insert_class(self, index: int, cls_name: str, im_files: list[str]) -> bool:
        """分类任务不支持插入类别。"""
        return False
