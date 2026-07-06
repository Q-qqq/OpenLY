"""YOLO 检测类任务模型的共享基类。

为 detect / segment / obb / keypoints 四类 YOLO 任务提供共同的：
- 路径布局（train/images/、val/images/）
- YOLO .txt 标签文件解析与写入
- 类别 CRUD 的标签文件级联修改
- 数据集验证与混淆矩阵

子类仅需覆写 ``_read_label()`` 和 ``save_label()``。

不持有数据库引用 —— 受影响的图像路径由 ``DatasetModel`` 注入。
"""

from __future__ import annotations

import glob as glob_module
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Callable

import numpy as np

from openly.modules.datasets.contracts import ImageInfo
from ultralytics.data.utils import (
    IMG_FORMATS, img2label_paths, check_det_dataset,
)
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import PROGRESS_BAR, NUM_THREADS

from openly.data.formats.labels import read_label_file, write_label_file
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.modules.datasets.models.task_models.yolo_task_model import YoloTaskModel


class YoloDetectTaskModel(YoloTaskModel):
    """YOLO 检测类任务模型共享基类。

    封装 detect / segment / obb / keypoints 的全部共同行为。
    """

    def get_image_fill_path(self, fileName: str, train_val: str, category: str = None) -> Path:
        """从filename 和 train_val 推导图像全路径。

        训练图像不允许同名，通过 train_val 确定目录后拼接 filename。
        分类任务还需通过 categories 确定子目录。

        Args:
            fileName: 图像文件名。
            train_val: 训练/验证集标识。
            category: 类别名称（用于分类任务）。

        Returns:
            图像文件的绝对 Path。
        """
        base = self.get_train_dir() if train_val == "train" else self.get_val_dir()
        return base / fileName

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def get_categories(self, img_info: ImageInfo) -> str:
        """从 YOLO .txt 标签文件解析类别名称。

        提取标签中所有唯一类别 ID，映射为名称后用逗号连接。
        末尾逗号用于 SQL LIKE '%name,%' 精确匹配。
        """
        im_file = self.get_image_fill_path(img_info.filename, img_info.train_val)
        label_file = img2label_paths([str(im_file)])[0]
        if not Path(label_file).exists():
            return ""
        lb = read_label_file(label_file)
        cls = [int(l[0]) for l in lb]
        return ",".join([self.names[c] for c in np.unique(cls)]) + "," if cls else ""

    def get_true_label(self, img_info: ImageInfo) -> AnnotationInstances:
        """获取 YOLO 任务的真实标签。

        从 .txt 标签文件读取。
        """
        im_file = str(self.get_image_fill_path(img_info.filename, img_info.train_val))
        return self._read_label(im_file)

    def get_pred_label(self, img_info: ImageInfo, pred_label_dir: str) -> AnnotationInstances | None:
        """获取 YOLO 任务的预测标签。

        从预测目录读取 .txt 标签文件。
        """
        pred_path = Path(pred_label_dir) / f"{Path(img_info.filename).stem}.txt"
        if pred_path.exists():
            return self._read_label(str(pred_path), pred=True)
        return None

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存 YOLO 格式标签文件。

        子类必须覆写，以适配各自的任务格式。
        """
        raise NotImplementedError(f"{self.__class__.__name__} 必须覆写 save_label()")

    # ── save_label 共享辅助方法 ──────────────────────────────

    @staticmethod
    def _cls_as_list(cls: np.ndarray | list | int | None) -> list | None:
        """将 cls 统一转为 Python list，便于后续索引操作。"""
        if cls is None:
            return None
        if isinstance(cls, list):
            return cls
        return cls.tolist()

    @staticmethod
    def _nonzero_area_idx(bboxes: np.ndarray | None) -> np.ndarray | None:
        """返回非零面积 bbox 的索引。"""
        if bboxes is None or len(bboxes) == 0:
            return None
        good = bboxes[:, 2] * bboxes[:, 3] > 0
        if np.all(good):
            return None
        return np.where(good)[0]

    @staticmethod
    def _write_empty_label(label_file: str) -> None:
        """写入空标签文件（无有效标注时）。"""
        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        with open(label_file, "w") as f:
            f.write("")

    @staticmethod
    def _write_label_lines(label_file: str, lines: list[str]) -> None:
        """将文本行列表写入标签文件。"""
        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        with open(label_file, "w") as f:
            f.writelines(text + "\n" for text in lines)

    # ═══════════════════════════════════════════════════════
    # 数据增删改（文件级 I/O）
    # ═══════════════════════════════════════════════════════

    def add_image(
        self,
        image_info: ImageInfo,
        train_val: str,
    ) -> str:
        """复制图像到数据集目录，同步复制标签文件。

        仅处理 train / val。no_label 由 ``DatasetModel`` 层负责。
        """
        import shutil
        target_dir = self.get_train_dir() if train_val == "train" else self.get_val_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        new_im_file = str(target_dir / Path(image_info.filename).name)
        shutil.copy(image_info.filename, str(target_dir))
        self._copy_label(image_info.filename, new_im_file)
        return new_im_file



    def change_image(
        self,
        image_info: ImageInfo,
        train_val: str,
    ) -> str:
        """移动图像及标签文件到新划分目录。

        仅处理 train / val 之间的移动。no_label 由 ``DatasetModel`` 层负责。
        """
        import shutil

        target_dir = self.get_train_dir() if train_val == "train" else self.get_val_dir()
        target_dir.mkdir(parents=True, exist_ok=True)

        old_im_file = self.get_image_fill_path(
            image_info.filename, image_info.train_val, image_info.categories,
        )
        dst = str(target_dir / image_info.filename)
        shutil.move(str(old_im_file), str(target_dir))
        self._move_label(str(old_im_file), dst)
        return dst
    
    def delete_image(self, image_info: ImageInfo) -> None:
        """删除图像及关联的标签文件。

        缩略图由 ``DatasetModel`` 层负责删除。
        """
        import os
        im_file = self.get_image_fill_path(
            image_info.filename, image_info.train_val, image_info.categories,
        )
        if Path(im_file).exists():
            os.remove(im_file)
        label_file = img2label_paths([str(im_file)])[0]
        if Path(label_file).exists():
            os.remove(label_file)

    # ── 标签文件辅助方法 ──────────────────────────────────

    @staticmethod
    def _copy_label(src_im_file: str, dst_im_file: str) -> None:
        """将源图像对应的标签文件复制到目标位置。"""
        import shutil
        label_file = img2label_paths([src_im_file])[0]
        new_label_file = img2label_paths([dst_im_file])[0]
        Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
        if Path(label_file).exists():
            shutil.copy(label_file, Path(new_label_file).parent)
        else:
            with open(new_label_file, "w"):
                pass

    @staticmethod
    def _move_label(src_im_file: str, dst_im_file: str) -> None:
        """将源图像对应的标签文件移动到目标位置。"""
        import shutil
        label_file = img2label_paths([src_im_file])[0]
        new_label_file = img2label_paths([dst_im_file])[0]
        Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
        if Path(label_file).exists():
            shutil.move(label_file, Path(new_label_file).parent)
        else:
            with open(new_label_file, "w"):
                pass

    @staticmethod
    def _delete_label(im_file: str) -> None:
        """删除图像对应的标签文件。"""
        import os
        label_file = img2label_paths([im_file])[0]
        if Path(label_file).exists():
            os.remove(label_file)

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    def parse_external_dataset(
        self,
        dataset_path: str,
        classes: list[str],
        emit_cb: Callable[[str, str], None],
    ) -> tuple[list[str] | None, list[str] | None]:
        """通过 ``check_det_dataset`` 解析 YOLO 数据集。"""
        try:
            yamls = glob_module.glob(
                str(Path(dataset_path) / "**" / "*.yaml"), recursive=True,
            )
            if len(yamls) > 1:
                emit_cb("tip", "数据集无效, yaml参数文件超过1个")
                return None, None
            elif not yamls:
                emit_cb("tip", "数据集无效, 不存在yaml参数文件")
                return None, None
            data = check_det_dataset(yamls[0])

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
        """YOLO 混淆矩阵包含 "null" 背景类。"""
        return classes + ["null"]

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（操作标签文件，不访问数据库）
    # ═══════════════════════════════════════════════════════

    def on_add_class(self, cls_name: str) -> None:
        """添加类别：更新 names 并持久化。"""
        self.names = list(self.names) + [cls_name]
        self.nc = len(self.names)
        self.save_data()

    def on_delete_class(self, cls: int, img_infos: list[ImageInfo]) -> None:
        """删除类别：重写所有标签文件，移除该类并递减后续索引。

        Args:
            cls: 待删除的类别索引。
            img_infos: 所有 train/val 图像元数据列表，用于定位标签文件。
        """
        im_files = [str(self.get_image_fill_path(i.filename, i.train_val)) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] != cls:
                        if b[0] > cls:
                            b[0] -= 1
                            changed = True
                        new_lb.append(b)
                if len(new_lb) != len(lb) or changed:
                    write_label_file(label_file, new_lb)
        self.names.pop(cls)
        self.nc = len(self.names)
        self.save_data()

    def on_rename_class(self, cls: int, new_name: str) -> None:
        """重命名类别：更新 names 并持久化。

        Args:
            cls: 类别索引。
            new_name: 新类别名称。
        """
        self.names[cls] = new_name
        self.save_data()

    def on_reorder_class(self, cls: int, to: int, img_infos: list[ImageInfo]) -> bool:
        """调整类别排序：重排 names 并重写所有标签文件的类别索引。

        Args:
            cls: 源类别索引。
            to: 目标类别索引。
            img_infos: 所有 train/val 图像元数据列表。
        """
        names = list(self.names)
        cls_name = names.pop(cls)
        names.insert(to, cls_name)
        self.names = names

        im_files = [str(self.get_image_fill_path(i.filename, i.train_val)) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] == cls:
                        b[0] = to
                        changed = True
                    elif cls < to and cls <= b[0] <= to:
                        b[0] -= 1
                        changed = True
                    elif cls > to and to <= b[0] <= cls:
                        b[0] += 1
                        changed = True
                    new_lb.append(b)
                if changed:
                    write_label_file(label_file, new_lb)
        self.save_data()
        return True

    def on_insert_class(self, index: int, cls_name: str, img_infos: list[ImageInfo]) -> bool:
        """插入类别：在指定位置插入，后续索引 +1，重写所有标签文件。

        Args:
            index: 插入位置索引。
            cls_name: 新类别名称。
            img_infos: 所有 train/val 图像元数据列表。
        """
        names = list(self.names)
        names.insert(index, cls_name)
        self.names = names
        self.nc = len(names)

        im_files = [str(self.get_image_fill_path(i.filename, i.train_val)) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] >= index:
                        b[0] += 1
                        changed = True
                    new_lb.append(b)
                if changed:
                    write_label_file(label_file, new_lb)
        self.save_data()
        return True

    # ═══════════════════════════════════════════════════════
    # 内部方法
    # ═══════════════════════════════════════════════════════

    def _read_label(
        self,
        im_file: str,
        pred: bool = False,
    ) -> AnnotationInstances:
        """解析标签文件。

        Args:
            im_file: 图像文件路径；``pred=True`` 时直接传入标签文件路径。
            pred: True 表示读取预测标签，False 表示读取真实标签。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须覆写 _read_label()",
        )

    def update_imgs_path_txt(self, train_val: str) -> None:
        """更新 train.txt / val.txt 图像路径索引文件。

        扫描对应划分目录下的所有有效图像，生成相对于数据集父目录的路径列表。
        该文件供 Ultralytics 训练时读取图像列表。

        Args:
            train_val: "train" 或 "val"。
        """
        txt_p = self.root / f"{train_val}.txt"
        if train_val == "train":
            imgs_p = self.get_train_dir()
        else:
            imgs_p = self.get_val_dir()
        # 递归扫描所有文件
        im_files = glob_module.glob(str(imgs_p / "**"), recursive=True)
        # 转换为相对于 data_root 的相对路径，使用 / 分隔符
        im_files = [
            "." + f.replace(str(self.root), "").replace("\\", "/")
            for f in im_files if Path(f).suffix.replace(".", "") in IMG_FORMATS
        ]
        with open(txt_p, "w") as f:
            f.writelines(im_file + "\n" for im_file in im_files)
