"""YOLO 任务模型的共享基类。

为 detect / segment / obb / keypoints 四类 YOLO 任务提供共同的：
- 路径布局（train/images/、val/images/）
- data.yaml 命名与读写
- YOLO .txt 标签文件解析与写入
- 类别 CRUD 的标签文件级联修改
- 数据集验证与混淆矩阵

子类仅需覆写 ``uses_keypoints``（可选）。
"""

from __future__ import annotations

import glob as glob_module
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ultralytics.data.utils import (
    IMG_FORMATS, img2label_paths, check_det_dataset,
)
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import PROGRESS_BAR, NUM_THREADS

from openly.data.formats.labels import read_label_file, write_label_file
from openly.data.validation import verify_pred_label
from openly.foundation.paths import get_path_for_project
from openly.modules.datasets.contracts.label_data import LabelData
from openly.modules.datasets.models.task_models.base import BaseTaskModel


class YoloTaskModel(BaseTaskModel):
    """YOLO 任务模型共享基类。

    封装 detect / segment / obb / keypoints 的全部共同行为。
    """

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    def get_train_path(self, data: dict) -> Path:
        """训练集图像目录：``<dataset>/train/images/``。"""
        p = Path(data.get("path", ".")) / "train" / "images"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_val_path(self, data: dict) -> Path:
        """验证集图像目录：``<dataset>/val/images/``。

        优先 ``val/``，其次 ``validation/``，最后回退到 ``val/``。
        """
        base = Path(data.get("path", "."))
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set / "images"

    def resolve_target_dir(
        self, im_file: str, base_data_path: Path, train_val: str,
    ) -> Path:
        """YOLO 任务：图像平铺存放，目标目录即为 base_data_path。"""
        base_data_path.mkdir(parents=True, exist_ok=True)
        return base_data_path

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def get_categories(self, label: str | list, classes: list[str]) -> str:
        """从 YOLO .txt 标签文件解析类别名称。

        提取标签中所有唯一类别 ID，映射为名称后用逗号连接。
        末尾逗号用于 SQL LIKE '%name,%' 精确匹配。
        """
        if isinstance(label, str):
            label_file = img2label_paths([label])[0]
            if not Path(label_file).exists():
                return ""
            lb = read_label_file(label_file)
        else:
            lb = label
        cls = [int(l[0]) for l in lb]
        return ",".join([classes[c] for c in np.unique(cls)]) + "," if cls else ""

    def get_label(
        self,
        im_file: str,
        width: int,
        height: int,
        category: str,
        classes: list[str],
        exp_settings: Any | None,
    ) -> tuple[LabelData, LabelData | None]:
        """获取 YOLO 任务的完整标签（ground truth + 预测）。

        从 .txt 标签文件读取真实标签，从实验预测路径读取预测标签。
        """
        # ── 真实标签 ──
        true_label = self._read_label(im_file, classes)

        # ── 预测标签 ──
        pred_label = None
        if exp_settings is not None:
            pred_path = exp_settings.get_pred_path(im_file)
            if pred_path.exists():
                with open(pred_path) as f:
                    pred_lb = f.read()
                pred_label = self._parse_pred_label(im_file, pred_lb, classes)

        return true_label, pred_label

    def save_label(
        self,
        im_file: str,
        label_data: LabelData,
        train_val: str = "no_label",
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
    def _filter_zero_area_bboxes(
        bboxes: np.ndarray | None,
        cls: list | None,
        segments: list | None = None,
        keypoints: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, list | None, list | None, np.ndarray | None]:
        """过滤零面积 bbox，并同步对齐 cls / segments / keypoints 数组。

        各子类的 save_label 在写入前调用此方法，
        确保无效标注被剔除且关联数组保持一致。
        """
        if bboxes is None or len(bboxes) == 0:
            return bboxes, cls, segments, keypoints

        areas = bboxes[:, 2] * bboxes[:, 3]
        good = areas > 0
        if np.all(good):
            return bboxes, cls, segments, keypoints

        good_indices = np.where(good)[0]
        bboxes = bboxes[good_indices]
        if cls is not None:
            cls = [c for i, c in enumerate(cls) if good[i]]
        if segments is not None:
            segments = [s for i, s in enumerate(segments) if good[i]]
        if keypoints is not None and len(keypoints) > 0:
            keypoints = keypoints[good_indices]

        return bboxes, cls, segments, keypoints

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

    def add_data(
        self,
        im_file: str,
        data_path: str,
        train_val: str,
    ) -> str:
        """复制图像到数据集目录，同步复制标签文件。"""
        import shutil
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.copy(im_file, data_path)

        if train_val != "no_label":
            self._copy_label(im_file, new_im_file)

        return new_im_file

    def delete_data(
        self,
        im_file: str,
        thumb_path: str,
    ) -> None:
        """删除图像及关联的标签文件和缩略图。"""
        import os
        if Path(im_file).exists():
            os.remove(im_file)
        label_file = img2label_paths([im_file])[0]
        if Path(label_file).exists():
            os.remove(label_file)
        if Path(thumb_path).exists():
            os.remove(thumb_path)

    def change_data(
        self,
        img_info: Any,
        data_path: str,
        train_val: str,
        proj_name: str,
    ) -> Any:
        """移动图像到新划分目录，同步处理标签文件。"""
        import copy
        import shutil
        from openly.foundation.paths import get_path_for_project, remove_project_for_path

        if img_info.train_val == train_val:
            return img_info

        im_file = get_path_for_project(img_info.image_path, proj_name)
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.move(im_file, str(data_path))
        img_info = copy.deepcopy(img_info)
        img_info.image_path = remove_project_for_path(new_im_file, proj_name)

        if train_val != "no_label":
            self._move_label(im_file, new_im_file)
        else:
            self._delete_label(im_file)

        img_info.id = 0
        return img_info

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
        """通过 ``check_det_dataset`` 解析 YOLO 数据集。

        验证外部数据集的类别与当前项目类别的兼容性。
        """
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
    # 类别 CRUD
    # ═══════════════════════════════════════════════════════

    def on_add_class(self, data: dict, cls_name: str) -> dict:
        """添加类别：仅更新 data dict。"""
        data["names"] = list(data.get("names", [])) + [cls_name]
        data["nc"] = len(data["names"])
        return data

    def on_delete_class(
        self,
        data: dict,
        cls: int,
        db: Any,
        proj_settings: Any,
        save_cb: Callable[[dict], None],
    ) -> dict:
        """删除类别：重写所有标签文件，移除该类并递减后续索引。"""
        # ── 修改所有 train/val 标签文件 ──
        img_infos = db.query_images("WHERE train_val='train' OR train_val='val'")
        im_files = [get_path_for_project(i["image_path"], proj_settings) for i in img_infos]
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
        # 更新 data.yaml
        data["names"].pop(cls)
        data["nc"] = len(data["names"])
        save_cb(data)
        return data

    def on_rename_class(
        self,
        data: dict,
        cls: int,
        new_name: str,
        db: Any,
        proj_settings: Any,
    ) -> dict:
        """重命名类别：更新 data.yaml 名称。"""
        data["names"][cls] = new_name
        return data

    def on_reorder_class(
        self,
        data: dict,
        cls: int,
        to: int,
        db: Any,
        proj_settings: Any,
    ) -> dict:
        """调整类别排序：重排 names 列表并重写所有标签文件的类别索引。"""
        names = list(data["names"])
        cls_name = names.pop(cls)
        names.insert(to, cls_name)
        data["names"] = names

        # ── 修改所有标签文件中的类别索引 ──
        img_infos = db.query_images("WHERE train_val='train' OR train_val='val'")
        im_files = [get_path_for_project(i["image_path"], proj_settings) for i in img_infos]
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
        return data

    def on_insert_class(
        self,
        data: dict,
        index: int,
        cls_name: str,
        db: Any,
        proj_settings: Any,
    ) -> dict:
        """插入类别：在指定位置插入，后续索引 +1，重写所有标签文件。"""
        names = list(data.get("names", []))
        names.insert(index, cls_name)
        data["names"] = names
        data["nc"] = len(names)

        # ── 将 index 及之后的类别索引全部 +1 ──
        img_infos = db.query_images("WHERE train_val='train' OR train_val='val'")
        im_files = [get_path_for_project(i["image_path"], proj_settings) for i in img_infos]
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
        return data

    # ═══════════════════════════════════════════════════════
    # 内部方法
    # ═══════════════════════════════════════════════════════

    def _read_label(self, im_file: str, classes: list[str]) -> LabelData:
        """解析 YOLO .txt 标签文件。

        子类必须覆写，以适配各自任务类型对 ``verify_image_label`` 的调用参数。
        """
        raise NotImplementedError(f"{self.__class__.__name__} 必须覆写 _read_label()")

    def _parse_pred_label(
        self, im_file: str, pred_label: str, classes: list[str],
    ) -> LabelData:
        """调用 ``verify_pred_label`` 解析预测标签字符串。"""
        lb, segments, keypoint, _msg = verify_pred_label(
            im_file, pred_label, len(classes),
            self.uses_keypoints, 0, 0, "pred_label:",
        )
        return LabelData(
            im_file=im_file,
            conf=lb[:, -1].reshape(-1).tolist() if lb is not None else None,
            cls=lb[:, 0:1].reshape(-1).tolist() if lb is not None else [],
            bboxes=lb[:, 1:-1] if lb is not None else None,
            segments=segments,
            keypoints=keypoint,
            normalized=True,
            bbox_format="xywh",
        )

