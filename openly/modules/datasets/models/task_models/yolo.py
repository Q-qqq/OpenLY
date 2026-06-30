"""YOLO 任务模型的共享基类。

为 detect / segment / obb / keypoints 四类 YOLO 任务提供共同的：
- 路径布局（train/images/、val/images/）
- data.yaml 命名与读写
- YOLO .txt 标签文件解析与写入
- 类别 CRUD 的标签文件级联修改
- 数据集验证与混淆矩阵

子类仅需覆写 ``_create_empty_instances()`` 和（可选）``uses_keypoints``。
"""

from __future__ import annotations

import copy
import glob as glob_module
import os
from abc import abstractmethod
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ultralytics.data.utils import (
    IMG_FORMATS, img2label_paths, check_det_dataset, verify_image_label,
)
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import PROGRESS_BAR, NUM_THREADS

from openly.data.formats.labels import read_label_file, write_label_file
from openly.data.validation import verify_pred_label
from openly.foundation.paths import get_path_for_project
from openly.modules.datasets.models.task_models.base import BaseTaskModel


class YoloTaskModel(BaseTaskModel):
    """YOLO 任务模型共享基类。

    封装 detect / segment / obb / keypoints 的全部共同行为。
    子类仅需覆写 ``_create_empty_instances()`` 返回任务特定的空实例容器。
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
    ) -> tuple[dict, dict | None]:
        """获取 YOLO 任务的完整标签（ground truth + 预测）。

        从 .txt 标签文件读取真实标签，从实验预测路径读取预测标签。
        """
        # ── 真实标签 ──
        true_label = self._read_label(im_file, classes)
        true_label["instances"] = self._create_instances(true_label)
        true_label["cls"] = (
            true_label["cls"].reshape(-1).tolist()
            if true_label["cls"] is not None
            else []
        )
        true_label["names"] = check_class_names(classes)
        true_label["ori_shape"] = (height, width)

        # ── 预测标签 ──
        pred_label = None
        if exp_settings is not None:
            pred_path = exp_settings.get_pred_path(im_file)
            if pred_path.exists():
                with open(pred_path) as f:
                    pred_lb = f.read()
                pred_label = self._parse_pred_label(im_file, pred_lb, classes)
                pred_label["instances"] = self._create_instances(pred_label)
                pred_label["names"] = true_label["names"]

        return true_label, pred_label

    def save_label(
        self,
        im_file: str,
        bboxes: np.ndarray | None = None,
        segments: list[np.ndarray] | None = None,
        keypoints: np.ndarray | None = None,
        obbs: list[np.ndarray] | None = None,
        classify: np.ndarray | None = None,
        cls: list | None = None,
        cls_names: list | None = None,
        train_val: str = "no_label",
    ) -> None:
        """保存 YOLO 格式标签文件。

        按输出优先级 segments > keypoints > obbs > bboxes 构建文本行。
        """
        # classify 参数非空时由外部保证不调用此方法，此处防御
        if classify is not None:
            return

        label_file = img2label_paths([im_file])[0]

        # ── 过滤零面积 bbox ──
        if bboxes is not None and len(bboxes) > 0:
            areas = bboxes[:, 2] * bboxes[:, 3]
            good = areas > 0
            if not np.all(good):
                good_indices = np.where(good)[0]
                bboxes = bboxes[good_indices]
                if cls is not None:
                    cls = [c for i, c in enumerate(cls) if good[i]]
                if segments is not None:
                    segments = [s for i, s in enumerate(segments) if good[i]]
                if keypoints is not None and len(keypoints) > 0:
                    keypoints = keypoints[good_indices]
                if obbs is not None:
                    obbs = [o for i, o in enumerate(obbs) if good[i]]

        # ── 无有效标签 → 写入空文件 ──
        if bboxes is None or len(bboxes) == 0:
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
            with open(label_file, "w") as f:
                f.write("")
            return

        # ── 构建 YOLO 格式文本行 ──
        texts = []
        for i in range(len(bboxes)):
            c = cls[i] if cls and i < len(cls) else 0

            if segments and i < len(segments):
                line_data = [c] + segments[i].tolist()
            elif keypoints is not None and len(keypoints) > 0 and i < len(keypoints):
                line_data = [c] + keypoints[i].tolist()
            elif obbs and i < len(obbs):
                line_data = [c] + obbs[i].tolist()
            else:
                line_data = [c] + bboxes[i].tolist()

            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        with open(label_file, "w") as f:
            f.writelines(text + "\n" for text in texts)

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    def split_dataset(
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

    def _read_label(self, im_file: str, classes: list[str]) -> dict:
        """调用 Ultralytics ``verify_image_label`` 解析 YOLO .txt 标签。

        ``uses_keypoints`` 决定每行期望的列数。
        """
        label_file = img2label_paths([im_file])[0]
        # kpt_shape 由调用方通过 data 参数传入，此处使用默认 (0,0)
        im_file_, lb, shape, segments, keypoint, nm, nf, ne, nc, msg = verify_image_label(
            (im_file, label_file, "", self.uses_keypoints, len(classes), 0, 0),
        )
        return {
            "im_file": im_file,
            "ori_shape": shape,
            "cls": lb[:, 0:1] if lb is not None else np.array([], dtype=np.float32),
            "bboxes": lb[:, 1:] if lb is not None else None,
            "segments": segments,
            "keypoints": keypoint,
            "normalized": True,
            "bbox_format": "xywh",
            "msg": msg or "",
        }

    def _parse_pred_label(
        self, im_file: str, pred_label: str, classes: list[str],
    ) -> dict:
        """调用 ``verify_pred_label`` 解析预测标签字符串。"""
        lb, segments, keypoint, msg = verify_pred_label(
            im_file, pred_label, len(classes),
            self.uses_keypoints, 0, 0, "pred_label:",
        )
        return {
            "im_file": im_file,
            "conf": lb[:, -1].reshape(-1).tolist() if lb is not None else None,
            "cls": lb[:, 0:1].reshape(-1).tolist() if lb is not None else [],
            "bboxes": lb[:, 1:-1] if lb is not None else None,
            "segments": segments,
            "keypoint": keypoint,
            "normalized": True,
            "bbox_format": "xywh",
            "msg": msg or "",
        }

    def _create_instances(self, label: dict):
        """从标签字典创建 QInstances 对象。

        当无任何标注数据时，委托给 ``_create_empty_instances()``
        创建任务特定的空实例容器。
        """
        from openly.modules.annotation.contracts.AnnotationInstances import QInstances

        bboxes = label.pop("bboxes", None)
        segments = label.pop("segments", None)
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format", "xywh")
        normalized = label.pop("normalized", True)

        if segments is not None and len(segments) == 0:
            segments = None

        if bboxes is None and segments is None and keypoints is None:
            return self._create_empty_instances()

        return QInstances(
            bboxes, segments, keypoints,
            bbox_format=bbox_format, normalized=normalized,
        )

    # ── 子类覆写点 ────────────────────────────────────────

    @abstractmethod
    def _create_empty_instances(self):
        """创建任务特定的空实例容器。

        detect → 空 bboxes 数组
        segment / obb → 空 segments 列表
        keypoints → 空 keypoints 数组
        """
        ...
