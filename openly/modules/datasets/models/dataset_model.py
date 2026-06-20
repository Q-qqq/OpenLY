"""数据集纯 Python 模型。

从 ``APP.Data.datasets.Dataset(QObject)`` 完整迁移。
无 Qt 依赖。信号接口由 ``DatasetViewModel`` 提供。
"""

from __future__ import annotations

import copy
import glob as glob_module
import os
import shutil
import threading
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ultralytics.data.utils import (
    IMG_FORMATS, cv2_readimg, img2label_paths,
    check_det_dataset, check_cls_dataset, verify_image_label,
)
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import LOGGER, PROGRESS_BAR, NUM_THREADS, yaml_load, yaml_save

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.data.formats.labels import (
    read_label_file, write_label_file, get_label_txt,
)
from openly.data.validation import format_im_files, verify_pred_label
from openly.foundation.paths import get_path_for_project, remove_project_for_path
from openly.data.image_db import ImageDatabase
class DatasetModel:
    """数据集纯数据模型 —— 管理图像、标签、类别和数据库操作。

    所有 Qt 信号已被移除，替换为可选的回调列表。
    Qt 信号接口由 ``DatasetViewModel`` 提供。
    """

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        db: ImageDatabase | None = None,
    ) -> None:
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings
        self.db = db or ImageDatabase()

        self.task: str = ""
        self.use_classify: bool = False
        self.use_detect: bool = False
        self.use_segments: bool = False
        self.use_keypoints: bool = False
        self.use_obb: bool = False
        self.root: str = ""
        self.data: dict = {}
        self.lock = threading.Lock()

        # 回调（替代 Qt 信号）
        self._callbacks: dict[str, list[Callable]] = {
            "images_added": [],
            "images_updated": [],
            "images_deleted": [],
            "tip": [],
            "tags_updated": [],
        }

    # ── 回调管理 ──

    def on(self, event: str, callback: Callable) -> None:
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    def _emit(self, event: str, *args: Any) -> None:
        for cb in self._callbacks.get(event, []):
            cb(*args)

    # ═══════════════════════════════════════════════════════
    # 初始化 & 任务
    # ═══════════════════════════════════════════════════════

    def init_project(self, project_path: str, dataset_root: str, proj_task: str) -> None:
        self.root = dataset_root
        self.change_task(proj_task)
        self.db.set_db_path(str(Path(project_path) / "data" / "data.db"))

    def change_task(self, task: str) -> None:
        self.task = task
        self.use_detect = task in ("detect", "v5detect")
        self.use_segments = task in ("segment", "v5segment")
        self.use_keypoints = task == "pose"
        self.use_obb = task == "obb"
        self.use_classify = task == "classify"
        self._check_dataset()

    def _check_dataset(self) -> None:
        from openly.data.validation import check_dataset
        if self.root:
            check_dataset(self.root, self.task)

    # ═══════════════════════════════════════════════════════
    # 数据集属性
    # ═══════════════════════════════════════════════════════

    @property
    def classes(self) -> list[str]:
        return self.data.get("names", [])

    @property
    def train_path(self) -> Path:
        if self.use_classify:
            p = Path(self.data.get("path", ".")) / "train"
        else:
            p = Path(self.data.get("path", ".")) / "train" / "images"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def val_path(self) -> Path:
        base = Path(self.data.get("path", "."))
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set / "images" if not self.use_classify else val_set

    @property
    def no_label_path(self) -> Path:
        p = Path(self.proj_settings.name) / "data" / "no_label"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_data_path(self, train_val: str) -> Path:
        if train_val == "train":
            return self.train_path
        elif train_val == "val":
            return self.val_path
        return self.no_label_path

    def save_data(self, data: dict) -> None:
        data["path"] = "./"
        if not self.use_classify:
            yaml_save(Path(self.root), data)
        else:
            yaml_save(Path(self.root) / "dataset.yaml", data)
        self.data = data

    # ═══════════════════════════════════════════════════════
    # 图像 I/O
    # ═══════════════════════════════════════════════════════

    def img_infos(self) -> list[dict]:
        return self.db.query_images()

    def load_image(self, im_file: str) -> tuple[np.ndarray, tuple[int, int]]:
        img = cv2_readimg(im_file)
        h, w = img.shape[:2]
        return img, (h, w)

    def get_thumbnail_path(self, im_file: str) -> Path:
        thumb_dir = Path(self.proj_settings.name) / "data" / "thumbnails"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        return thumb_dir / ("thumb_" + Path(im_file).stem + ".png")

    def save_thumbnail(self, im_file: str) -> tuple[Path, int, int]:
        thumb_path = self.get_thumbnail_path(im_file)
        img, (h, w) = self.load_image(im_file)
        if not thumb_path.exists():
            s = min(200 / h, 200 / w) if h > 0 and w > 0 else 1.0
            thumb = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(thumb_path), thumb)
        return thumb_path, h, w

    def get_img_info(self, im_file: str) -> dict:
        filename = Path(im_file).name
        old = self.db.query_images(f"WHERE filename='{filename}'")
        if old:
            info = old[0]
            info["image_path"] = str(Path(im_file))
            return info
        thumb_path, h, w = self.save_thumbnail(im_file)
        return {
            "image_path": str(Path(im_file)),
            "thumbnail_path": str(thumb_path),
            "filename": filename,
            "width": w,
            "height": h,
            "last_modified": os.path.getmtime(im_file),
            "categories": self.get_categories(im_file),
            "train_val": "no_label",
            "added_date": time.time(),
            "tags": "",
        }

    def get_img_files(self, img_path: str | list[str]) -> list[str]:
        f = []
        for p in img_path if isinstance(img_path, list) else [img_path]:
            p = Path(p)
            if p.is_dir():
                f += glob_module.glob(str(p / "**" / "*.*"), recursive=True)
            elif p.is_file():
                with open(p, encoding="utf-8") as t:
                    lines = t.read().strip().splitlines()
                    parent = str(p.parent) + os.sep
                    f += [x.replace("./", parent) if x.startswith("./") else x for x in lines]
            else:
                raise FileNotFoundError(f"{p} does not exist")
        return sorted(x.replace("/", os.sep) for x in f if x.split(".")[-1].lower() in IMG_FORMATS)

    # ═══════════════════════════════════════════════════════
    # 添加 / 修改 / 删除数据
    # ═══════════════════════════════════════════════════════

    def _add_data(self, args: tuple) -> dict:
        im_file, data_path, train_val = args
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.copy(im_file, data_path)

        if not self.use_classify and train_val != "no_label":
            label_file = img2label_paths([im_file])[0]
            new_label_file = img2label_paths([new_im_file])[0]
            Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
            if Path(label_file).exists():
                shutil.copy(label_file, Path(new_label_file).parent)
            else:
                with open(new_label_file, "w"):
                    pass

        info = self.get_img_info(new_im_file)
        info["train_val"] = train_val
        return info

    def addData(self, im_files: list[str], train_val: str = "no_label") -> None:
        data_path = self.get_data_path(train_val)
        im_files = format_im_files(im_files)
        PROGRESS_BAR.start(f"检查文件: {train_val}", "Start...", [0, 0], True)

        exist_files = []
        error_files = []
        new_im_files = []
        data_paths = []
        for im_file in im_files:
            if Path(im_file).exists():
                filename = Path(im_file).name
                exist = self.db.query_images(f"WHERE filename='{filename}'")
                if not exist:
                    new_im_files.append(im_file)
                    if self.use_classify and train_val != "no_label":
                        cls_name = Path(im_file).parent.name
                        data_paths.append(Path(data_path) / cls_name)
                    else:
                        data_paths.append(data_path)
                else:
                    exist_files.append(im_file)
            else:
                error_files.append(im_file)

        if not new_im_files:
            PROGRESS_BAR.close()
            self._emit("tip", "没有可添加的文件")
            return

        PROGRESS_BAR.start(f"加载图像：{train_val}", "Start...", [0, len(new_im_files)], True)
        img_infos = []

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.imap(
                func=self._add_data,
                iterable=zip(new_im_files, data_paths, [train_val] * len(new_im_files)),
            )
            for i, (info, im_file) in enumerate(zip(result, new_im_files)):
                info["image_path"] = remove_project_for_path(
                    info["image_path"], self.proj_settings.name
                )
                info["thumbnail_path"] = remove_project_for_path(
                    info["thumbnail_path"], self.proj_settings.name
                )
                img_infos.append(info)
                self.db.addImage(**info)
                PROGRESS_BAR.setValue(i + 1, f"{im_file} -> {info['image_path']}")
                if PROGRESS_BAR.isStop():
                    break

        if train_val != "no_label" and not self.use_classify:
            self.update_imgs_path_txt(train_val)

        self._emit("images_added", img_infos)
        PROGRESS_BAR.close()

    def _change_data(self, args: tuple) -> dict:
        img_info, data_path, train_val = args
        if img_info["train_val"] == train_val:
            return img_info
        im_file = get_path_for_project(img_info["image_path"], self.proj_settings)
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.move(im_file, str(data_path))
        img_info["image_path"] = remove_project_for_path(new_im_file, self.proj_settings)

        if not self.use_classify:
            label_file = img2label_paths([im_file])[0]
            if train_val != "no_label":
                new_label_file = img2label_paths([new_im_file])[0]
                Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
                if Path(label_file).exists():
                    shutil.move(label_file, Path(new_label_file).parent)
                else:
                    with open(new_label_file, "w"):
                        pass
            else:
                if Path(label_file).exists():
                    os.remove(label_file)

        img_info["categories"] = self.get_categories(new_im_file)
        img_info["train_val"] = train_val
        img_info.pop("id", None)
        return img_info

    def changeData(
        self, img_infos: list[dict], train_val: str, cls_name: str = "", reselect: bool = True,
    ) -> list[str]:
        if not self.use_classify or train_val == "no_label":
            assert cls_name == "", "changeData: cls_name 仅分类任务可用"
        PROGRESS_BAR.start(f"To {train_val}", "Start...", [0, len(img_infos)], True)
        data_path = self.get_data_path(train_val) / cls_name if cls_name else self.get_data_path(train_val)
        data_path.mkdir(parents=True, exist_ok=True)

        old_im_files = []
        new_img_infos = []

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.imap(
                func=self._change_data,
                iterable=zip(
                    copy.deepcopy(img_infos),
                    [data_path] * len(img_infos),
                    [train_val] * len(img_infos),
                ),
            )
            for i, (info, old_info) in enumerate(zip(result, img_infos)):
                old_path = old_info["image_path"]
                self.db.changeImage(det_image_path=old_path, **info)
                old_im_files.append(get_path_for_project(old_path, self.proj_settings))
                new_img_infos.append(info)
                PROGRESS_BAR.setValue(i + 1, f"{old_path} -> {info['image_path']}")
                if PROGRESS_BAR.isStop():
                    break

        PROGRESS_BAR.close()
        self.update_imgs_path_txt("train")
        self.update_imgs_path_txt("val")
        self._emit("images_updated", old_im_files, new_img_infos, reselect)
        return [get_path_for_project(i["image_path"], self.proj_settings) for i in new_img_infos]

    def _delete_data(self, image_paths: list[str]) -> None:
        image_paths = format_im_files(image_paths)
        for image_path in image_paths:
            im_file = get_path_for_project(image_path, self.proj_settings)
            if Path(im_file).exists():
                os.remove(im_file)
            if not self.use_classify:
                label_file = img2label_paths([im_file])[0]
                if Path(label_file).exists():
                    os.remove(label_file)
            thumb = self.get_thumbnail_path(im_file)
            if thumb.exists():
                os.remove(thumb)
            self.db.deleteImage(image_path)

    # ═══════════════════════════════════════════════════════
    # 标签
    # ═══════════════════════════════════════════════════════

    def get_categories(self, label: str | list) -> str:
        """从标签文件或标签列表中读取类别名称。

        Args:
            label: 图像文件路径（str）或已解析的标签列表。

        Returns:
            逗号分隔的类别名称字符串（末尾带逗号）。
        """
        if not self.use_classify:
            if isinstance(label, str):
                label_file = img2label_paths([label])[0]
                if not Path(label_file).exists():
                    return ""
                lb = read_label_file(label_file)
            else:
                lb = label
            cls = [int(l[0]) for l in lb]
            names = self.classes
            return ",".join([names[c] for c in np.unique(cls)]) + "," if cls else ""
        else:
            cls_name = Path(label).parent.name
            return cls_name if cls_name != "no_label" else ""

    def read_label(self, im_file: str) -> dict:
        """读取单张图像的真实标签文件。

        Args:
            im_file: 图像文件路径。

        Returns:
            标签字典，包含 im_file, ori_shape, cls, bboxes, segments,
            keypoints, normalized, bbox_format, msg。
        """
        label_file = img2label_paths([im_file])[0]
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        im_file_, lb, shape, segments, keypoint, nm, nf, ne, nc, msg = verify_image_label(
            (im_file, label_file, "", self.use_keypoints, len(self.classes), nkpt, ndim),
        )
        label = {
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
        return label

    def parse_pred_label(self, im_file: str, pred_label: str) -> dict:
        """解析单张图像的预测标签字符串。

        Args:
            im_file: 图像文件路径。
            pred_label: 预测标签文本内容。

        Returns:
            预测标签字典，包含 im_file, conf, cls, bboxes, segments,
            keypoints, normalized, bbox_format, msg。
        """
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        lb, segments, keypoint, msg = verify_pred_label(
            im_file, pred_label, len(self.classes), self.use_keypoints, nkpt, ndim, "pred_label:",
        )
        result = {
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
        return result

    def create_instances(self, label: dict):
        """从标签字典创建 QInstances 对象。

        惰性导入 QInstances 以避免模块级别的 Qt 依赖。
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
            if self.use_detect:
                bboxes = np.array([], dtype=np.float32)
            elif self.use_segments or self.use_obb:
                segments = []
            elif self.use_keypoints:
                keypoints = np.array([], dtype=np.float32)
            else:
                return None
        return QInstances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)

    def getLabel(self, im_file: str, width: int, height: int, category: str = "") -> tuple[dict, dict | None]:
        """获取单张图像的完整标签数据（真实标签 + 预测标签）。

        这是标注画布加载图像时的主要入口。

        Args:
            im_file: 图像文件路径。
            width: 图像宽度。
            height: 图像高度。
            category: 分类任务的类别名（仅 classify 任务使用）。

        Returns:
            (true_label, pred_label) 元组。
            - true_label: 包含 im_file, cls, instances, names, ori_shape, msg。
            - pred_label: 同上结构，或 None（无预测结果时）。
        """
        true_label: dict = {}
        if not self.use_classify:
            true_label = self.read_label(im_file)
            true_label["instances"] = self.create_instances(true_label)
            true_label["cls"] = (
                true_label["cls"].reshape(-1).tolist()
                if true_label["cls"] is not None
                else []
            )
        else:
            true_label["im_file"] = im_file
            true_label["cls"] = self.classes.index(category) if category else -1
            true_label["msg"] = ""

        true_label["names"] = check_class_names(self.classes)
        true_label["ori_shape"] = (height, width)

        pred_label = None
        if self.exp_settings is not None:
            pred_path = self.exp_settings.get_pred_path(im_file)
            if pred_path.exists():
                with open(pred_path) as f:
                    pred_lb = f.read()
                if not self.use_classify:
                    pred_label = self.parse_pred_label(im_file, pred_lb)
                    pred_label["instances"] = self.create_instances(pred_label)
                    pred_label["names"] = true_label["names"]
                else:
                    pred_label = copy.deepcopy(true_label)
                    conf, cls = pred_lb.split(",")
                    pred_label["cls"] = int(cls) if cls else -1
                    pred_label["conf"] = float(conf) if conf else 0.0

        return true_label, pred_label

    # ═══════════════════════════════════════════════════════
    # 数据集管理
    # ═══════════════════════════════════════════════════════

    def update_imgs_path_txt(self, train_val: str) -> None:
        parent_p = Path(self.root).parent
        txt_p = parent_p / f"{train_val}.txt"
        if train_val == "train":
            imgs_p = self.train_path
        else:
            imgs_p = self.val_path
        im_files = glob_module.glob(str(imgs_p / "**"), recursive=True)
        im_files = [
            "." + f.replace(str(parent_p), "").replace("\\", "/")
            for f in im_files if Path(f).suffix.replace(".", "") in IMG_FORMATS
        ]
        with open(txt_p, "w") as f:
            f.writelines(im_file + "\n" for im_file in im_files)

    def split_dataset(self, dataset_path: str) -> tuple[list[str] | None, list[str] | None]:
        try:
            if not self.use_classify:
                yamls = glob_module.glob(str(Path(dataset_path) / "**" / "*.yaml"), recursive=True)
                if len(yamls) > 1:
                    self._emit("tip", "数据集无效, yaml参数文件超过1个")
                    return None, None
                elif not yamls:
                    self._emit("tip", "数据集无效, 不存在yaml参数文件")
                    return None, None
                data = check_det_dataset(yamls[0])
            else:
                data = check_cls_dataset(dataset_path)

            current_names = self.classes
            load_names = data["names"]
            assert len(load_names) <= len(current_names), (
                f"加载数据集种类数量{len(load_names)}需小于或等于现有数量{len(current_names)}"
            )
            assert all(current_names[c] == load_names[c] for c in load_names), (
                "加载数据集种类名称需与现有数据集种类名称一一对应"
            )
            from openly.data.formats.labels import get_im_files
            train_files = get_im_files(data["train"])
            val_files = get_im_files(data["val"])
            return train_files, val_files
        except Exception as e:
            self._emit("tip", str(e))
            return None, None

    def load_dataset(self, data_path: str) -> None:
        train, val = self.split_dataset(data_path)
        if train:
            self.addData(train, "train")
        if val:
            self.addData(val, "val")

    def setTags(self, img_infos: list[dict]) -> None:
        current_tags = self.data.get("tags", [])
        modified = []
        for info in img_infos:
            tag = info.get("tags", "")
            if tag not in modified:
                modified.append(tag)
            im_file = get_path_for_project(info["image_path"], self.proj_settings)
            self.db.updateTag(info["image_path"], tag)
        for mt in modified:
            remaining = self.db.query_images(f"WHERE tags = '{mt}'")
            if not remaining and mt in current_tags:
                current_tags.remove(mt)
        if current_tags != self.data.get("tags", []):
            self.data["tags"] = current_tags
            self.save_data(self.data)
            self._emit("tags_updated", current_tags)

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD
    # ═══════════════════════════════════════════════════════

    def addClass(self, cls_name: str) -> None:
        data = dict(self.data)
        data["names"] = list(data.get("names", [])) + [cls_name]
        data["nc"] = len(data["names"])
        self.save_data(data)
        if self.use_classify:
            (self.train_path / cls_name).mkdir(parents=True, exist_ok=True)
        self._emit("images_updated", [], [], True)

    def deleteClass(self, cls: int) -> None:
        data = dict(self.data)
        cls_name = data["names"][cls]
        PROGRESS_BAR.start("删除种类", f"删除 {cls_name}...", [0, 2], False)
        PROGRESS_BAR.setValue(0, f"正在删除种类 {cls_name}...")

        if not self.use_classify:
            img_infos = self.db.query_images("WHERE train_val='train' OR train_val='val'")
            im_files = [get_path_for_project(i["image_path"], self.proj_settings) for i in img_infos]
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
            data["names"].pop(cls)
            data["nc"] = len(data["names"])
            self.save_data(data)

        PROGRESS_BAR.setValue(1, f"正在修改数据库种类 {cls_name}...")
        img_infos = self.db.query_images(f"WHERE categories LIKE '%{cls_name},%'")
        old_im_files = []
        for info in img_infos:
            old_im_file = get_path_for_project(info["image_path"], self.proj_settings)
            info["categories"] = info["categories"].replace(cls_name + ",", "")
            self.db.changeImage(det_image_path=info["image_path"], **info)
            if self.use_classify:
                shutil.move(old_im_file, str(self.no_label_path))
                info["train_val"] = "no_label"

        if self.use_classify:
            try:
                os.rmdir(self.train_path / cls_name)
            except OSError:
                pass
            try:
                os.rmdir(self.val_path / cls_name)
            except OSError:
                pass

        self._emit("images_updated", old_im_files, img_infos, True)
        PROGRESS_BAR.setValue(2, f"删除种类 {cls_name} 完成")
        PROGRESS_BAR.close()

    def renameClass(self, cls: int, cls_name: str) -> None:
        data = dict(self.data)
        old_name = data["names"][cls]
        if not self.use_classify:
            data["names"][cls] = cls_name
            self.save_data(data)
        else:
            try:
                os.rename(self.train_path / old_name, self.train_path / cls_name)
                os.rename(self.val_path / old_name, self.val_path / cls_name)
            except OSError:
                pass

        img_infos = self.db.query_images(f"WHERE categories LIKE '%{old_name},%'")
        old_im_files = []
        for info in img_infos:
            old_im_files.append(get_path_for_project(info["image_path"], self.proj_settings))
            info["categories"] = info["categories"].replace(old_name, cls_name)
            self.db.changeImage(det_image_path=info["image_path"], **info)
        self._emit("images_updated", old_im_files, img_infos, True)

    def changeClass(self, cls: int, clsed: int) -> None:
        if self.use_classify:
            return
        data = dict(self.data)
        names = list(data["names"])
        cls_name = names.pop(cls)
        names.insert(clsed, cls_name)
        data["names"] = names
        self.save_data(data)

        img_infos = self.db.query_images("WHERE train_val='train' OR train_val='val'")
        im_files = [get_path_for_project(i["image_path"], self.proj_settings) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] == cls:
                        b[0] = clsed
                        changed = True
                    elif cls < clsed and cls <= b[0] <= clsed:
                        b[0] -= 1
                        changed = True
                    elif cls > clsed and clsed <= b[0] <= cls:
                        b[0] += 1
                        changed = True
                    new_lb.append(b)
                if changed:
                    write_label_file(label_file, new_lb)
        self._emit("images_updated", [], [], True)

    def insertClass(self, index: int, cls_name: str) -> None:
        if self.use_classify:
            return
        PROGRESS_BAR.start("插入种类", f"插入 {cls_name}...", [0, 0], False)
        data = dict(self.data)
        names = list(data.get("names", []))
        names.insert(index, cls_name)
        data["names"] = names
        data["nc"] = len(names)
        self.save_data(data)

        img_infos = self.db.query_images("WHERE train_val='train' OR train_val='val'")
        im_files = [get_path_for_project(i["image_path"], self.proj_settings) for i in img_infos]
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
        self._emit("images_updated", [], [], True)
        PROGRESS_BAR.close()

    # ═══════════════════════════════════════════════════════
    # 混淆矩阵
    # ═══════════════════════════════════════════════════════

    def saveConfusion(self, experiment_name: str, confusion_matrix: list) -> np.ndarray | None:
        if not experiment_name or not confusion_matrix:
            return None
        files_confusion: dict[str, str] = {}
        classes_name = self.classes if self.use_classify else self.classes + ["null"]
        classes_num = len(classes_name)
        numeric = np.zeros((classes_num, classes_num))

        for pi in range(len(confusion_matrix)):
            for ti in range(len(confusion_matrix[pi])):
                numeric[pi, ti] = len(confusion_matrix[pi][ti])
                confusion = f"T:{classes_name[ti]}-P:{classes_name[pi]},"
                for im_file in confusion_matrix[pi][ti]:
                    if self.exp_settings.get("slice", False):
                        im_file = str(Path(im_file).with_stem(
                            Path(im_file).stem.rsplit("_", 1)[0]
                        )).replace("slice_data", "dataset")
                    im_file_rel = remove_project_for_path(im_file, self.proj_settings)
                    if im_file_rel in files_confusion and confusion in files_confusion[im_file_rel]:
                        continue
                    files_confusion.setdefault(im_file_rel, "")
                    files_confusion[im_file_rel] += confusion

        for im_file, conf_data in files_confusion.items():
            self.db.updateConfusionMatrix(im_file, experiment_name, conf_data)

        self.exp_settings.update({"confusion": numeric.tolist()})
        yaml_save(self.exp_settings.confusion_path, {})
        return numeric

    # ═══════════════════════════════════════════════════════
    # 统计
    # ═══════════════════════════════════════════════════════

    def get_class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for info in self.db.query_images():
            cats = info.get("categories", "no_label")
            for c in (cats.split(",") if cats else ["no_label"]):
                c = c.strip()
                if c:
                    counts[c] = counts.get(c, 0) + 1
        return counts

    def get_train_val_counts(self) -> dict[str, int]:
        counts = {"train": 0, "val": 0, "no_label": 0}
        for info in self.db.query_images():
            tv = info.get("train_val", "no_label")
            counts[tv] = counts.get(tv, 0) + 1
        return counts
