"""数据集格式转换器模块。

纯 Python 实现，无 Qt 依赖。提供以下格式间的转换：
- VOC XML → YOLO TXT
- COCO JSON → YOLO TXT
- PNG 掩码 → YOLO TXT
"""

from __future__ import annotations

import copy
import glob
import json
import os
import shutil
import xml.etree.ElementTree as ET
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics_old.data.utils import IMG_FORMATS, cv2_readimg
from ultralytics_old.utils import NUM_THREADS, PROGRESS_BAR
from openly.share import LOGGER

from openly.share.file_io import write_yaml
from ultralytics_old.utils.ops import xyxy2xywh

from openly.data.validation import verify_image


# ── 工具函数 ─────────────────────────────────────────────────


def img2label_path(
    img_path: str | Path,
    img: str = "JPEGImages",
    label: str = "Annotations",
    suffix: str = ".xml",
) -> str:
    """将 VOC 图像路径转换为对应的标签路径。"""
    import os as _os

    sa, sb = f"{_os.sep}{img}{_os.sep}", f"{_os.sep}{label}{_os.sep}"
    return sb.join(str(Path(img_path)).rsplit(sa, 1)).rsplit(".", 1)[0] + suffix


def mask2segments(mask: np.ndarray) -> list[np.ndarray]:
    """将二值掩码转换为多边形线段列表。"""
    segments: list[np.ndarray] = []
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        if len(c) > 3:
            segments.append(c.reshape(-1).astype("float32"))
    return segments


def check_im_files(im_files: list[str]) -> list[str]:
    """验证图像文件列表，移除损坏的文件。"""
    cls = [None for _ in im_files]
    pf = [None for _ in im_files]
    with ThreadPool(NUM_THREADS) as pool:
        results = pool.imap(func=verify_image, iterable=zip(zip(im_files, cls), pf))
        for (im_file, _c), _nf, _nc, msg, _shape in results:
            if msg:
                LOGGER.warning(msg)
                im_files.remove(im_file)
    return im_files


# ── VOC → YOLO ───────────────────────────────────────────────


class VOC2YOLO:
    """VOC XML 格式转换为 YOLO TXT 格式。"""

    def __call__(
        self,
        voc_path: str | Path,
        yolo_path: str | Path,
        img_dn: str = "JPEGImages",
        label_dn: str = "Annotations",
        suffix: str = ".xml",
        sets_name: str = "ImageSets//Main",
    ) -> None:
        self.voc_path = voc_path
        self.yolo_path = str(yolo_path)
        self.im_files = self._get_im_files(img_dn)
        self.names = self._get_classes_name()
        self.label_files = self._get_label_files(img_dn, label_dn, suffix)
        self.train_files, self.val_files, self.test_files = self._get_sets(sets_name)
        self._create_path_txt(yolo_path)
        self._create_yolo()

    def _create_path_txt(self, yolo_path: str | Path) -> None:
        (Path(yolo_path) / "train.txt").touch()
        (Path(yolo_path) / "val.txt").touch()

    def _get_im_files(self, img_dir_name: str) -> list[str]:
        files = glob.glob(f"{self.voc_path}//{img_dir_name}//**//*.*", recursive=True)
        im_files = [f for f in files if f.split(".")[-1].lower() in IMG_FORMATS]
        return check_im_files(im_files)

    def _get_classes_name(self) -> dict[str, int]:
        images_path = Path(self.im_files[0]).parent.parent
        fs = glob.glob(str(images_path / "**"))
        names = [Path(f).name for f in fs]
        return {v.lower(): k for k, v in enumerate(sorted(names))}

    def _get_label_files(
        self, img_dn: str, label_dn: str, suffix: str
    ) -> list[str]:
        label_files: list[str] = []
        fs = copy.copy(self.im_files)
        for im_file in fs:
            label_file = img2label_path(im_file, img_dn, label_dn, suffix)
            if Path(label_file).exists():
                label_files.append(label_file)
            else:
                self.im_files.remove(im_file)
        return label_files

    def _get_sets(self, sets_name: str) -> tuple[list[str], list[str], list[str]]:
        f = Path(self.voc_path) / sets_name
        sets = glob.glob(str(f / "**"), recursive=True)
        train_files = copy.copy(self.im_files)
        val_files: list[str] = []
        test_files: list[str] = []
        for s in sets:
            s = Path(s)
            if s.suffix == ".txt":
                if s.stem == "trainval":
                    continue
                with open(s) as fh:
                    content = fh.read().strip().splitlines()
                    parent = str(s.parent) + os.sep
                    ims = [
                        x.replace("./", parent) if x.startswith("./") else x
                        for x in content
                    ]
                    ims = [x for x in ims if x in self.im_files]
                    if s.stem == "train":
                        train_files.clear()
                        train_files += ims
                    elif s.stem == "val":
                        val_files += ims
                    elif s.stem == "test":
                        test_files += ims
        return train_files, val_files, test_files

    def _xml2txt(self, xml_p: str, label_p: str | Path) -> None:
        annotation = ET.parse(xml_p)
        root = annotation.getroot()
        file_name = root.find("filename").text  # type: ignore[union-attr]
        if file_name.split(".")[0] != Path(label_p).stem:
            LOGGER.warning(f"{xml_p} 中文件名称 {file_name} 与标签 {label_p} 不对应")
            return
        is_segmented = bool(int(root.find("segmented").text))  # type: ignore[union-attr]
        if is_segmented:
            LOGGER.warning(f"{xml_p} 为分割数据，暂不支持转 YOLO")
            return
        objects = root.findall("object")
        size = root.find("size")
        img_w = float(size.find("width").text)  # type: ignore[union-attr]
        img_h = float(size.find("height").text)  # type: ignore[union-attr]
        for obj in objects:
            cls_name = obj.find("name").text  # type: ignore[union-attr]
            assert cls_name in self.names, f"现有种类不存在 {cls_name}"
            cls = self.names[cls_name.lower()]
            box = obj.find("bndbox")
            x1 = float(box.find("xmin").text)  # type: ignore[union-attr]
            y1 = float(box.find("ymin").text)  # type: ignore[union-attr]
            x2 = float(box.find("xmax").text)  # type: ignore[union-attr]
            y2 = float(box.find("ymax").text)  # type: ignore[union-attr]
            box_t = torch.Tensor([x1, y1, x2, y2])
            if max(box_t) > 1:
                box_t[0] /= img_w
                box_t[1] /= img_h
                box_t[2] /= img_w
                box_t[3] /= img_h
            xywh = xyxy2xywh(box_t)
            with open(label_p, "a") as f:
                f.write(("%g " * 5).rstrip() % (cls, *xywh.view(-1)) + "\n")

    def _file_save_to_txt(self, im_file: str, train_val_test: str) -> None:
        im_file = str(Path(im_file))
        yolo = str(Path(self.yolo_path))
        al_p = im_file.replace(yolo, "")
        al_p = "." + al_p.replace("\\", "/")
        txt_p = Path(yolo) / f"{train_val_test}.txt"
        with open(txt_p, "a") as f:
            f.write(al_p + "\n")

    def _write(self, files: tuple) -> str:
        im_file, label_file, yolo_train, yolo_val, yolo_test, sa, sp = files
        if im_file in self.train_files:
            yolo_im_path = yolo_train
            train_val_test = "train"
        elif im_file in self.val_files:
            yolo_im_path = yolo_val
            train_val_test = "val"
        else:
            yolo_im_path = yolo_test
            train_val_test = "test"
        yolo_label_path = (
            Path(str(yolo_train).replace(sa, sp)) / (Path(label_file).stem + ".txt")
        )
        Path(yolo_im_path).mkdir(parents=True, exist_ok=True)
        Path(yolo_label_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(im_file, yolo_im_path)
        self._xml2txt(label_file, yolo_label_path)
        new_im_file = str(Path(yolo_im_path) / Path(im_file).name)
        self._file_save_to_txt(new_im_file, train_val_test)
        return im_file

    def _create_yolo(self) -> None:
        yolo_train = Path(self.yolo_path) / "images" / "train"
        yolo_val = Path(self.yolo_path) / "images" / "val"
        yolo_test = Path(self.yolo_path) / "images" / "test"
        sa, sp = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
        PROGRESS_BAR.start("VOC2YOLO", "开始转换", [0, len(self.im_files)], True)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                self._write,
                iterable=zip(
                    self.im_files,
                    self.label_files,
                    repeat(yolo_train),
                    repeat(yolo_val),
                    repeat(yolo_test),
                    repeat(sa),
                    repeat(sp),
                ),
            )
            for i, im_file in enumerate(results):
                PROGRESS_BAR.setValue(i + 1, f"转换中...{im_file}")
                if PROGRESS_BAR.isStop():
                    raise ProcessLookupError("Interrupt: VOC 转 YOLO 中断成功")
        data = {
            "names": list(self.names.keys()),
            "train": "train.txt",
            "val": "val.txt",
            "path": self.yolo_path,
        }
        if self.test_files:
            data.pop("val")
            data["test"] = "test.txt"
        write_yaml(self.yolo_path + "\\dataset.yaml", data)
        PROGRESS_BAR.setValue(i + 1, "转换完成！")


# ── COCO → YOLO ──────────────────────────────────────────────


class COCO2YOLO:
    """COCO JSON 格式转换为 YOLO TXT 格式。"""

    def __call__(
        self,
        coco_path: str | Path,
        yolo_path: str | Path,
        train_img_dn: str = "train2017",
        val_img_dn: str = "val2017",
        label_dn: str = "annotations",
        label_type: str = "instances",
        task: str = "detect",
        suffix: str = ".json",
    ) -> None:
        self.coco_path = coco_path
        self.yolo_path = str(yolo_path)

        train_files = self._get_im_files(train_img_dn)
        train_annotations = self._get_annotations(label_dn, label_type, train_img_dn, suffix)
        train_id_files, train_id_sizes = self._get_images(
            train_annotations["images"], train_img_dn, train_files
        )
        names = self._get_classes_name(train_annotations["categories"])
        train_labels = self._get_labels(
            train_annotations, task, train_id_files, train_id_sizes
        )
        self._create_yolo(
            Path(yolo_path) / "images" / "train",
            train_labels,
            str(yolo_path) + "//train.txt",
        )

        val_files = self._get_im_files(val_img_dn)
        if val_files:
            val_annotations = self._get_annotations(
                label_dn, label_type, val_img_dn, suffix
            )
            val_id_files, val_id_sizes = self._get_images(
                val_annotations["images"], val_img_dn, val_files
            )
            val_labels = self._get_labels(val_annotations, task, val_id_files, val_id_sizes)
            self._create_yolo(
                Path(yolo_path) / "images" / "val",
                val_labels,
                str(yolo_path) + "//val.txt",
            )

        self._build_data(names, yolo_path)

    def _get_im_files(self, dir_name: str) -> list[str]:
        files = glob.glob(f"{self.coco_path}//{dir_name}//*.*", recursive=True)
        im_files = [str(Path(f)) for f in files if f.split(".")[-1].lower() in IMG_FORMATS]
        return check_im_files(im_files)

    def _get_annotations(
        self, label_dir_name: str, label_type: str, train_val: str, suffix: str
    ) -> dict:
        label_p = (
            Path(self.coco_path) / label_dir_name / f"{label_type}_{train_val}{suffix}"
        )
        with open(label_p) as f:
            return json.load(f)

    def _get_images(
        self, images: list[dict], img_dn: str, exist_files: list[str]
    ) -> tuple[dict, dict]:
        id_files: dict[int, str] = {}
        id_sizes: dict[int, tuple[int, int]] = {}
        for image in images:
            p = str(Path(self.coco_path) / img_dn / image["file_name"])
            if p not in exist_files:
                LOGGER.warning(f"图像 {p} 不存在")
                continue
            img_id = image["id"]  # type: ignore[assignment]
            id_files[img_id] = p
            id_sizes[img_id] = (image["width"], image["height"])
        return id_files, id_sizes

    @staticmethod
    def _get_classes_name(categories: list[dict]) -> dict[int, str]:
        return {category["id"]: category["name"] for category in categories}

    @staticmethod
    def _get_labels(
        annotations: list[dict],
        task: str,
        id_files: dict[int, str],
        id_sizes: dict[int, tuple[int, int]],
    ) -> dict:
        labels: dict[int, list] = {}
        for annotation in annotations:
            assert not annotation["iscrowd"], "不支持 RLE 格式的分割数据"
            if task == "segment":
                assert len(annotation["segmentation"]) > 0, (
                    f"标签 {annotation['id']} 不存在分割数据"
                )
            if annotation["image_id"] not in id_files:
                LOGGER.warning(f"图像 {annotation['image_id']} 不存在 images 标签中")
                continue
            img_id: int = annotation["image_id"]
            box = annotation["bbox"]
            segment = annotation["segmentation"][0]
            cls = [annotation["category_id"]]
            im_file = id_files[img_id]
            w, h = id_sizes[img_id]
            instance = [box] if task == "detect" else [segment]

            if labels.get(img_id, None) is None:
                labels[img_id] = [im_file, (w, h), cls, instance]
            else:
                labels[img_id][2].extend(cls)
                labels[img_id][3].extend(instance)
        return labels

    def _write(self, label_mes: tuple) -> str:
        (id_, label), yolo_img_path, yolo_label_path, path_txt = label_mes
        im_file, (w, h), classes, instances = label
        instances = np.array(instances, dtype=np.float32)
        if len(instances) and instances.max() > 1:
            n = len(instances)
            arr_inst = instances.reshape(n, -1, 2)
            arr_inst[..., 0] /= w
            arr_inst[..., 1] /= h
            instances = arr_inst.reshape(n, -1)
        lines = []
        for cls, inst in zip(classes, instances):
            line = ("%g " * (len(inst) + 1)).rstrip() % (cls, *(inst.reshape(-1)))
            lines.append(line)
        label_path = yolo_label_path / (Path(im_file).stem + ".txt")
        with open(label_path, "a") as f:
            f.writelines(line + "\n" for line in lines)
        shutil.copy(im_file, yolo_img_path)
        new_im_file = str(Path(yolo_img_path) / Path(im_file).name)
        self._file_save_to_txt(new_im_file, path_txt)
        return new_im_file

    @staticmethod
    def _file_save_to_txt(im_file: str, path_txt: str) -> None:
        yolo_path = str(Path(path_txt).parent)
        al_p = im_file.replace(yolo_path, "")
        al_p = "." + al_p.replace("\\", "/")
        with open(path_txt, "a") as f:
            f.write(al_p + "\n")

    def _create_yolo(
        self,
        yolo_img_path: Path,
        labels: dict,
        path_txt: str,
    ) -> None:
        yolo_img_path.mkdir(parents=True, exist_ok=True)
        sa, sp = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
        yolo_label_path = Path(str(yolo_img_path).replace(sa, sp))
        if not yolo_label_path.exists():
            yolo_label_path.mkdir(parents=True, exist_ok=True)
        else:
            fs = glob.glob(str(yolo_label_path / "*.txt"))
            if fs:
                shutil.rmtree(yolo_label_path, True)

        PROGRESS_BAR.start("COCO2YOLO", "开始转换", [0, len(labels)], True)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                self._write,
                iterable=zip(
                    labels.items(),
                    repeat(yolo_img_path),
                    repeat(yolo_label_path),
                    repeat(path_txt),
                ),
            )
            for i, im_file in enumerate(results):
                PROGRESS_BAR.setValue(i + 1, "转换中..." + str(im_file))
                if PROGRESS_BAR.isStop():
                    raise ProcessLookupError("Interrupt: COCO 转 YOLO 中断成功")

    @staticmethod
    def _build_data(names: dict[int, str], yolo_path: str | Path) -> None:
        data = {
            "names": list(names.values()),
            "path": str(yolo_path),
            "train": "train.txt",
            "val": "val.txt",
        }
        write_yaml(Path(yolo_path) / "data.yaml", data)


# ── PNG → YOLO ───────────────────────────────────────────────


class PNG2YOLO:
    """PNG 掩码格式转换为 YOLO TXT 格式。"""

    def __call__(
        self,
        seg_train_p: str | Path,
        seg_val_p: str | Path | None,
        seg_suffix: str,
        ori_train_p: str | Path,
        ori_val_p: str | Path | None,
        ori_suffix: str,
        yolo_p: str | Path,
    ) -> None:
        yolo_p = str(yolo_p)
        for p in [Path(yolo_p) / "train.txt", Path(yolo_p) / "val.txt"]:
            p.touch()
        data: dict = {"names": [], "train": "train.txt", "val": "val.txt", "path": yolo_p}

        assert seg_train_p and Path(seg_train_p).exists(), "训练集分割路径不存在"
        assert ori_train_p and Path(ori_train_p).exists(), "训练集原始图像路径不存在"

        train_cls_dirs = glob.glob(f"{seg_train_p}//**")
        names: list[str] = []
        for i, train_dir in enumerate(train_cls_dirs):
            cls_name = Path(train_dir).name
            seg_train_imfiles = glob.glob(f"{train_dir}//**//*.{seg_suffix}", recursive=True)
            seg_train_imfiles = check_im_files(seg_train_imfiles)
            ori_train_imfiles = glob.glob(f"{train_dir}//**//*.{ori_suffix}", recursive=True)
            ori_train_imfiles = check_im_files(ori_train_imfiles)
            seg_train_imfiles, ori_train_imfiles = self._check_seg_and_ori(
                seg_train_imfiles, ori_train_imfiles
            )
            segments = self._get_segments(seg_train_imfiles)
            self._to_yolo("train", i, ori_train_imfiles, segments, yolo_p)
            names.append(cls_name)
        data["names"] = names
        write_yaml(f"{yolo_p}//dataset.yaml", data)

        if seg_val_p and Path(seg_val_p).exists() and ori_val_p and Path(ori_val_p).exists():
            val_cls_dirs = glob.glob(f"{seg_val_p}//**")
            for i, val_dir in enumerate(val_cls_dirs):
                cls_name = Path(val_dir).name
                assert cls_name in names, f"验证集存在训练集不存在的种类 {cls_name}"
                seg_val_imfiles = glob.glob(f"{val_dir}//*.{seg_suffix}", recursive=True)
                seg_val_imfiles = check_im_files(seg_val_imfiles)
                ori_val_imfiles = glob.glob(f"{val_dir}//*.{ori_suffix}", recursive=True)
                ori_val_imfiles = check_im_files(ori_val_imfiles)
                seg_val_imfiles, ori_val_imfiles = self._check_seg_and_ori(
                    seg_val_imfiles, ori_val_imfiles
                )
                segments = self._get_segments(seg_val_imfiles)
                self._to_yolo("val", i, ori_val_imfiles, segments, yolo_p)

        PROGRESS_BAR.close()

    @staticmethod
    def _check_seg_and_ori(
        seg_imfiles: list[str], ori_imfiles: list[str]
    ) -> tuple[list[str], list[str]]:
        seg_names = [Path(f).stem for f in seg_imfiles]
        new_seg_imfiles: list[str] = []
        for i, ori_imfile in enumerate(ori_imfiles):
            ori_name = Path(ori_imfile).stem
            if ori_name not in seg_names:
                ori_imfiles.remove(ori_imfile)
                continue
            new_seg_imfiles.append(seg_imfiles[i])
        return new_seg_imfiles, ori_imfiles

    @staticmethod
    def _get_segments(seg_imfiles: list[str]) -> list[list[np.ndarray]]:
        segments: list[list[np.ndarray]] = []
        for im_file in seg_imfiles:
            mask = cv2_readimg(im_file, cv2.IMREAD_GRAYSCALE)
            segment = mask2segments(mask)
            if len(segment) and segment[0].max() > 1:
                h, w = mask.shape[:2]
                for i, seg in enumerate(segment):
                    seg = seg.reshape(-1, 2)
                    seg[..., 0] /= w
                    seg[..., 1] /= h
                    segment[i] = seg.reshape(-1)
            segments.append(segment)
        return segments

    @staticmethod
    def _to_yolo(
        train_val: str,
        cls: int,
        ori_imfiles: list[str],
        segments: list[list[np.ndarray]],
        yolo_p: str,
    ) -> None:
        PROGRESS_BAR.start(f"Val class{cls}", "Start", [0, len(ori_imfiles)])
        yolo_img_p = f"{yolo_p}//images//{train_val}"
        yolo_label_p = f"{yolo_p}//labels//{train_val}"
        paths = f"{yolo_p}//{train_val}.txt"
        for p in (yolo_img_p, yolo_label_p):
            Path(p).mkdir(parents=True, exist_ok=True)
        for i, (ori_f, segment) in enumerate(zip(ori_imfiles, segments)):
            lines = []
            for seg in segment:
                line = (cls, *seg)
                lines.append(("%g " * len(line)).rstrip() % line)
            shutil.copy(ori_f, yolo_img_p)
            with open(f"{yolo_label_p}//{Path(ori_f).stem}.txt", "w") as f:
                f.writelines(line + "\n" for line in lines)
            with open(paths, "a") as pf:
                pf.write(f".//images//{train_val}//{Path(ori_f).name}\n")
            PROGRESS_BAR.setValue(i + 1, f"种类{cls}: {ori_f}")
