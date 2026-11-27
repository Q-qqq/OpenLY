"""海康 VisionMaster（MVBTORCH V4.0）数据集解析器。

目录结构::

    root/
      dataset.json          # 种类、图像清单、train/val
      <image>.Bmp           # 原图，与标注 JSON 同名同目录
      <image>.json          # 该图的标注列表（绝对像素 bbox / 多边形）
      FlawLabelList.txt     # 种类表（含系统类）
      label_color.txt
      data/                 # 掩码缓存，导入时不读取
"""

from __future__ import annotations

import json
from pathlib import Path

from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.types import (
    ParsedDataset,
    ParsedItem,
    ParsedLabel,
)
from openly.share import IMG_FORMATS, LOGGER

# 海康内置类，不作为项目种类导入
_SYSTEM_LABELS = frozenset({"background", "hard_background", "ignore"})
# 根目录下不是单图标注的 JSON
_META_JSON_NAMES = frozenset({"dataset.json", "labelfiltering.json"})


class HkParser(BaseDatasetParser):
    """解析海康 VisionMaster 导出的数据集。

    标注几何：

    - detect：``bbox`` ``[x, y, w, h]`` 绝对像素 → 归一化 xywh
    - segment / semantic：``segmentation`` 绝对像素多边形 → 归一化扁平坐标
    - classify：仅有类名、没有框和多边形时作为整图类别
    """

    format_id = "hk"
    supported_tasks = frozenset({"detect", "segment", "yoloe", "semantic", "classify"})

    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析海康数据集。

        Args:
            dataset_path: 含 ``dataset.json`` 与图像的目录。

        Returns:
            ``ParsedDataset``。
        """
        self.check_task_compatible()
        root = Path(dataset_path).resolve()
        if not root.is_dir():
            raise ValueError(f"路径不存在或不是目录：{root}")

        index = self._load_index(root)
        if index is not None:
            classes, cat_id_to_idx = self._classes_from_index(index)
            items = self._parse_indexed(root, index, classes, cat_id_to_idx)
        else:
            classes, items = self._parse_sidecars(root)

        if not classes:
            raise ValueError(f"海康数据集中未找到种类 path={root}")
        if not items:
            raise ValueError(f"海康数据集中未找到可导入图像 path={root}")

        return self.finalize(ParsedDataset(
            classes=classes,
            items=items,
            format=self.format_id,
            path=str(root),
        ))

    def _load_index(self, root: Path) -> dict | None:
        """读取 ``dataset.json``。不存在或不是索引时返回 None。"""
        path = root / "dataset.json"
        if not path.is_file():
            LOGGER.warning(f"海康 dataset.json 不存在 path={path}，改为按同名 JSON 配对")
            return None
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            LOGGER.exception(f"读取海康 dataset.json 失败 path={path}")
            raise ValueError(f"无法读取海康 dataset.json：{path}") from None
        if not isinstance(data, dict) or "images" not in data:
            LOGGER.warning(f"海康 dataset.json 缺少 images path={path}，改为按同名 JSON 配对")
            return None
        return data

    @staticmethod
    def _system_names(data: dict) -> set[str]:
        """系统类名：内置名 + LabelLists 里标记为系统类的名称。"""
        names = set(_SYSTEM_LABELS)
        for item in data.get("LabelLists") or []:
            if isinstance(item, dict) and item.get("IsSystemLabel"):
                label = str(item.get("LabelName") or "").strip()
                if label:
                    names.add(label)
        return names

    def _classes_from_index(self, data: dict) -> tuple[list[str], dict[int, int]]:
        """按 categories 的 id 顺序建立种类，跳过系统类。"""
        system = self._system_names(data)
        classes: list[str] = []
        cat_id_to_idx: dict[int, int] = {}
        categories = [
            c for c in (data.get("categories") or [])
            if isinstance(c, dict) and str(c.get("name") or "").strip() not in system
        ]
        categories.sort(key=lambda c: int(c.get("id") or 0))
        for cat in categories:
            name = str(cat.get("name") or "").strip()
            if not name:
                continue
            if name not in classes:
                classes.append(name)
            try:
                cat_id = int(cat["id"])
            except (KeyError, TypeError, ValueError):
                continue
            cat_id_to_idx[cat_id] = classes.index(name)
        return classes, cat_id_to_idx

    def _parse_indexed(
        self,
        root: Path,
        index: dict,
        classes: list[str],
        cat_id_to_idx: dict[int, int],
    ) -> list[ParsedItem]:
        """按 dataset.json 的图像清单解析。"""
        name_to_idx = {n: i for i, n in enumerate(classes)}
        items: list[ParsedItem] = []
        for entry in index.get("images") or []:
            if not isinstance(entry, dict):
                continue
            file_name = str(entry.get("file_name") or "").strip()
            if not file_name:
                continue
            im_path = self._resolve_image(root, file_name)
            if im_path is None:
                LOGGER.warning(f"海康图像不存在 file={file_name} root={root}")
                continue
            width = int(entry.get("width") or 0)
            height = int(entry.get("height") or 0)
            if width <= 0 or height <= 0:
                width, height = self._read_image_size(im_path)
            split = self._split_of(str(entry.get("image_type") or "train"))
            item = ParsedItem(path=str(im_path), split=split, labels=[])
            anns = self._load_ann_list(im_path.with_suffix(".json"))
            self._fill_labels(
                item, anns, classes, name_to_idx, cat_id_to_idx, width, height,
            )
            items.append(item)
        return items

    def _parse_sidecars(self, root: Path) -> tuple[list[str], list[ParsedItem]]:
        """没有 dataset.json 时，用根目录图像与同名 JSON 配对。"""
        classes: list[str] = []
        name_to_idx: dict[str, int] = {}
        items: list[ParsedItem] = []
        images = [
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lstrip(".").lower() in IMG_FORMATS
        ]
        for im_path in sorted(images, key=lambda p: p.name.lower()):
            width, height = self._read_image_size(im_path)
            item = ParsedItem(path=str(im_path.resolve()), split="train", labels=[])
            anns = self._load_ann_list(im_path.with_suffix(".json"))
            self._fill_labels(
                item, anns, classes, name_to_idx, {}, width, height,
            )
            items.append(item)
        return classes, items

    def _fill_labels(
        self,
        item: ParsedItem,
        anns: list[dict],
        classes: list[str],
        name_to_idx: dict[str, int],
        cat_id_to_idx: dict[int, int],
        width: int,
        height: int,
    ) -> None:
        """把单图标注写入 ``item``，并按出现顺序补齐未知种类。"""
        is_classify = self.project_task == "classify"
        want_poly = self.project_task in ("segment", "yoloe", "semantic")
        for ann in anns:
            if not isinstance(ann, dict) or ann.get("iscrowd"):
                continue
            cls_idx = self._class_index(ann, classes, name_to_idx, cat_id_to_idx)
            if cls_idx is None:
                continue
            if is_classify and not self._has_geometry(ann):
                if item.class_idx < 0:
                    item.class_idx = cls_idx
                item.labels.append(ParsedLabel(cls_idx=cls_idx, coords=[]))
                continue
            coords = self._to_coords(ann, width, height, want_poly)
            if coords is None:
                continue
            item.labels.append(ParsedLabel(cls_idx=cls_idx, coords=coords))

    @staticmethod
    def _class_index(
        ann: dict,
        classes: list[str],
        name_to_idx: dict[str, int],
        cat_id_to_idx: dict[int, int],
    ) -> int | None:
        """解析标注所属种类。系统类返回 None。"""
        label = str(ann.get("labelname") or "").strip()
        if label in _SYSTEM_LABELS:
            return None
        if label and label in name_to_idx:
            return name_to_idx[label]
        cat_id = ann.get("category_id")
        if cat_id is not None:
            try:
                idx = cat_id_to_idx.get(int(cat_id))
            except (TypeError, ValueError):
                idx = None
            if idx is not None:
                return idx
        if not label:
            return None
        name_to_idx[label] = len(classes)
        classes.append(label)
        return name_to_idx[label]

    def _to_coords(
        self, ann: dict, width: int, height: int, want_poly: bool,
    ) -> list[float] | None:
        """标注转归一化坐标。尺寸无效时返回 None。"""
        if width <= 0 or height <= 0:
            return None
        if want_poly:
            poly = self._polygon(ann)
            if poly is not None and self._has_area(poly):
                coords: list[float] = []
                for i in range(0, len(poly) - 1, 2):
                    coords.append(float(poly[i]) / width)
                    coords.append(float(poly[i + 1]) / height)
                if len(coords) >= 6:
                    return coords
            box = self._bbox_xywh(ann)
            if box is None:
                return None
            x, y, bw, bh = box
            x2, y2 = x + bw, y + bh
            return [
                x / width, y / height,
                x2 / width, y / height,
                x2 / width, y2 / height,
                x / width, y2 / height,
            ]
        box = self._bbox_xywh(ann)
        if box is None:
            return None
        x, y, bw, bh = box
        return [
            (x + bw / 2) / width,
            (y + bh / 2) / height,
            bw / width,
            bh / height,
        ]

    @staticmethod
    def _polygon(ann: dict) -> list[float] | None:
        """取第一条多边形（绝对像素扁平坐标）。"""
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or not seg or not isinstance(seg[0], list):
            return None
        poly = seg[0]
        if len(poly) < 6:
            return None
        return [float(v) for v in poly]

    @staticmethod
    def _has_area(poly: list[float]) -> bool:
        """多边形在 x、y 方向都有跨度。零面积的扁线不当作标注。"""
        xs = poly[0::2]
        ys = poly[1::2]
        return max(xs) - min(xs) > 0 and max(ys) - min(ys) > 0

    @classmethod
    def _bbox_xywh(cls, ann: dict) -> tuple[float, float, float, float] | None:
        """绝对像素 ``[x, y, w, h]``。bbox 缺失时从多边形外接矩形回退。"""
        bbox = ann.get("bbox")
        if isinstance(bbox, list) and len(bbox) >= 4:
            x, y, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if bw > 0 and bh > 0:
                return x, y, bw, bh
        poly = cls._polygon(ann)
        if poly is None:
            return None
        xs = poly[0::2]
        ys = poly[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2 - x1, y2 - y1

    @classmethod
    def _has_geometry(cls, ann: dict) -> bool:
        """标注里是否真有框或多边形。"""
        return cls._bbox_xywh(ann) is not None

    @staticmethod
    def _load_ann_list(path: Path) -> list[dict]:
        """读取单图标注 JSON（列表）。缺失或损坏时返回空列表。"""
        if path.name.lower() in _META_JSON_NAMES or not path.is_file():
            return []
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
        except Exception:
            LOGGER.exception(f"读取海康标注 JSON 失败 path={path}")
            return []
        if not isinstance(data, list):
            LOGGER.warning(f"海康标注 JSON 不是列表 path={path}")
            return []
        return data

    @staticmethod
    def _resolve_image(root: Path, file_name: str) -> Path | None:
        """在数据集根目录解析图像（不进入 data/）。"""
        direct = root / file_name
        if direct.is_file():
            return direct.resolve()
        target = Path(file_name).name.lower()
        for p in root.iterdir():
            if p.is_file() and p.name.lower() == target:
                return p.resolve()
        return None

    @staticmethod
    def _read_image_size(path: Path) -> tuple[int, int]:
        """dataset.json 未给尺寸时从图像读取。失败返回 (0, 0)。"""
        try:
            import cv2
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        except Exception:
            LOGGER.exception(f"读取海康图像尺寸失败 path={path}")
            return 0, 0
        if image is None:
            LOGGER.warning(f"海康图像无法解码 path={path}")
            return 0, 0
        return int(image.shape[1]), int(image.shape[0])

    @staticmethod
    def _split_of(image_type: str) -> str:
        """``image_type`` → train / val / not_train。"""
        name = image_type.strip().lower()
        if name in {"val", "valid", "validation", "test"}:
            return "val"
        if name in {"not_train", "none", "unassigned"}:
            return "not_train"
        return "train"
