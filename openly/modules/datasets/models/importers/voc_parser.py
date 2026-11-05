"""VOC XML 格式外部数据集解析器。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.types import (
    ParsedDataset,
    ParsedItem,
    ParsedLabel,
)
from openly.share import LOGGER


class VocParser(BaseDatasetParser):
    """解析 Pascal VOC 检测数据集。"""

    format_id = "voc"
    supported_tasks = frozenset({"detect", "obb", "pose"})

    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析 VOC 数据集。

        Args:
            dataset_path: VOC 根目录（含 JPEGImages / Annotations）。

        Returns:
            ``ParsedDataset``。
        """
        self.check_task_compatible()
        root = Path(dataset_path).resolve()
        img_dir = root / "JPEGImages"
        ann_dir = root / "Annotations"
        if not img_dir.is_dir():
            img_dir = root / "images"
        if not ann_dir.is_dir():
            ann_dir = root / "labels"
        if not img_dir.is_dir() or not ann_dir.is_dir():
            raise ValueError(
                f"VOC 结构不完整，需要 JPEGImages/ 与 Annotations/ path={root}"
            )

        xml_files = sorted(ann_dir.glob("*.xml"))
        if not xml_files:
            raise ValueError(f"Annotations 下无 XML：{ann_dir}")

        # 扫描全部种类
        class_set: set[str] = set()
        for xml_p in xml_files:
            try:
                root_el = ET.parse(xml_p).getroot()
            except Exception:
                LOGGER.exception(f"解析 VOC XML 失败 path={xml_p}")
                continue
            for obj in root_el.findall("object"):
                name_el = obj.find("name")
                if name_el is not None and name_el.text:
                    class_set.add(name_el.text.strip())
        if not class_set:
            raise ValueError(f"VOC 标注中未找到种类 path={root}")
        classes = sorted(class_set)
        name_to_idx = {n: i for i, n in enumerate(classes)}

        # 划分
        train_stems, val_stems = self._load_splits(root)
        has_split = bool(train_stems or val_stems)

        items: list[ParsedItem] = []
        for xml_p in xml_files:
            try:
                root_el = ET.parse(xml_p).getroot()
            except Exception:
                continue
            stem = xml_p.stem
            im_path = self._find_image(img_dir, stem, root_el)
            if im_path is None:
                LOGGER.warning(f"VOC 图像不存在 stem={stem}")
                continue

            size = root_el.find("size")
            if size is None:
                continue
            try:
                img_w = float(size.find("width").text)  # type: ignore[union-attr]
                img_h = float(size.find("height").text)  # type: ignore[union-attr]
            except Exception:
                continue
            if img_w <= 0 or img_h <= 0:
                continue

            labels: list[ParsedLabel] = []
            for obj in root_el.findall("object"):
                name_el = obj.find("name")
                box = obj.find("bndbox")
                if name_el is None or box is None or not name_el.text:
                    continue
                cls_name = name_el.text.strip()
                if cls_name not in name_to_idx:
                    continue
                try:
                    x1 = float(box.find("xmin").text)  # type: ignore[union-attr]
                    y1 = float(box.find("ymin").text)  # type: ignore[union-attr]
                    x2 = float(box.find("xmax").text)  # type: ignore[union-attr]
                    y2 = float(box.find("ymax").text)  # type: ignore[union-attr]
                except Exception:
                    continue
                # 支持已归一化的坐标
                if max(x1, y1, x2, y2) > 1.0:
                    x1, x2 = x1 / img_w, x2 / img_w
                    y1, y2 = y1 / img_h, y2 / img_h
                xc = (x1 + x2) / 2
                yc = (y1 + y2) / 2
                bw = abs(x2 - x1)
                bh = abs(y2 - y1)
                labels.append(ParsedLabel(
                    cls_idx=name_to_idx[cls_name],
                    coords=[xc, yc, bw, bh],
                ))

            if has_split:
                if stem in val_stems:
                    split = "val"
                elif stem in train_stems or not train_stems:
                    split = "train"
                else:
                    split = "train"
            else:
                split = "train"

            items.append(ParsedItem(path=str(im_path), split=split, labels=labels))

        if not items:
            raise ValueError(f"VOC 数据集中未找到可导入图像 path={root}")
        return self.finalize(ParsedDataset(
            classes=classes, items=items, format=self.format_id, path=str(root),
        ))

    @staticmethod
    def _load_splits(root: Path) -> tuple[set[str], set[str]]:
        """读取 ImageSets/Main 下的 train/val 列表。"""
        sets_dir = root / "ImageSets" / "Main"
        train_stems: set[str] = set()
        val_stems: set[str] = set()
        if not sets_dir.is_dir():
            return train_stems, val_stems
        for name, target in (("train.txt", train_stems), ("val.txt", val_stems)):
            p = sets_dir / name
            if not p.exists():
                continue
            try:
                text = p.read_text(encoding="utf-8").strip().splitlines()
            except Exception:
                LOGGER.exception(f"读取 VOC 划分文件失败 path={p}")
                continue
            for line in text:
                stem = Path(line.strip().split()[0]).stem
                if stem:
                    target.add(stem)
        return train_stems, val_stems

    @staticmethod
    def _find_image(img_dir: Path, stem: str, root_el: ET.Element) -> Path | None:
        """按 stem 或 XML filename 查找图像。"""
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"):
            p = img_dir / f"{stem}{ext}"
            if p.exists():
                return p.resolve()
        fn_el = root_el.find("filename")
        if fn_el is not None and fn_el.text:
            p = img_dir / fn_el.text.strip()
            if p.exists():
                return p.resolve()
        return None
