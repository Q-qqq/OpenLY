"""COCO JSON 格式外部数据集解析器。"""

from __future__ import annotations

import json
from pathlib import Path

from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.types import (
    ParsedDataset,
    ParsedItem,
    ParsedLabel,
)
from openly.share import LOGGER


class CocoParser(BaseDatasetParser):
    """解析 COCO instances JSON（detect / segment）。"""

    format_id = "coco"
    supported_tasks = frozenset({"detect", "segment", "yoloe", "obb", "pose"})

    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析 COCO 数据集。

        Args:
            dataset_path: COCO 根目录（含 annotations/ 与图像目录）。

        Returns:
            ``ParsedDataset``。
        """
        self.check_task_compatible()
        root = Path(dataset_path).resolve()
        if not root.is_dir():
            raise ValueError(f"路径不存在或不是目录：{root}")

        ann_dir = root / "annotations"
        if not ann_dir.is_dir():
            # 允许直接选 annotations 目录的父级，或根下散落 json
            jsons = list(root.glob("*.json"))
            if not jsons:
                raise ValueError(f"未找到 annotations 目录或 JSON：{root}")
            ann_files = jsons
        else:
            ann_files = sorted(ann_dir.glob("*.json"))
            if not ann_files:
                raise ValueError(f"annotations 目录下无 JSON：{ann_dir}")

        classes: list[str] = []
        cat_id_to_idx: dict[int, int] = {}
        items_by_file: dict[str, ParsedItem] = {}
        has_segmentation = False

        for ann_path in ann_files:
            split = self._infer_split(ann_path.stem)
            try:
                with open(ann_path, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                LOGGER.exception(f"读取 COCO JSON 失败 path={ann_path}")
                raise ValueError(f"无法读取 COCO JSON：{ann_path}") from None

            categories = data.get("categories", [])
            if not classes:
                # 按 id 排序建立稳定种类列表
                sorted_cats = sorted(categories, key=lambda c: c["id"])
                classes = [c["name"] for c in sorted_cats]
                cat_id_to_idx = {c["id"]: i for i, c in enumerate(sorted_cats)}
            else:
                for c in categories:
                    if c["id"] not in cat_id_to_idx:
                        cat_id_to_idx[c["id"]] = len(classes)
                        classes.append(c["name"])

            images = {img["id"]: img for img in data.get("images", [])}
            # 推断图像目录：常见 train2017 / val2017 / images
            img_dir = self._guess_image_dir(root, ann_path.stem, images)

            for ann in data.get("annotations", []):
                if ann.get("iscrowd"):
                    continue
                img_id = ann["image_id"]
                if img_id not in images:
                    continue
                img_info = images[img_id]
                file_name = img_info["file_name"]
                im_path = img_dir / file_name
                if not im_path.exists():
                    # 尝试根下直接找
                    alt = root / file_name
                    if alt.exists():
                        im_path = alt
                    else:
                        LOGGER.warning(f"COCO 图像不存在 file={file_name}")
                        continue

                key = str(im_path.resolve())
                if key not in items_by_file:
                    items_by_file[key] = ParsedItem(path=key, split=split, labels=[])

                cat_id = ann["category_id"]
                if cat_id not in cat_id_to_idx:
                    continue
                cls_idx = cat_id_to_idx[cat_id]
                w, h = float(img_info["width"]), float(img_info["height"])
                if ann.get("segmentation"):
                    has_segmentation = True
                label = self._ann_to_label(ann, cls_idx, w, h)
                if label is not None:
                    items_by_file[key].labels.append(label)

        if not classes:
            raise ValueError(f"COCO 数据集中未找到类别 path={root}")
        if not items_by_file:
            raise ValueError(f"COCO 数据集中未找到可导入图像 path={root}")

        return self.finalize(
            ParsedDataset(
                classes=classes,
                items=list(items_by_file.values()),
                format=self.format_id,
                path=str(root),
            ),
            declared_task="segment" if has_segmentation else "detect",
        )

    def _ann_to_label(
        self, ann: dict, cls_idx: int, img_w: float, img_h: float,
    ) -> ParsedLabel | None:
        """将 COCO annotation 转为 ParsedLabel。"""
        if self.project_task in ("segment", "yoloe") and ann.get("segmentation"):
            seg = ann["segmentation"]
            if not seg or not isinstance(seg[0], list):
                return None
            poly = seg[0]
            coords: list[float] = []
            for i in range(0, len(poly), 2):
                coords.append(poly[i] / img_w)
                coords.append(poly[i + 1] / img_h)
            if len(coords) < 6:
                return None
            return ParsedLabel(cls_idx=cls_idx, coords=coords)

        # detect 默认用 bbox [x, y, w, h] 像素 → YOLO xywh 归一化
        bbox = ann.get("bbox")
        if not bbox or len(bbox) < 4:
            return None
        x, y, bw, bh = bbox
        xc = (x + bw / 2) / img_w
        yc = (y + bh / 2) / img_h
        return ParsedLabel(
            cls_idx=cls_idx,
            coords=[xc, yc, bw / img_w, bh / img_h],
        )

    @staticmethod
    def _infer_split(stem: str) -> str:
        """从 JSON 文件名推断 train/val。"""
        lower = stem.lower()
        if "val" in lower or "valid" in lower:
            return "val"
        if "test" in lower:
            return "val"
        return "train"

    @staticmethod
    def _guess_image_dir(root: Path, stem: str, images: dict) -> Path:
        """猜测图像所在目录。"""
        # instances_train2017 → train2017
        for token in stem.replace("instances_", "").replace("labels_", "").split("_"):
            candidate = root / token
            if candidate.is_dir():
                return candidate
        for name in ("images", "train2017", "val2017", "train", "val"):
            candidate = root / name
            if candidate.is_dir():
                return candidate
        # 用第一张图的路径试探
        if images:
            sample = next(iter(images.values()))["file_name"]
            if "/" in sample or "\\" in sample:
                return root
        return root
