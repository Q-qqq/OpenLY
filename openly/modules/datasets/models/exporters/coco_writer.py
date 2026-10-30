"""COCO JSON 格式数据集导出器。"""

from __future__ import annotations

import json
from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.geometry import (
    box_to_abs_xyxy,
    ensure_normalized,
    iter_detect_boxes,
    iter_segment_polygons,
)
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class CocoExporter(BaseDatasetExporter):
    """导出为 COCO instances JSON + 图像目录。"""

    format_id = "coco"
    supported_tasks = frozenset({"detect", "segment", "yoloe", "obb", "pose"})

    def __init__(self, project_task: str) -> None:
        super().__init__(project_task)
        self._ann_by_split: dict[str, dict] = {}
        self._next_ann_id: dict[str, int] = {}
        self._next_img_id: dict[str, int] = {}

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        super().prepare(out_dir, class_names)
        assert self._out_dir is not None
        (self._out_dir / "annotations").mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            (self._out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            cats = [
                {"id": i + 1, "name": name, "supercategory": "object"}
                for i, name in enumerate(self._class_names)
            ]
            self._ann_by_split[split] = {
                "images": [],
                "annotations": [],
                "categories": cats,
            }
            self._next_ann_id[split] = 1
            self._next_img_id[split] = 1

    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        assert self._out_dir is not None
        split = info.train_val if info.train_val in ("train", "val") else "train"
        src = Path(src_image)
        dst_img = self._out_dir / "images" / split / src.name
        self.copy_image(src, dst_img)
        self._track(dst_img)

        ensure_normalized(instances, info.height, info.width)
        img_id = self._next_img_id[split]
        self._next_img_id[split] = img_id + 1
        w, h = info.width, info.height
        self._ann_by_split[split]["images"].append({
            "id": img_id,
            "file_name": src.name,
            "width": w,
            "height": h,
        })

        if self.project_task in ("segment", "yoloe"):
            for cls_id, flat in iter_segment_polygons(instances):
                abs_poly = []
                for i in range(0, len(flat), 2):
                    abs_poly.append(flat[i] * w)
                    abs_poly.append(flat[i + 1] * h)
                xs = abs_poly[0::2]
                ys = abs_poly[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                ann_id = self._next_ann_id[split]
                self._next_ann_id[split] = ann_id + 1
                self._ann_by_split[split]["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": max(0.0, (x2 - x1) * (y2 - y1)),
                    "iscrowd": 0,
                    "segmentation": [abs_poly],
                })
        else:
            for cls_id, cx, cy, bw, bh in iter_detect_boxes(instances):
                x1, y1, x2, y2 = box_to_abs_xyxy(cx, cy, bw, bh, w, h)
                ann_id = self._next_ann_id[split]
                self._next_ann_id[split] = ann_id + 1
                self._ann_by_split[split]["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": max(0.0, (x2 - x1) * (y2 - y1)),
                    "iscrowd": 0,
                    "segmentation": [],
                })

    def finalize(self) -> None:
        assert self._out_dir is not None
        for split, data in self._ann_by_split.items():
            path = self._out_dir / "annotations" / f"instances_{split}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            self._track(path)
