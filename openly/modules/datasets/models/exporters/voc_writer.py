"""VOC XML 格式数据集导出器。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.geometry import (
    box_to_abs_xyxy,
    ensure_normalized,
    iter_detect_boxes,
)
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class VocExporter(BaseDatasetExporter):
    """导出为 Pascal VOC（JPEGImages + Annotations + ImageSets）。"""

    format_id = "voc"
    supported_tasks = frozenset({"detect", "obb", "pose"})

    def __init__(self, project_task: str) -> None:
        super().__init__(project_task)
        self._split_stems: dict[str, list[str]] = {"train": [], "val": []}

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        super().prepare(out_dir, class_names)
        assert self._out_dir is not None
        (self._out_dir / "JPEGImages").mkdir(parents=True, exist_ok=True)
        (self._out_dir / "Annotations").mkdir(parents=True, exist_ok=True)
        (self._out_dir / "ImageSets" / "Main").mkdir(parents=True, exist_ok=True)
        self._split_stems = {"train": [], "val": []}

    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        assert self._out_dir is not None
        split = info.train_val if info.train_val in ("train", "val") else "train"
        src = Path(src_image)
        dst_img = self._out_dir / "JPEGImages" / src.name
        self.copy_image(src, dst_img)
        self._track(dst_img)

        ensure_normalized(instances, info.height, info.width)
        w, h = info.width, info.height
        stem = src.stem
        self._split_stems[split].append(stem)

        ann = ET.Element("annotation")
        ET.SubElement(ann, "folder").text = "JPEGImages"
        ET.SubElement(ann, "filename").text = src.name
        size = ET.SubElement(ann, "size")
        ET.SubElement(size, "width").text = str(w)
        ET.SubElement(size, "height").text = str(h)
        ET.SubElement(size, "depth").text = "3"

        for cls_id, cx, cy, bw, bh in iter_detect_boxes(instances):
            name = (
                self._class_names[cls_id]
                if 0 <= cls_id < len(self._class_names)
                else str(cls_id)
            )
            x1, y1, x2, y2 = box_to_abs_xyxy(cx, cy, bw, bh, w, h)
            obj = ET.SubElement(ann, "object")
            ET.SubElement(obj, "name").text = name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bnd = ET.SubElement(obj, "bndbox")
            ET.SubElement(bnd, "xmin").text = str(int(round(max(0, x1))))
            ET.SubElement(bnd, "ymin").text = str(int(round(max(0, y1))))
            ET.SubElement(bnd, "xmax").text = str(int(round(min(w, x2))))
            ET.SubElement(bnd, "ymax").text = str(int(round(min(h, y2))))

        xml_path = self._out_dir / "Annotations" / f"{stem}.xml"
        tree = ET.ElementTree(ann)
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)
        self._track(xml_path)

    def finalize(self) -> None:
        assert self._out_dir is not None
        for split, stems in self._split_stems.items():
            path = self._out_dir / "ImageSets" / "Main" / f"{split}.txt"
            with open(path, "w", encoding="utf-8") as f:
                for stem in stems:
                    f.write(f"{stem}\n")
            self._track(path)
