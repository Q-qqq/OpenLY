"""PNG 掩码格式数据集导出器。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.geometry import (
    ensure_normalized,
    iter_segment_polygons,
)
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class PngExporter(BaseDatasetExporter):
    """导出为按种类分子目录的 PNG 掩码 + 旁路原图。"""

    format_id = "png"
    supported_tasks = frozenset({"segment", "yoloe", "semantic"})

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        super().prepare(out_dir, class_names)
        assert self._out_dir is not None
        for split in ("train", "val"):
            for name in self._class_names:
                (self._out_dir / split / name).mkdir(parents=True, exist_ok=True)

    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        assert self._out_dir is not None
        split = info.train_val if info.train_val in ("train", "val") else "train"
        src = Path(src_image)
        ensure_normalized(instances, info.height, info.width)
        w, h = info.width, info.height
        if w <= 0 or h <= 0:
            return

        # 按类聚合掩码
        masks: dict[int, np.ndarray] = {}
        for cls_id, flat in iter_segment_polygons(instances):
            abs_pts = []
            for i in range(0, len(flat), 2):
                abs_pts.append([flat[i] * w, flat[i + 1] * h])
            if len(abs_pts) < 3:
                continue
            if cls_id not in masks:
                masks[cls_id] = np.zeros((h, w), dtype=np.uint8)
            pts = np.array(abs_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(masks[cls_id], [pts], 255)

        # 无分割时仍拷贝原图到第一个类（或 _unlabeled）以便结构完整
        if not masks:
            cls_name = self._class_names[0] if self._class_names else "_unlabeled"
            dst_img = self._out_dir / split / cls_name / src.name
            self.copy_image(src, dst_img)
            self._track(dst_img)
            return

        written_img = False
        for cls_id, mask in masks.items():
            cls_name = (
                self._class_names[cls_id]
                if 0 <= cls_id < len(self._class_names)
                else f"class_{cls_id}"
            )
            cls_dir = self._out_dir / split / cls_name
            if not written_img:
                dst_img = cls_dir / src.name
                self.copy_image(src, dst_img)
                self._track(dst_img)
                written_img = True
            mask_path = cls_dir / f"{src.stem}.png"
            cv2.imwrite(str(mask_path), mask)
            self._track(mask_path)
