"""YOLO 格式数据集导出器。"""

from __future__ import annotations

from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.geometry import ensure_normalized
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.file_io import write_txt, write_empty_txt, write_yaml
from openly.share.ops.labels import img2label_paths


class YoloExporter(BaseDatasetExporter):
    """导出为 YOLO 目录结构（含 classify ImageFolder）。"""

    format_id = "yolo"
    supported_tasks = frozenset({
        "detect", "segment", "yoloe", "obb", "pose", "keypoints", "classify", "semantic",
    })

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        super().prepare(out_dir, class_names)
        assert self._out_dir is not None
        if self.project_task == "classify":
            for split in ("train", "val"):
                (self._out_dir / split).mkdir(parents=True, exist_ok=True)
        else:
            for split in ("train", "val"):
                (self._out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
                (self._out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        assert self._out_dir is not None
        split = info.train_val if info.train_val in ("train", "val") else "train"
        src = Path(src_image)

        if self.project_task == "classify":
            cls_id = instances.classify_cls
            if cls_id < 0 or cls_id >= len(self._class_names):
                # 回退：从 DB classes 字段解析
                raw = (info.classes or "").rstrip(",")
                if raw.isdigit():
                    cls_id = int(raw)
                elif raw in self._class_names:
                    cls_id = self._class_names.index(raw)
                else:
                    cls_id = 0 if self._class_names else -1
            if cls_id < 0 or not self._class_names:
                cls_name = "_unknown"
            else:
                cls_name = self._class_names[cls_id]
            dst = self._out_dir / split / cls_name / src.name
            self.copy_image(src, dst)
            self._track(dst)
            return

        ensure_normalized(instances, info.height, info.width)
        dst_img = self._out_dir / "images" / split / src.name
        self.copy_image(src, dst_img)
        self._track(dst_img)

        label_file = Path(img2label_paths([str(dst_img)])[0])
        label_file.parent.mkdir(parents=True, exist_ok=True)
        lines = instances.get_yolo_data()
        if lines:
            write_txt(label_file, [list(line) for line in lines])
        else:
            write_empty_txt(label_file)
        self._track(label_file)

    def finalize(self) -> None:
        assert self._out_dir is not None
        if self.project_task == "classify":
            return
        data = {
            "path": str(self._out_dir),
            "train": "images/train",
            "val": "images/val",
            "names": {i: n for i, n in enumerate(self._class_names)},
            "nc": len(self._class_names),
        }
        yaml_path = self._out_dir / "data.yaml"
        write_yaml(yaml_path, data)
        self._track(yaml_path)
