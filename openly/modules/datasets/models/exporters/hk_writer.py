"""海康（HK）cereal JSON 格式数据集导出器。"""

from __future__ import annotations

import json
from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.geometry import (
    ensure_normalized,
    iter_detect_boxes,
    iter_segment_polygons,
)
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class HkExporter(BaseDatasetExporter):
    """导出为海康 cereal JSON（Result/*.json + 同目录图像）。"""

    format_id = "hk"
    supported_tasks = frozenset({"detect", "segment", "yoloe", "semantic", "classify"})

    def __init__(self, project_task: str) -> None:
        super().__init__(project_task)
        self._frames_by_split: dict[str, list[dict]] = {"train": [], "val": []}

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        super().prepare(out_dir, class_names)
        assert self._out_dir is not None
        (self._out_dir / "Result").mkdir(parents=True, exist_ok=True)
        self._frames_by_split = {"train": [], "val": []}

    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        assert self._out_dir is not None
        split = info.train_val if info.train_val in ("train", "val") else "train"
        src = Path(src_image)
        dst_img = self._out_dir / src.name
        self.copy_image(src, dst_img)
        self._track(dst_img)

        ensure_normalized(instances, info.height, info.width)
        targets: list[dict] = []

        if self.project_task == "classify":
            cls_id = instances.classify_cls
            if cls_id < 0:
                raw = (info.classes or "").rstrip(",")
                if raw.isdigit():
                    cls_id = int(raw)
                elif raw in self._class_names:
                    cls_id = self._class_names.index(raw)
            if 0 <= cls_id < len(self._class_names):
                targets.append(self._make_target(self._class_names[cls_id], vertices=None))
        elif self.project_task in ("segment", "yoloe", "semantic"):
            polys = iter_segment_polygons(instances)
            if polys:
                for cls_id, flat in polys:
                    name = self._cls_name(cls_id)
                    verts = [
                        {"fX": flat[i], "fY": flat[i + 1]}
                        for i in range(0, len(flat), 2)
                    ]
                    targets.append(self._make_target(name, verts))
            else:
                # 无多边形时回退为检测框
                for cls_id, cx, cy, bw, bh in iter_detect_boxes(instances):
                    targets.append(self._make_target(
                        self._cls_name(cls_id), self._box_vertices(cx, cy, bw, bh),
                    ))
        else:
            for cls_id, cx, cy, bw, bh in iter_detect_boxes(instances):
                targets.append(self._make_target(
                    self._cls_name(cls_id), self._box_vertices(cx, cy, bw, bh),
                ))

        self._frames_by_split[split].append({
            "key": src.name,
            "value": {
                "FrameName": src.name,
                "mapTargets": [{"value": t} for t in targets],
            },
        })

    def finalize(self) -> None:
        assert self._out_dir is not None
        for split, frames in self._frames_by_split.items():
            if not frames:
                continue
            data = {
                "calibInfo": {
                    "VideoChannels": [{
                        "VideoInfo": {
                            "FilePath": "",
                            "mapFrameInfos": frames,
                        },
                    }],
                },
            }
            path = self._out_dir / "Result" / f"{split}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            self._track(path)

    def _cls_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self._class_names):
            return self._class_names[cls_id]
        return str(cls_id)

    @staticmethod
    def _box_vertices(
        cx: float, cy: float, bw: float, bh: float,
    ) -> list[dict]:
        x1, y1 = cx - bw / 2, cy - bh / 2
        x2, y2 = cx + bw / 2, cy + bh / 2
        return [
            {"fX": x1, "fY": y1},
            {"fX": x2, "fY": y1},
            {"fX": x2, "fY": y2},
            {"fX": x1, "fY": y2},
        ]

    @staticmethod
    def _make_target(cls_name: str, vertices: list[dict] | None) -> dict:
        target: dict = {
            "PropertyPages": [{"PropertyPageDescript": cls_name}],
        }
        if vertices:
            target["Vertex"] = vertices
        return target
