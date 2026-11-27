"""海康 VisionMaster（MVBTORCH V4.0）数据集导出器。

写出结构::

    out/
      dataset.json
      FlawLabelList.txt
      label_color.txt
      <image>           # 原图放在根目录
      <image>.json      # 与原图同名的标注列表
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.exporters.base import BaseDatasetExporter
from openly.modules.datasets.models.exporters.geometry import (
    ensure_normalized,
    iter_detect_boxes,
    iter_segment_polygons,
)
from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances

# 用户种类循环用的 ARGB 颜色（与海康 #AARRGGBB 一致）
_USER_COLORS = (
    "#FFED4C67",
    "#FFC57C42",
    "#FF3B8EEA",
    "#FF2EBF6A",
    "#FFE6A23C",
    "#FF9B59B6",
    "#FF1ABC9C",
    "#FFE74C3C",
    "#FF3498DB",
    "#FFF39C12",
)

# 海康固定的三个系统类：(name, color, shortcut, color_value, label_id, is_button)
_SYSTEM_LABELS = (
    ("background", "#FF73F40B", 1, 999, 1, True),
    ("hard_background", "#FFaa6ae3", 2, 128, -1, False),
    ("ignore", "#FFfe8b04", 3, 200, -1, False),
)


class HkExporter(BaseDatasetExporter):
    """导出为海康 VisionMaster 数据集（根目录图像 + 同名 JSON）。"""

    format_id = "hk"
    supported_tasks = frozenset({"detect", "segment", "yoloe", "semantic", "classify"})

    def __init__(self, project_task: str) -> None:
        super().__init__(project_task)
        self._images: list[dict] = []
        self._next_image_id = 1
        self._label_image_count: dict[str, int] = {}

    def prepare(self, out_dir: str | Path, class_names: list[str]) -> None:
        super().prepare(out_dir, class_names)
        self._images = []
        self._next_image_id = 1
        self._label_image_count = {name: 0 for name in self._class_names}

    def write_item(
        self,
        info: ImageInfo,
        src_image: str | Path,
        instances: AnnotationInstances,
    ) -> None:
        assert self._out_dir is not None
        src = Path(src_image)
        dst_img = self._out_dir / src.name
        self.copy_image(src, dst_img)
        self._track(dst_img)

        ensure_normalized(instances, info.height, info.width)
        image_id = self._next_image_id
        self._next_image_id += 1
        split = info.train_val if info.train_val in ("train", "val") else "train"
        anns = self._build_annotations(
            instances, info, image_id, src.name, info.width, info.height,
        )
        ann_path = self._out_dir / f"{src.stem}.json"
        self._write_json(ann_path, anns)
        self._track(ann_path)

        seen: set[str] = set()
        for ann in anns:
            name = str(ann.get("labelname") or "")
            if name and name not in seen:
                seen.add(name)
                self._label_image_count[name] = self._label_image_count.get(name, 0) + 1

        self._images.append({
            "id": image_id,
            "file_name": src.name,
            "height": int(info.height),
            "width": int(info.width),
            "image_type": split,
            "labeled": bool(anns),
            "Marked": False,
            "license": 1,
        })

    def finalize(self) -> None:
        assert self._out_dir is not None
        now = datetime.now()
        dataset = {
            "categories": self._categories(),
            "images": self._images,
            "info": {
                "calib_type": 3,
                "contributor": "OpenLY",
                "date_created": now.strftime("%Y-%m-%d %H:%M:%S"),
                "url": "MVBTORCH_TRAIN_DATA\\V4.0",
                "version": "1.1",
                "year": now.year,
            },
            "licenses": [{"id": 1, "name": "MVB License"}],
            "LabelLists": self._label_lists(),
        }
        index_path = self._out_dir / "dataset.json"
        self._write_json(index_path, dataset)
        self._track(index_path)

        flaw_path = self._out_dir / "FlawLabelList.txt"
        color_path = self._out_dir / "label_color.txt"
        self._write_text(flaw_path, self._flaw_label_lines())
        self._write_text(color_path, self._label_color_lines())
        self._track(flaw_path)
        self._track(color_path)

    def _build_annotations(
        self,
        instances: AnnotationInstances,
        info: ImageInfo,
        image_id: int,
        file_name: str,
        width: int,
        height: int,
    ) -> list[dict]:
        """生成单图标注列表。"""
        if self.project_task == "classify":
            cls_id = self._classify_id(instances, info)
            if cls_id is None:
                return []
            return [self._make_ann(
                ann_id=1,
                image_id=image_id,
                cls_id=cls_id,
                file_name=file_name,
                bbox=[],
                segmentation=[],
                ann_type="classify",
            )]

        anns: list[dict] = []
        if self.project_task in ("segment", "yoloe", "semantic"):
            polys = iter_segment_polygons(instances)
            if polys and width > 0 and height > 0:
                for cls_id, flat in polys:
                    abs_poly: list[float] = []
                    for i in range(0, len(flat), 2):
                        abs_poly.append(flat[i] * width)
                        abs_poly.append(flat[i + 1] * height)
                    xs = abs_poly[0::2]
                    ys = abs_poly[1::2]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                    anns.append(self._make_ann(
                        ann_id=len(anns) + 1,
                        image_id=image_id,
                        cls_id=cls_id,
                        file_name=file_name,
                        bbox=[x1, y1, x2 - x1, y2 - y1],
                        segmentation=[abs_poly],
                        ann_type="polygon",
                    ))
                return anns

        if width <= 0 or height <= 0:
            return anns
        for cls_id, cx, cy, bw, bh in iter_detect_boxes(instances):
            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height
            anns.append(self._make_ann(
                ann_id=len(anns) + 1,
                image_id=image_id,
                cls_id=cls_id,
                file_name=file_name,
                bbox=[x1, y1, x2 - x1, y2 - y1],
                segmentation=[[x1, y1, x2, y1, x2, y2, x1, y2]],
                ann_type="rect",
            ))
        return anns

    def _classify_id(
        self, instances: AnnotationInstances, info: ImageInfo,
    ) -> int | None:
        """分类任务的种类索引。无法解析时返回 None。"""
        cls_id = instances.classify_cls
        if cls_id < 0:
            raw = (info.classes or "").rstrip(",")
            if raw.isdigit():
                cls_id = int(raw)
            elif raw in self._class_names:
                cls_id = self._class_names.index(raw)
        if 0 <= cls_id < len(self._class_names):
            return cls_id
        return None

    def _make_ann(
        self,
        ann_id: int,
        image_id: int,
        cls_id: int,
        file_name: str,
        bbox: list[float],
        segmentation: list,
        ann_type: str,
    ) -> dict:
        """组装一条海康标注。种类 id 从 2 起（1 留给 background）。"""
        area = 0.0
        if len(bbox) >= 4:
            area = max(0.0, float(bbox[2]) * float(bbox[3]))
        return {
            "id": ann_id,
            "image_id": image_id,
            "category_id": cls_id + 2,
            "bbox": bbox,
            "segmentation": segmentation,
            "area": area,
            "iscrowd": 0,
            "type": ann_type,
            "labelname": self._cls_name(cls_id),
            "image_name": file_name,
        }

    def _categories(self) -> list[dict]:
        """dataset.json 的 categories，含 background。"""
        cats = [{
            "id": 1,
            "name": "background",
            "color_value": 255,
            "label_color": "#FF73F40B",
        }]
        for i, name in enumerate(self._class_names):
            cats.append({
                "id": i + 2,
                "name": name,
                "color_value": i + 1,
                "label_color": _USER_COLORS[i % len(_USER_COLORS)],
            })
        return cats

    def _label_lists(self) -> list[dict]:
        """LabelLists：三个系统类 + 项目种类。"""
        items: list[dict] = []
        for name, color, shortcut, color_value, label_id, is_button in _SYSTEM_LABELS:
            items.append(self._label_item(
                name, color, shortcut, color_value, label_id,
                is_system=True, is_button=is_button, nums=0,
            ))
        for i, name in enumerate(self._class_names):
            items.append(self._label_item(
                name,
                _USER_COLORS[i % len(_USER_COLORS)],
                shortcut=i + 4,
                color_value=i + 1,
                label_id=i + 2,
                is_system=False,
                is_button=False,
                nums=self._label_image_count.get(name, 0),
            ))
        return items

    @staticmethod
    def _label_item(
        name: str,
        color: str,
        shortcut: int,
        color_value: int,
        label_id: int,
        is_system: bool,
        is_button: bool,
        nums: int,
    ) -> dict:
        """一条 LabelLists 记录。"""
        return {
            "_LabelSliderValue": 0.5,
            "_IsMarkTotalNumber": False,
            "id": label_id,
            "LabelName": name,
            "LabelColor": color,
            "IsLabelFilter": False,
            "IsPreLabelFilter": False,
            "LabelColorValue": color_value,
            "LabelOpacity": 0.2,
            "LabelShortcutKey": str(shortcut),
            "IsDisplayLabel": True,
            "IsDefaultLabel": False,
            "IsSystemLabel": is_system,
            "IsButtonLabel": is_button,
            "IsVisible": True,
            "LabelSliderValue": 0.5,
            "MarkTotalNumber": 0,
            "IsMarkTotalNumber": False,
            "NumsOfPicture": nums,
        }

    def _flaw_label_lines(self) -> str:
        """FlawLabelList.txt 正文。

        字段：名称:颜色:透明度:快捷键:颜色值:显示:默认:系统:按钮:0:id
        """
        rows: list[str] = []
        for name, color, shortcut, color_value, label_id, is_button in _SYSTEM_LABELS:
            rows.append(
                f"{name}:{color}:0.2:{shortcut}:{color_value}:"
                f"True:False:True:{is_button}:0:{label_id}"
            )
        for i, name in enumerate(self._class_names):
            color = _USER_COLORS[i % len(_USER_COLORS)]
            rows.append(
                f"{name}:{color}:0.2:{i + 4}:{i + 1}:True:False:False:False:0:{i + 2}"
            )
        return "\n".join(rows) + ("\n" if rows else "")

    def _label_color_lines(self) -> str:
        """label_color.txt：``颜色值 名称``，只写项目种类。"""
        rows = [
            f"{i + 1} {name}" for i, name in enumerate(self._class_names)
        ]
        return "\n".join(rows) + ("\n" if rows else "")

    def _cls_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self._class_names):
            return self._class_names[cls_id]
        return str(cls_id)

    @staticmethod
    def _write_json(path: Path, data: dict | list) -> None:
        """写出 JSON。失败时记录日志并继续抛出。"""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            LOGGER.exception(f"写入海康 JSON 失败 path={path}")
            raise

    @staticmethod
    def _write_text(path: Path, text: str) -> None:
        """写出文本。失败时记录日志并继续抛出。"""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except Exception:
            LOGGER.exception(f"写入海康文本失败 path={path}")
            raise
