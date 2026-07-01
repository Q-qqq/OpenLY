"""实例分割任务模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ultralytics.data.utils import img2label_paths

from openly.data.formats.labels import read_label_file
from openly.modules.datasets.contracts.label_data import LabelData
from openly.modules.datasets.models.task_models.yolo import YoloTaskModel


class SegmentTaskModel(YoloTaskModel):
    """实例分割任务模型。"""

    task: str = "segment"

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def _read_label(self, im_file: str, classes: list[str]) -> LabelData:
        """解析实例分割 YOLO .txt 标签。

        每行变长：``cls x1 y1 x2 y2 ...``。
        从多边形顶点计算包围框，segments 保存原始多边形顶点。
        """
        label_file = img2label_paths([im_file])[0]
        if not Path(label_file).exists():
            return LabelData(im_file=im_file, normalized=True, bbox_format="xywh")

        lb = read_label_file(label_file)
        if not lb:
            return LabelData(im_file=im_file, normalized=True, bbox_format="xywh")

        cls_list: list[list[int]] = []
        bboxes_list: list[list[float]] = []
        segments_list: list[np.ndarray] = []

        for row in lb:
            c = int(row[0])
            points = row[1:].reshape(-1, 2)  # [M, 2]
            x_min, y_min = points.min(axis=0)
            x_max, y_max = points.max(axis=0)

            cls_list.append([c])
            bboxes_list.append([
                float((x_min + x_max) / 2),  # cx
                float((y_min + y_max) / 2),  # cy
                float(x_max - x_min),        # w
                float(y_max - y_min),        # h
            ])
            segments_list.append(row[1:])  # 保留原始多边形顶点（不含 cls）

        return LabelData(
            im_file=im_file,
            cls=np.array(cls_list, dtype=np.float32),
            bboxes=np.array(bboxes_list, dtype=np.float32),
            segments=segments_list,
            normalized=True,
            bbox_format="xywh",
        )

    def save_label(
        self,
        im_file: str,
        label_data: LabelData,
        train_val: str = "no_label",
    ) -> None:
        """保存实例分割标签文件。

        每行格式：``cls x1 y1 x2 y2 ...``（多边形顶点，归一化）。
        """
        bboxes = label_data.bboxes
        segments = label_data.segments
        cls = self._cls_as_list(label_data.cls)

        bboxes, cls, segments, _ = self._filter_zero_area_bboxes(
            bboxes, cls, segments=segments,
        )

        label_file = img2label_paths([im_file])[0]
        if segments is None or len(segments) == 0:
            self._write_empty_label(label_file)
            return

        texts = []
        for i in range(len(segments)):
            c = cls[i] if cls and i < len(cls) else 0
            line_data = [c] + segments[i].tolist()
            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        self._write_label_lines(label_file, texts)
