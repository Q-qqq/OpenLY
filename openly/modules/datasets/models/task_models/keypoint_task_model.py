"""关键点检测任务模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ultralytics.data.utils import img2label_paths

from openly.data.formats.labels import read_label_file
from openly.modules.datasets.contracts.label_data import LabelData
from openly.modules.datasets.models.task_models.yolo_detect_task_model import YoloDetectTaskModel


class KeypointTaskModel(YoloDetectTaskModel):
    """关键点检测任务模型。

    - 启用 ``uses_keypoints`` 使标签解析支持关键点维度。
    - 标签格式：``cls cx cy w h px1 py1 pv1 ...``。
    """

    task: str = "pose"

    @property
    def uses_keypoints(self) -> bool:
        return True

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def _read_label(
        self,
        im_file: str,
        pred: bool = False,
    ) -> LabelData:
        """解析关键点检测 YOLO .txt 标签。

        真实标签每行：``cls cx cy w h kx1 ky1 kv1 kx2 ky2 kv2 ...``。
        预测标签每行：``cls cx cy w h kx1 ky1 kv1 kx2 ky2 kv2 ... conf``。
        keypoints 数组包含 bbox 前导 4 列（cx, cy, w, h），以支持 save_label 回写。
        """
        label_file = im_file if pred else img2label_paths([im_file])[0]
        if not Path(label_file).exists():
            return LabelData(im_file=im_file, normalized=True, bbox_format="xywh")

        lb = read_label_file(label_file)
        if not lb:
            return LabelData(im_file=im_file, normalized=True, bbox_format="xywh")

        lb_array = np.stack(lb)  # true [N, 5+3K] / pred [N, 6+3K]
        return LabelData(
            im_file=im_file,
            cls=lb_array[:, 0:1],
            bboxes=lb_array[:, 1:5],   # cx, cy, w, h
            keypoints=lb_array[:, 1:-1] if pred else lb_array[:, 1:],
            conf=lb_array[:, -1].reshape(-1).tolist() if pred else None,
            normalized=True,
            bbox_format="xywh",
        )

    def save_label(
        self,
        im_file: str,
        label_data: LabelData,
        train_val: str = "no_label",
    ) -> None:
        """保存关键点检测标签文件。

        每行格式：``cls cx cy w h px1 py1 pv1 px2 py2 pv2 ...``，
        keypoints 数组已包含前导 bbox（cx, cy, w, h）。
        """
        bboxes = label_data.bboxes
        keypoints = label_data.keypoints
        cls = self._cls_as_list(label_data.cls)

        idx = self._nonzero_area_idx(bboxes)
        if idx is not None:
            bboxes = bboxes[idx]
            if cls is not None:
                cls = [cls[i] for i in idx]
            if keypoints is not None and len(keypoints) > 0:
                keypoints = keypoints[idx]

        label_file = img2label_paths([im_file])[0]
        if keypoints is None or len(keypoints) == 0:
            self._write_empty_label(label_file)
            return

        texts = []
        for i in range(len(keypoints)):
            c = cls[i] if cls and i < len(cls) else 0
            line_data = [c] + keypoints[i].tolist()
            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        self._write_label_lines(label_file, texts)
