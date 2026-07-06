"""目标检测任务模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ultralytics.data.utils import img2label_paths

from openly.data.formats.labels import read_label_file
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Box, Bboxes
from openly.modules.datasets.models.task_models.yolo_detect_task_model import YoloDetectTaskModel


class DetectTaskModel(YoloDetectTaskModel):
    """目标检测任务模型。"""

    task: str = "detect"

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def _read_label(
        self,
        im_file: str,
        pred: bool = False,
    ) -> AnnotationInstances:
        """解析目标检测 YOLO .txt 标签。

        真实标签每行 5 列：``cls cx cy w h``（归一化 xywh）。
        预测标签每行 6 列：``cls cx cy w h conf``。
        转换为 AnnotationInstances（内部 xyxy 格式）。
        """
        label_file = im_file if pred else img2label_paths([im_file])[0]
        if not Path(label_file).exists():
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb = read_label_file(label_file)
        if not lb:
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb_array = np.stack(lb)  # true [N, 5] / pred [N, 6]
        boxes: list[Box] = []
        for row in lb_array:
            cls_id = int(row[0])
            cx, cy, w, h = row[1:5]  # xywh 归一化
            # xywh → xyxy
            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            conf = float(row[5]) if pred else 0.0
            boxes.append(Box(x1, y1, x2, y2, cls=cls_id, conf=conf))

        return AnnotationInstances(
            bboxes=Bboxes(boxes) if boxes else None,
            normalized=True,
            im_file=im_file,
        )

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存目标检测标签文件。

        每行格式：``cls cx cy w h``（归一化 xywh）。
        从 AnnotationInstances 的 Bboxes（内部 xyxy）转换。
        """
        im_file = instances.im_file or str(self.get_image_fill_path(img_info.filename, img_info.train_val))
        bboxes_obj = instances.bboxes
        cls = instances.get_cls_list()

        if bboxes_obj is None or len(bboxes_obj) == 0:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        # 过滤零面积框
        boxes = bboxes_obj.bboxes
        good_idx = []
        good_boxes = []
        good_cls = []
        for i, box in enumerate(boxes):
            if box.area() > 0:
                good_idx.append(i)
                good_boxes.append(box)
                c = cls[i] if cls and i < len(cls) else 0
                good_cls.append(c)

        if not good_boxes:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        label_file = img2label_paths([im_file])[0]
        texts = []
        for i, box in enumerate(good_boxes):
            c = good_cls[i]
            # xyxy → xywh（归一化）
            cx = (box.x1 + box.x2) / 2
            cy = (box.y1 + box.y2) / 2
            w = box.x2 - box.x1
            h = box.y2 - box.y1
            line_data = [c, cx, cy, w, h]
            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        self._write_label_lines(label_file, texts)
