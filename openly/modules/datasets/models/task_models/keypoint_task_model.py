"""关键点检测任务模型。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ultralytics.data.utils import img2label_paths

from openly.data.formats.labels import read_label_file
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Box, Bboxes
from openly.share.datamodel.LYKeyPoint import KeyPoint, KeyPoints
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
    ) -> AnnotationInstances:
        """解析关键点检测 YOLO .txt 标签。

        真实标签每行：``cls cx cy w h kx1 ky1 kv1 kx2 ky2 kv2 ...``。
        预测标签每行：``cls cx cy w h kx1 ky1 kv1 kx2 ky2 kv2 ... conf``。
        """
        label_file = im_file if pred else img2label_paths([im_file])[0]
        if not Path(label_file).exists():
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb = read_label_file(label_file)
        if not lb:
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb_array = np.stack(lb)  # true [N, 5+3K] / pred [N, 6+3K]
        boxes: list[Box] = []
        keypoints_list: list[KeyPoint] = []

        for row in lb_array:
            cls_id = int(row[0])
            cx, cy, w, h = row[1:5]  # bbox 前导（xywh 归一化）
            # xywh → xyxy
            x1, y1 = cx - w / 2, cy - h / 2
            x2, y2 = cx + w / 2, cy + h / 2
            conf = float(row[-1]) if pred else 0.0

            boxes.append(Box(x1, y1, x2, y2, cls=cls_id, conf=conf))

            # 关键点数据：bbox 前导之后（跳过前 5 列 cls+cx+cy+w+h）
            kp_data = row[5:-1] if pred else row[5:]
            # 重塑为 [K, 3]（x, y, v）
            kp_points = kp_data.reshape(-1, 3)
            keypoints_list.append(KeyPoint(kp_points, cls=cls_id, conf=conf))

        return AnnotationInstances(
            bboxes=Bboxes(boxes) if boxes else None,
            keypoints=KeyPoints(keypoints_list) if keypoints_list else None,
            normalized=True,
            im_file=im_file,
        )

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存关键点检测标签文件。

        每行格式：``cls cx cy w h px1 py1 pv1 px2 py2 pv2 ...``。
        """
        im_file = instances.im_file or str(self.get_image_fill_path(img_info.filename, img_info.train_val))
        bboxes_obj = instances.bboxes
        keypoints_obj = instances.keypoints
        cls = instances.get_cls_list()

        if keypoints_obj is None or len(keypoints_obj) == 0:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        # 过滤零面积框
        kps = keypoints_obj.keypoints
        good_kps: list[KeyPoint] = []
        good_cls: list[int] = []
        if bboxes_obj is not None and len(bboxes_obj) > 0:
            for i, box in enumerate(bboxes_obj.boxes):
                if box.area() > 0:
                    if i < len(kps):
                        good_kps.append(kps[i])
                    c = cls[i] if cls and i < len(cls) else 0
                    good_cls.append(c)
        else:
            good_kps = list(kps)
            good_cls = list(cls) if cls else [0] * len(good_kps)

        if not good_kps:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        label_file = img2label_paths([im_file])[0]
        texts = []
        for i, kp in enumerate(good_kps):
            c = good_cls[i] if i < len(good_cls) else 0
            # 关键点的 points 是 [M, 3]，flatten 即 [x1,y1,v1,x2,y2,v2,...]
            line_data = [c] + kp.points.flatten().tolist()
            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        self._write_label_lines(label_file, texts)
