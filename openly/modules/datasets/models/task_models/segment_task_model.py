"""实例分割任务模型。"""

from __future__ import annotations

from pathlib import Path

from ultralytics.data.utils import img2label_paths

from openly.data.formats.labels import read_label_file
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Box, Bboxes
from openly.share.datamodel.LYSegment import Segment, Segments
from openly.modules.datasets.models.task_models.yolo_detect_task_model import YoloDetectTaskModel


class SegmentTaskModel(YoloDetectTaskModel):
    """实例分割任务模型。"""

    task: str = "segment"

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def _read_label(
        self,
        im_file: str,
        pred: bool = False,
    ) -> AnnotationInstances:
        """解析实例分割 YOLO .txt 标签。

        真实标签每行变长：``cls x1 y1 x2 y2 ...``。
        预测标签每行变长：``cls x1 y1 x2 y2 ... conf``。
        从多边形顶点计算包围框，segments 保存原始多边形顶点。
        """
        label_file = im_file if pred else img2label_paths([im_file])[0]
        if not Path(label_file).exists():
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb = read_label_file(label_file)
        if not lb:
            return AnnotationInstances(normalized=True, im_file=im_file)

        boxes_list: list[Box] = []
        segments_list: list[Segment] = []

        for row in lb:
            c = int(row[0])
            coords = row[1:-1] if pred else row[1:]  # 预测标签最后一列为置信度
            points = coords.reshape(-1, 2)  # [M, 2]
            conf = float(row[-1]) if pred else 0.0

            x_min, y_min = points.min(axis=0)
            x_max, y_max = points.max(axis=0)

            boxes_list.append(Box(x_min, y_min, x_max, y_max, cls=c, conf=conf))
            segments_list.append(Segment(points, cls=c, conf=conf))

        return AnnotationInstances(
            bboxes=Bboxes(boxes_list) if boxes_list else None,
            segments=Segments(segments_list) if segments_list else None,
            normalized=True,
            im_file=im_file,
        )

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存实例分割标签文件。

        每行格式：``cls x1 y1 x2 y2 ...``（多边形顶点，归一化）。
        """
        im_file = instances.im_file or str(self.get_image_fill_path(img_info.filename, img_info.train_val))
        segments_obj = instances.segments
        cls = instances.get_cls_list()

        if segments_obj is None or len(segments_obj) == 0:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        # 过滤零面积框并收集有效 segments
        bboxes_obj = instances.bboxes
        good_segments = []
        good_cls = []
        if bboxes_obj is not None and len(bboxes_obj) > 0:
            for i, box in enumerate(bboxes_obj.boxes):
                if box.area() > 0:
                    if i < len(segments_obj.segments):
                        good_segments.append(segments_obj.segments[i])
                    c = cls[i] if cls and i < len(cls) else 0
                    good_cls.append(c)
        else:
            good_segments = list(segments_obj.segments)
            good_cls = list(cls) if cls else [0] * len(good_segments)

        if not good_segments:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        label_file = img2label_paths([im_file])[0]
        texts = []
        for i, seg in enumerate(good_segments):
            c = good_cls[i] if i < len(good_cls) else 0
            line_data = [c] + seg.points.flatten().tolist()
            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        self._write_label_lines(label_file, texts)
