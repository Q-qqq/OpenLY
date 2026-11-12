"""实例分割任务模型。"""

from __future__ import annotations

from pathlib import Path

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.share import LOGGER
from openly.share.ops.labels import img2label_paths, read_label_file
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
            # 兜底：兼容旧版保存时误写入 conf 导致坐标数奇数的标签文件
            if not pred and len(coords) % 2 != 0:
                coords = coords[:-1]
            points = coords.reshape(-1, 2)  # [M, 2]
            conf = float(row[-1]) if pred else -1.0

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

    def get_pred_label_from_record(
        self,
        img_info: ImageInfo,
        record: dict,
    ) -> AnnotationInstances | None:
        """从实验预测库解析标签。

        分割预测是多边形。同一项目改训检测（含 RT-DETR）时，记录里是
        ``cls cx cy w h conf``，按框解析。
        """
        if str(record.get("task") or "") != "detect":
            return super().get_pred_label_from_record(img_info, record)

        from openly.modules.datasets.models.task_models.detect_task_model import (
            DetectTaskModel,
        )

        yolo_lines = record.get("yolo_lines")
        if yolo_lines is None:
            return None
        im_file = str(self.get_image_full_path(img_info.filename, img_info.train_val))
        if not yolo_lines:
            return AnnotationInstances(normalized=True, im_file=im_file)

        import tempfile

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False, encoding="utf-8",
            ) as tmp:
                tmp.write("\n".join(str(line) for line in yolo_lines))
                tmp.write("\n")
                tmp_path = tmp.name
            instances = DetectTaskModel._read_label(self, tmp_path, pred=True)
            instances.im_file = im_file
            return instances
        except Exception:
            LOGGER.exception(f"从预测库解析检测标签失败 filename={img_info.filename}")
            return None
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存实例分割标签文件。

        每行格式：``cls x1 y1 x2 y2 ...``（多边形顶点，归一化）。
        """
        from openly.share.file_io.txt_io import write_txt, write_empty_txt

        try:
            im_file = instances.im_file or str(self.get_image_full_path(img_info.filename, img_info.train_val))
            label_file = img2label_paths([im_file])[0]

            if instances.segments is None or len(instances.segments) == 0:
                write_empty_txt(label_file)
                return

            # 过滤零面积框（同时过滤关联的 segments）
            instances.remove_zero_area_boxes()

            if instances.segments is None or len(instances.segments) == 0:
                write_empty_txt(label_file)
                return

            lines = instances.get_yolo_data()
            write_txt(label_file, lines)
        except Exception:
            LOGGER.exception(f"保存分割标签失败 {img_info.filename}")
