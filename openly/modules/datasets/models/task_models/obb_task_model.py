"""旋转框检测任务模型。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ultralytics.data.utils import img2label_paths

from openly.data.formats.labels import read_label_file
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYOBB import OBB, OBBS
from openly.modules.datasets.models.task_models.yolo_detect_task_model import YoloDetectTaskModel


class ObbTaskModel(YoloDetectTaskModel):
    """旋转框检测任务模型。

    OBB 标签使用 xywhr（cls, cx, cy, w, h, angle）格式存储，
    坐标归一化，angle 为弧度。内部使用 OBB 对象（4 角点）。
    """

    task: str = "obb"

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _xywhr_to_corners(cx: float, cy: float, w: float, h: float, angle: float) -> np.ndarray:
        """将 xywhr 参数转换为 4 个角点坐标。

        Args:
            cx, cy: 中心点。
            w, h: 宽高。
            angle: 旋转角度（弧度）。

        Returns:
            [4, 2] 角点数组。
        """
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        # 未旋转的四个角点偏移
        offsets = np.array([
            [-w / 2, -h / 2],
            [w / 2, -h / 2],
            [w / 2, h / 2],
            [-w / 2, h / 2],
        ], dtype=np.float32)
        # 旋转矩阵
        rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        corners = offsets @ rotation.T + np.array([cx, cy], dtype=np.float32)
        return corners

    @staticmethod
    def _corners_to_xywhr(corners: np.ndarray) -> tuple[float, float, float, float, float]:
        """将 4 角点转换为 xywhr 参数。

        Args:
            corners: [4, 2] 角点数组。

        Returns:
            (cx, cy, w, h, angle) 元组。
        """
        # 中心点 = 四角点均值
        cx = float(np.mean(corners[:, 0]))
        cy = float(np.mean(corners[:, 1]))
        # 使用相邻两边计算宽高和角度
        v1 = corners[1] - corners[0]  # 底边向量
        v2 = corners[3] - corners[0]  # 左边向量
        w = float(np.linalg.norm(v1))
        h = float(np.linalg.norm(v2))
        angle = float(math.atan2(v1[1], v1[0]))
        return cx, cy, w, h, angle

    def _read_label(
        self,
        im_file: str,
        pred: bool = False,
    ) -> AnnotationInstances:
        """解析旋转框检测 YOLO .txt 标签。

        真实标签每行：``cls cx cy w h angle``（归一化 xywhr）。
        预测标签每行：``cls cx cy w h angle conf``。
        """
        label_file = im_file if pred else img2label_paths([im_file])[0]
        if not Path(label_file).exists():
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb = read_label_file(label_file)
        if not lb:
            return AnnotationInstances(normalized=True, im_file=im_file)

        lb_array = np.stack(lb)  # [N, D] — cls + xywhr 坐标 [+ conf]
        obb_list: list[OBB] = []
        for row in lb_array:
            cls_id = int(row[0])
            cx, cy, w, h, angle = row[1:6]  # xywhr
            conf = float(row[-1]) if pred else 0.0
            # xywhr → 4 角点
            corners = self._xywhr_to_corners(cx, cy, w, h, angle)
            obb_list.append(OBB(corners, cls=cls_id, conf=conf))

        return AnnotationInstances(
            obbs=OBBS(obb_list) if obb_list else None,
            normalized=True,
            im_file=im_file,
        )

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存旋转框检测标签文件。

        每行格式：``cls cx cy w h angle``（归一化 xywhr）。
        """
        im_file = instances.im_file or str(self.get_image_fill_path(img_info.filename, img_info.train_val))
        obbs_obj = instances.obbs
        cls = instances.get_cls_list()

        if obbs_obj is None or len(obbs_obj) == 0:
            label_file = img2label_paths([im_file])[0]
            self._write_empty_label(label_file)
            return

        obbs = obbs_obj.obbs
        label_file = img2label_paths([im_file])[0]
        texts = []
        for i, obb in enumerate(obbs):
            c = cls[i] if cls and i < len(cls) else 0
            cx, cy, w, h, angle = self._corners_to_xywhr(obb.points)
            line_data = [c, cx, cy, w, h, angle]
            texts.append(("%g " * len(line_data)).rstrip() % tuple(line_data))

        self._write_label_lines(label_file, texts)
