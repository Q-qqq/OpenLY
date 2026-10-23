"""YoloModel SAHI 切片预测与切片数据集。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Bboxes
from openly.share.Pathes import PATHES
from openly.modules.training.models.slice_results import SliceResults

if TYPE_CHECKING:
    from openly.modules.training.models.yolo.ultralytics import YOLO, RTDETR


class YoloSahiMixin:
    """SAHI 切片推理与训练用切片数据集。"""

    def _sahi_predict(
        self,
        model: YOLO | RTDETR,
        source: list[str],
        slice_w: int,
        slice_h: int,
        slice_overlap_w_r: float,
        slice_overlap_h_r: float,
        configs: dict[str, Any],
    ) -> list[str]:
        """SAHI 切片预测：对每张图切片→推理→合并→缓存标签。

        Args:
            model: 已加载的模型。
            source: 图像路径列表。
            slice_w: 切片宽度。
            slice_h: 切片高度。
            slice_overlap_w_r: 水平重叠率。
            slice_overlap_h_r: 垂直重叠率。
            configs: 传递给 model.predict 的额外参数。

        Returns:
            已预测的图像路径列表。
        """
        import cv2
        import torch
        from openly.data.slicing import get_sahi_slices

        predict_ims = []

        for i, img_p in enumerate(source):
            if self._stop_requested:
                break
            self.predict_image_started.emit(i, str(img_p))
            img = cv2.imread(img_p)
            ori_h, ori_w = img.shape[:2]
            slices = get_sahi_slices(
                ori_w, ori_h, slice_w, slice_h,
                slice_overlap_w_r, slice_overlap_h_r,
            )
            slice_results = []
            for slc in slices:
                slice_img = img[slc[1]:slc[3], slc[0]:slc[2]]
                result = model.predict(slice_img, stream=False, predictor=None, **configs)[0]
                boxes = result.boxes.xywh if result.boxes is not None else None
                segments = self._hook_extract_slice_segments(result)
                conf = result.boxes.conf if result.boxes is not None else None
                cls = result.boxes.cls if result.boxes is not None else None
                slice_results.append(SliceResults(boxes, segments, conf, cls, slc))

            results = self._hook_sahi_concat(slice_results, ori_w, ori_h)

            bboxes_n = results.nbboxes(ori_w, ori_h)
            segments_n = results.nsegments(ori_w, ori_h)

            boxes_list = None
            if bboxes_n is not None and len(bboxes_n):
                if isinstance(bboxes_n, torch.Tensor):
                    bboxes_np = bboxes_n.cpu().numpy()
                else:
                    bboxes_np = np.asarray(bboxes_n)
                bboxes_xyxy = np.zeros_like(bboxes_np)
                bboxes_xyxy[:, 0] = bboxes_np[:, 0] - bboxes_np[:, 2] / 2
                bboxes_xyxy[:, 1] = bboxes_np[:, 1] - bboxes_np[:, 3] / 2
                bboxes_xyxy[:, 2] = bboxes_np[:, 0] + bboxes_np[:, 2] / 2
                bboxes_xyxy[:, 3] = bboxes_np[:, 1] + bboxes_np[:, 3] / 2
                boxes_list = AnnotationInstances._array_to_boxes(
                    bboxes_xyxy, cls=results.cls, conf=results.conf,
                )

            segments = AnnotationInstances._array_to_segments(
                segments_n, cls=results.cls, conf=results.conf,
            )

            anno = AnnotationInstances(
                bboxes=Bboxes(boxes_list) if boxes_list else None,
                segments=segments,
                normalized=True,
                ori_shape=(ori_h, ori_w),
                im_file=img_p,
            )
            self._hook_cache_pred_label(anno)

            if results.cls is not None and len(results.cls):
                unique_cls = results.cls.unique().cpu().int().tolist()
                im_name = Path(img_p).name
                entry = self.pred_labels.setdefault(im_name, {})
                entry["pred_cls"] = (
                    ",".join(str(c) for c in sorted(unique_cls)) + ","
                )
                entry.setdefault(
                    "task", getattr(self, "_predict_task", ""),
                )
                entry.setdefault("yolo_lines", None)
                entry.setdefault("classify", None)

            predict_ims.append(str(Path(img_p)))
            self.predict_image_finished.emit(i, str(img_p), results)

        return predict_ims

    def _slice_dataset(
        self,
        slice_w: int,
        slice_h: int,
        overlap_w_r: float,
        overlap_h_r: float,
        bg_scale: float,
    ) -> bool:
        """创建切片数据集。

        使用数据集目录路径直接从文件系统解析，
        不再依赖 DatasetModel 对象。

        Args:
            slice_w: 切片宽度。
            slice_h: 切片高度。
            overlap_w_r: 水平重叠率。
            overlap_h_r: 垂直重叠率。
            bg_scale: 背景比例。

        Returns:
            成功返回 True。
        """
        try:
            from openly.data.slicing import createSliceDataset

            createSliceDataset(
                str(PATHES.get_dataset_dir()),
                slice_w, slice_h,
                overlap_w_r, overlap_h_r,
                Path(self._slice_dataset_path).parent,
                bg_scale,
            )
            return True
        except Exception:
            LOGGER.exception(f"创建切片数据集失败 w={slice_w} h={slice_h}")
            return False
