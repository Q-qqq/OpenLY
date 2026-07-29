"""SAHI 切片预测结果数据类。

合并自 ``APP/DeepLearning/yolo.py`` 和 ``APP/Utils/ultralytics_enginer.py``
两个版本的 ``SliceResults``。纯 Python，无 Qt 依赖。
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from torchvision.ops import nms

if TYPE_CHECKING:
    import numpy.typing as npt


class SliceResults:
    """SAHI 切片预测结果的容器。

    存储每个切片的 bbox/segment/conf/cls，并提供坐标偏移访问器
    （将切片坐标映射回原图坐标）。

    支持两种合并策略：
    - ``concate()``: segment→mask→merge（处理分割重叠）
    - ``box_concate()``: 纯 bbox NMS（仅检测任务）
    """

    __slots__ = ("_bboxes", "_segments", "conf", "cls", "slice_box")

    def __init__(
        self,
        bboxes: torch.Tensor | np.ndarray | None = None,
        segments: torch.Tensor | np.ndarray | None = None,
        conf: torch.Tensor | np.ndarray | None = None,
        cls: torch.Tensor | np.ndarray | None = None,
        slice_box: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        """初始化切片结果。

        Args:
            bboxes: 预测框 xywh (N, 4)。
            segments: 分割多边形 xy (N, *, 2)。
            conf: 置信度 (N,)。
            cls: 类别 (N,)。
            slice_box: 切片在原图的位置 (x1, y1, x2, y2)。
        """
        self._bboxes = bboxes
        self._segments = segments
        self.conf = conf
        self.cls = cls
        self.slice_box = slice_box

    # ── 坐标偏移访问器 ──

    @property
    def bboxes(self) -> torch.Tensor | np.ndarray | None:
        """返回偏移到原图坐标的 bbox（深拷贝）。"""
        boxes = copy.deepcopy(self._bboxes)
        if boxes is not None and self.slice_box is not None:
            boxes[:, 0] = boxes[:, 0] + self.slice_box[0]
            boxes[:, 1] = boxes[:, 1] + self.slice_box[1]
        return boxes

    @property
    def segments(self) -> torch.Tensor | np.ndarray | None:
        """返回偏移到原图坐标的分割多边形（深拷贝）。"""
        segs = copy.deepcopy(self._segments)
        if segs is not None and self.slice_box is not None:
            for seg in segs:
                seg[..., 0] = seg[..., 0] + self.slice_box[0]
                seg[..., 1] = seg[..., 1] + self.slice_box[1]
        return segs

    def nbboxes(self, w: int, h: int) -> torch.Tensor | np.ndarray | None:
        """返回归一化到 [0,1] 的偏移 bbox。

        Args:
            w: 图像宽度。
            h: 图像高度。
        """
        boxes = self.bboxes
        if boxes is not None:
            boxes[:, 0] = boxes[:, 0] / w
            boxes[:, 1] = boxes[:, 1] / h
            boxes[:, 2] = boxes[:, 2] / w
            boxes[:, 3] = boxes[:, 3] / h
        return boxes

    def nsegments(self, w: int, h: int) -> torch.Tensor | np.ndarray | None:
        """返回归一化到 [0,1] 的偏移分割多边形。

        Args:
            w: 图像宽度。
            h: 图像高度。
        """
        segs = self.segments
        if segs is not None:
            for seg in segs:
                seg[..., 0] = seg[..., 0] / w
                seg[..., 1] = seg[..., 1] / h
        return segs

    # ── 合并策略 ──

    @staticmethod
    def concate(
        slice_results: list[SliceResults],
        w: int,
        h: int,
    ) -> SliceResults:
        """合并多个切片结果（segment→mask→NMS→merge 策略）。

        将各切片的分割多边形渲染到 mask、合并重叠、提取轮廓。

        Args:
            slice_results: SliceResults 列表。
            w: 原图宽度。
            h: 原图高度。

        Returns:
            合并后的 SliceResults。
        """
        from openly.modules.training.models.yolo.ultralytics.utils.metrics import bbox_iou
        from openly.modules.training.models.yolo.ultralytics.utils.ops import segments2boxes

        bboxes_list = []
        segs_list = []
        conf_list = []
        cls_list = []

        for result in slice_results:
            if result.bboxes is not None:
                bboxes_list.append(result.bboxes)
            if result.segments is not None:
                segs_list.append(result.segments)
            if result.conf is not None:
                conf_list.append(result.conf)
            if result.cls is not None:
                cls_list.append(result.cls)

        bboxes_all = torch.cat(bboxes_list, 0) if bboxes_list else None
        segs_flat = [s for seg in segs_list for s in seg] if segs_list else None
        conf_all = torch.cat(conf_list, 0) if conf_list else None
        cls_all = torch.cat(cls_list, 0) if cls_list else None

        new_segs = None
        new_bboxes = None
        new_conf: list[float] = []
        new_cls: list[int] = []

        if segs_flat:
            # segments → mask（按类别+1 着色）
            mask = np.zeros((h, w), dtype=np.uint8)
            for seg, c in zip(segs_flat, cls_all):
                cv2.fillPoly(mask, [seg.astype(np.int32)], int(c) + 1)

            # mask → 按类别提取轮廓
            new_segs = []
            for c_val in np.unique(mask):
                if c_val == 0:
                    continue
                conts, _ = cv2.findContours(
                    (mask == c_val).astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                for cont in conts:
                    if len(cont) >= 3:
                        new_segs.append(cont.reshape(-1, 2).astype(np.float32))
                        new_cls.append(int(c_val) - 1)

            if new_segs:
                new_bboxes = segments2boxes(new_segs)
                # 对每个新框从原始 bbox 中取最大 IoU 作为置信度
                for nb, c in zip(new_bboxes, new_cls):
                    if isinstance(nb, np.ndarray):
                        nb = torch.from_numpy(nb)
                    if bboxes_all is not None:
                        class_bboxes = bboxes_all[cls_all == c]
                        if len(class_bboxes):
                            ious = bbox_iou(nb, class_bboxes, CIoU=True)
                            new_conf.append(ious.max().item() if len(ious) else 0)
                        else:
                            new_conf.append(0.0)
                    else:
                        new_conf.append(0.0)
            new_conf_t = torch.tensor(new_conf) if new_conf else None
            new_cls_t = torch.tensor(new_cls) if new_cls else None

        elif bboxes_all is not None and len(bboxes_all):
            # 纯 bbox：逐类合并 IoU>0.01 的重叠框
            from openly.modules.training.models.yolo.ultralytics.utils.metrics import bbox_iou

            unique_classes = torch.unique(cls_all)
            filtered_bboxes = []
            filtered_conf = []
            filtered_cls = []

            for c in unique_classes:
                class_mask = cls_all == c
                class_bboxes = bboxes_all[class_mask]
                class_conf = conf_all[class_mask]
                class_cls = cls_all[class_mask]
                n_cls = len(class_bboxes)

                if n_cls <= 1:
                    filtered_bboxes.append(class_bboxes)
                    filtered_conf.append(class_conf)
                    filtered_cls.append(class_cls)
                    continue

                visited = [False] * n_cls
                for i in range(n_cls):
                    if visited[i]:
                        continue
                    similar = [i]
                    for j in range(i + 1, n_cls):
                        if j < n_cls and visited[j]:
                            continue
                        iou_val = bbox_iou(class_bboxes[i], class_bboxes[j], CIoU=True)
                        if iou_val > 0.01:
                            similar.append(j)
                            if j < n_cls:
                                visited[j] = True

                    if len(similar) == 1:
                        filtered_bboxes.append(class_bboxes[i:i+1])
                        filtered_conf.append(class_conf[i:i+1])
                        filtered_cls.append(class_cls[i:i+1])
                    else:
                        # 合并为外接矩形
                        sim_boxes = class_bboxes[similar]
                        x1 = torch.min(sim_boxes[:, 0] - sim_boxes[:, 2] / 2)
                        y1 = torch.min(sim_boxes[:, 1] - sim_boxes[:, 3] / 2)
                        x2 = torch.max(sim_boxes[:, 0] + sim_boxes[:, 2] / 2)
                        y2 = torch.max(sim_boxes[:, 1] + sim_boxes[:, 3] / 2)
                        merged = torch.tensor(
                            [[(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]],
                            dtype=class_bboxes.dtype,
                            device=class_bboxes.device,
                        )
                        best_idx = similar[0]
                        for si in similar:
                            if class_conf[si] > class_conf[best_idx]:
                                best_idx = si
                        filtered_bboxes.append(merged)
                        filtered_conf.append(class_conf[best_idx:best_idx+1])
                        filtered_cls.append(class_cls[best_idx:best_idx+1])

            if filtered_bboxes:
                new_bboxes = torch.cat(filtered_bboxes, 0)
                new_conf_t = torch.cat(filtered_conf, 0)
                new_cls_t = torch.cat(filtered_cls, 0)
            else:
                new_conf_t = None
                new_cls_t = None

        return SliceResults(new_bboxes, new_segs, new_conf_t, new_cls_t)

    @staticmethod
    def box_concate(slice_results: list[SliceResults]) -> SliceResults:
        """纯 bbox NMS 合并（仅检测任务）。

        将所有切片的 bbox 合并后用 torchvision NMS 去重。

        Args:
            slice_results: SliceResults 列表。

        Returns:
            合并后的 SliceResults（无 segments）。
        """
        from openly.modules.training.models.yolo.ultralytics.utils.ops import xywh2xyxy

        bboxes_list = []
        conf_list = []
        cls_list = []

        for result in slice_results:
            if result.bboxes is not None:
                bboxes_list.append(result.bboxes)
            if result.conf is not None:
                conf_list.append(result.conf)
            if result.cls is not None:
                cls_list.append(result.cls)

        bboxes_all = torch.cat(bboxes_list, 0) if bboxes_list else None
        conf_all = torch.cat(conf_list, 0) if conf_list else None
        cls_all = torch.cat(cls_list, 0) if cls_list else None

        if bboxes_all is not None and len(bboxes_all):
            _bboxes_xyxy = xywh2xyxy(bboxes_all) + cls_all[:, None] * 7680
            keep = nms(_bboxes_xyxy, conf_all, 0.6)
            bboxes_all = bboxes_all[keep]
            conf_all = conf_all[keep]
            cls_all = cls_all[keep]

        return SliceResults(bboxes_all, None, conf_all, cls_all)

    def __repr__(self) -> str:
        n_bboxes = len(self._bboxes) if self._bboxes is not None else 0
        n_segs = len(self._segments) if self._segments is not None else 0
        return f"SliceResults(bboxes={n_bboxes}, segments={n_segs})"
