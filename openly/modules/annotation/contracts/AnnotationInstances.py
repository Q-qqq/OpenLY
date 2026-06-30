from typing import List, Optional, Union

import numpy as np
import torch

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from pathlib import Path

from openly.modules.annotation.contracts.LYBox import Box, Bboxes
from openly.modules.annotation.contracts.LYOBB import OBB, OBBS
from openly.modules.annotation.contracts.LYSegment import Segment, Segments
from openly.modules.annotation.contracts.LYKeyPoint import KeyPoint, KeyPoints


class AnnotationInstances:
    """自定义 Instances 类，支持边界框、分割、关键点、定向框等多任务数据。"""

    @staticmethod
    def _array_to_obbs(arr: Union[list, torch.Tensor, np.ndarray]) -> Optional[OBBS]:
        """将列表或数组转换为 OBBS 对象。

        Args:
            arr: OBB 数据列表或数组，每个元素形状为 [4, 2]

        Returns:
            OBBS 对象或 None
        """
        if arr is None or (isinstance(arr, list) and len(arr) == 0):
            return None

        obbs = []
        if isinstance(arr, list):
            for item in arr:
                if item is not None and len(item) > 0:
                    obbs.append(OBB(item))
        else:
            if isinstance(arr, torch.Tensor):
                arr = arr.cpu().numpy()
            arr = np.atleast_2d(arr.astype(np.float32))
            if arr.ndim == 2:
                arr = arr[np.newaxis, :, :]
            for i in range(arr.shape[0]):
                if len(arr[i]) > 0:
                    obbs.append(OBB(arr[i]))

        return OBBS(obbs) if obbs else None

    @staticmethod
    def _array_to_boxes(arr: Union[torch.Tensor, np.ndarray]) -> Optional[List[Box]]:
        """将张量或数组转换为 Box 对象列表（xyxy 格式）。"""
        if arr is None or not len(arr):
            return None
        if isinstance(arr, torch.Tensor):
            arr = arr.numpy()
        arr = np.atleast_2d(arr)
        boxes = []
        for row in arr:
            if len(row) >= 4:
                boxes.append(Box(row[0], row[1], row[2], row[3]))
        return boxes if boxes else None

    @staticmethod
    def _array_to_segments(arr: Union[list, torch.Tensor, np.ndarray]) -> Optional[Segments]:
        """将列表或数组转换为 Segments 对象。

        Args:
            arr: 分割数据列表或数组

        Returns:
            Segments 对象或 None
        """
        if arr is None or (isinstance(arr, list) and len(arr) == 0):
            return None

        segments = []
        if isinstance(arr, list):
            for item in arr:
                if item is not None and len(item) > 0:
                    seg = Segment(item)
                    segments.append(seg)
        else:
            # 如果是张量或数组
            arr = np.atleast_2d(arr) if isinstance(arr, np.ndarray) else arr
            for i in range(len(arr)):
                if len(arr[i]) > 0:
                    seg = Segment(arr[i])
                    segments.append(seg)

        return Segments(segments) if segments else None

    @staticmethod
    def _array_to_keypoints(arr: Union[torch.Tensor, np.ndarray]) -> Optional[KeyPoints]:
        """将张量或数组转换为 KeyPoints 对象。

        Args:
            arr: 关键点数据张量或数组，形状为 [N, M, 3] 或 [N, 3]

        Returns:
            KeyPoints 对象或 None
        """
        if arr is None or not len(arr):
            return None

        if isinstance(arr, torch.Tensor):
            arr = arr.cpu().numpy()

        arr = np.atleast_2d(arr.astype(np.float32))

        if arr.ndim == 2:
            # [N, 3] 或 [N, 2] → [N, 1, 3]
            arr = arr[:, np.newaxis, :]

        # [N, M, 3] → N 个 KeyPoint 对象
        keypoints = []
        for i in range(arr.shape[0]):
            keypoints.append(KeyPoint(arr[i]))

        return KeyPoints(keypoints) if keypoints else None

    def __init__(
        self,
        bboxes: Optional[Union[torch.Tensor, np.ndarray, Bboxes]] = None,
        segments: Optional[Union[list, Segments]] = None,
        keypoints: Optional[Union[torch.Tensor, np.ndarray, KeyPoints]] = None,
        obbs: Optional[Union[torch.Tensor, np.ndarray, list, OBBS]] = None,
        normalized: bool = True,
        names: Optional[dict] = None,
        ori_shape: Optional[tuple] = None,
    ) -> None:
        """初始化实例对象。

        Args:
            bboxes: 目标检测框 [N,4]（xyxy 格式）或 Bboxes 对象，可为 None
            segments: 分割坐标 [N,m,2] 列表或 Segments 对象，可为 None
            keypoints: 关键点坐标 [N, M, 3] 张量/数组或 KeyPoints 对象，可为 None
            obbs: 定向框 [N,4,2] 数组/列表或 OBBS 对象，可为 None
            normalized: 是否为归一化坐标，默认 True
            names: 类别名称映射 {id: name}
            ori_shape: 原始图像尺寸 (height, width)
        """
        self.normalized = normalized
        self.names: dict[int, str] = names if names is not None else {}
        self.ori_shape: Optional[tuple] = ori_shape
        self.classify_cls: int = -1
        self.classify_conf: float = 0.0

        # 处理 segments
        if isinstance(segments, Segments):
            self._segments = segments
        else:
            self._segments = self._array_to_segments(segments)

        # 处理 keypoints
        if isinstance(keypoints, KeyPoints):
            self._keypoints = keypoints
        else:
            self._keypoints = self._array_to_keypoints(keypoints)

        # 处理 obbs
        if isinstance(obbs, OBBS):
            self._obbs = obbs
        else:
            self._obbs = self._array_to_obbs(obbs)

        # 处理 bboxes
        if isinstance(bboxes, Bboxes):
            self._bboxes = bboxes
        elif bboxes is None or (isinstance(bboxes, (list, np.ndarray, torch.Tensor)) and len(bboxes) == 0):
            self._bboxes = None
            self.getBoundingRect()
            if not self._bboxes:
                self._bboxes = Bboxes(bboxes=None)
        else:
            boxes = self._array_to_boxes(bboxes)
            self._bboxes = Bboxes(bboxes=boxes)

    # ── 属性 ────────────────────────────────────────────────

    def class_name(self, cls_id: int) -> str:
        """获取类别名称。"""
        return self.names.get(cls_id, str(cls_id))

    @property
    def bboxes(self) -> Optional[Bboxes]:
        """返回 Bboxes 对象。"""
        return self._bboxes

    @bboxes.setter
    def bboxes(self, value: Optional[Union[torch.Tensor, np.ndarray, Bboxes]]) -> None:
        """设置 bboxes。"""
        if isinstance(value, Bboxes):
            self._bboxes = value
        elif value is None or (isinstance(value, (list, np.ndarray, torch.Tensor)) and len(value) == 0):
            self._bboxes = None
        else:
            boxes = self._array_to_boxes(value)
            self._bboxes = Bboxes(boxes)

    @property
    def segments(self) -> Optional[Segments]:
        """返回 Segments 对象。"""
        return self._segments

    @segments.setter
    def segments(self, value: Optional[Union[list, np.ndarray, torch.Tensor, Segments]]) -> None:
        """设置 segments。"""
        if isinstance(value, Segments):
            self._segments = value
        elif value is None or (isinstance(value, (list, np.ndarray, torch.Tensor)) and len(value) == 0):
            self._segments = None
        else:
            self._segments = self._array_to_segments(value)

    @property
    def keypoints(self) -> Optional[KeyPoints]:
        """返回 KeyPoints 对象。"""
        return self._keypoints

    @keypoints.setter
    def keypoints(self, value: Optional[Union[torch.Tensor, np.ndarray, KeyPoints]]) -> None:
        """设置 keypoints。"""
        if isinstance(value, KeyPoints):
            self._keypoints = value
        elif value is None or (isinstance(value, (np.ndarray, torch.Tensor)) and len(value) == 0):
            self._keypoints = None
        else:
            self._keypoints = self._array_to_keypoints(value)

    @property
    def obbs(self) -> Optional[OBBS]:
        """返回 OBBS 对象。"""
        return self._obbs

    @obbs.setter
    def obbs(self, value: Optional[Union[torch.Tensor, np.ndarray, list, OBBS]]) -> None:
        """设置 obbs。"""
        if isinstance(value, OBBS):
            self._obbs = value
        elif value is None or (isinstance(value, (list, np.ndarray, torch.Tensor)) and len(value) == 0):
            self._obbs = None
        else:
            self._obbs = self._array_to_obbs(value)

    @property
    def bbox_areas(self) -> list:
        """计算边界框的面积。"""
        self.getBoundingRect()
        if self._bboxes is None or len(self._bboxes) == 0:
            return []
        return [box.area() for box in self._bboxes.boxes]

    def scale(self, scale_w: float, scale_h: float, bbox_only: bool = False) -> None:
        """对数据集进行缩放。

        Args:
            scale_w: 宽度缩放因子
            scale_h: 高度缩放因子
            bbox_only: 只缩放边界框
        """
        if self._bboxes is not None and len(self._bboxes) > 0:
            self._bboxes.mul(scale=(scale_w, scale_h, scale_w, scale_h))

        if bbox_only:
            return

        # 分割数据
        if self.segments is not None and len(self.segments) > 0:
            self.segments.mul(scale=(scale_w, scale_h))

        # 关键点数据
        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.mul(scale=(scale_w, scale_h))

        # 定向框数据
        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.mul(scale=(scale_w, scale_h))

    def denormalize(self, w: int, h: int) -> None:
        """去除归一化。"""
        if not self.normalized:
            return

        if self._bboxes is not None and len(self._bboxes) > 0:
            self._bboxes.mul(scale=(w, h, w, h))

        if self.segments is not None and len(self.segments) > 0:
            self.segments.mul(scale=(w, h))

        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.mul(scale=(w, h))

        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.mul(scale=(w, h))

        self.normalized = False

    def normalize(self, w: int, h: int) -> None:
        """归一化坐标到 [0, 1] 范围。"""
        if self.normalized:
            return

        if self._bboxes is not None and len(self._bboxes) > 0:
            self._bboxes.mul(scale=(1/w, 1/h, 1/w, 1/h))

        if self.segments is not None and len(self.segments) > 0:
            self.segments.mul(scale=(1/w, 1/h))

        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.mul(scale=(1/w, 1/h))

        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.mul(scale=(1/w, 1/h))

        self.normalized = True

    def add_padding(self, padw: int, padh: int) -> None:
        """添加 padding。"""
        assert not self.normalized, "需要在绝对坐标上进行填充"

        if self._bboxes is not None and len(self._bboxes) > 0:
            self._bboxes.add(offset=(padw, padh, padw, padh))

        if self.segments is not None and len(self.segments) > 0:
            self.segments.add(offset=(padw, padh))

        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.add(offset=(padw, padh))

        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.add(offset=(padw, padh))

    def setItem(self, i: int, instance: "AnnotationInstances") -> None:
        """设置指定索引的实例。"""
        if instance._bboxes is not None and len(instance._bboxes) > 0:
            self._bboxes.setItem(i, instance._bboxes.boxes[0])

        if instance.segments is not None and len(instance.segments) > 0:
            self.segments.setItem(i, instance.segments.segments[0])

        if instance.keypoints is not None and len(instance.keypoints) > 0:
            self.keypoints.setItem(i, instance.keypoints.keypoints[0])

        if instance.obbs is not None and len(instance.obbs) > 0:
            self.obbs.setItem(i, instance.obbs.obbs[0])

    def clip_num(self, num: float, mi: float, ma: float) -> float:
        """限制一个数字的上下限。"""
        return max(mi, min(num, ma))

    def segments_area(self, w: int, h: int) -> list:
        """计算分割的面积。"""
        old_norm = self.normalized
        area = []

        if self.segments and len(self.segments) > 0:
            if self.normalized:
                self.denormalize(w, h)

            for segment in self.segments.segments:
                area.append(segment.area())

            if not old_norm:
                self.normalize(w, h)

        return area

    def clip(self, w: int, h: int) -> None:
        """限制数据集坐标在图像范围内。"""
        if self._bboxes is not None and len(self._bboxes) > 0:
            for box in self._bboxes.boxes:
                box.clip(w, h)

        if self.segments is not None and len(self.segments) > 0:
            self.segments.clip(w, h)

        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.clip(w, h)

        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.clip(w, h)

    def clipMinMax(self, wmin: int, wmax: int, hmin: int, hmax: int) -> None:
        """限制数据集坐标在指定范围内。"""
        if self._bboxes is not None and len(self._bboxes) > 0:
            for box in self._bboxes.boxes:
                box.x1 = self.clip_num(box.x1, wmin, wmax)
                box.y1 = self.clip_num(box.y1, hmin, hmax)
                box.x2 = self.clip_num(box.x2, wmin, wmax)
                box.y2 = self.clip_num(box.y2, hmin, hmax)

        if self.segments is not None and len(self.segments) > 0:
            for seg in self.segments.segments:
                seg.points[:, 0] = np.clip(seg.points[:, 0], wmin, wmax)
                seg.points[:, 1] = np.clip(seg.points[:, 1], hmin, hmax)

        if self.keypoints is not None and len(self.keypoints) > 0:
            for kp in self.keypoints.keypoints:
                kp.points[:, 0] = np.clip(kp.points[:, 0], wmin, wmax)
                kp.points[:, 1] = np.clip(kp.points[:, 1], hmin, hmax)

        if self.obbs is not None and len(self.obbs) > 0:
            for obb in self.obbs.obbs:
                obb.points[:, 0] = np.clip(obb.points[:, 0], wmin, wmax)
                obb.points[:, 1] = np.clip(obb.points[:, 1], hmin, hmax)

    def remove_zero_area_boxes(self) -> Optional[torch.Tensor]:
        """移除面积为0的标签。"""
        self.getBoundingRect()
        if self._bboxes is None or len(self._bboxes) == 0:
            return None

        areas = self.bbox_areas
        good = [a > 0 for a in areas]

        if not all(good):
            good_indices = [i for i in range(len(self._bboxes)) if good[i]]
            self._bboxes = self._bboxes[good_indices]

            if self.segments is not None and len(self.segments) > 0:
                good_segments = [self.segments.segments[i] for i in good_indices]
                self._segments = Segments(good_segments) if good_segments else None

            if self.keypoints is not None and len(self.keypoints) > 0:
                good_keypoints = [self.keypoints.keypoints[i] for i in good_indices]
                self._keypoints = KeyPoints(good_keypoints) if good_keypoints else None

            if self.obbs is not None and len(self.obbs) > 0:
                good_obbs = [self.obbs.obbs[i] for i in good_indices]
                self._obbs = OBBS(good_obbs) if good_obbs else None

            self.getBoundingRect()

        return good

    def remove_same_point_segments(self) -> None:
        """移除相同点的分割。"""
        if self.segments is None or len(self.segments) == 0:
            return

        for seg in self.segments.segments:
            seg.remove_duplicate_points()

    def get_cls_list(self) -> list:
        """获取每个实例的类别索引列表。

        分类任务返回 ``[classify_cls]``；
        其他任务从主要数据类型（segments > keypoints > obbs > bboxes）提取 cls。

        Returns:
            类别索引列表。
        """
        if self.classify_cls >= 0:
            return [self.classify_cls]
        if self._segments and len(self._segments) > 0:
            return [seg.cls for seg in self._segments.segments]
        elif self._keypoints and len(self._keypoints) > 0:
            return [kp.cls for kp in self._keypoints.keypoints]
        elif self._obbs and len(self._obbs) > 0:
            return [obb.cls for obb in self._obbs.obbs]
        elif self._bboxes is not None and len(self._bboxes) > 0:
            return [box.cls for box in self._bboxes.boxes]
        return []

    def get_save_data(self) -> dict:
        """获取用于保存的全部标注数据。

        自动调用 getBoundingRect() 确保 bboxes 最新，
        提取并归一化各类型坐标数据供 ``DatasetModel.Save_label`` 使用。

        分类任务时仅返回 classify 数据，bboxes/segments 等均为空。

        Returns:
            字典，键: bboxes, segments, keypoints, obbs, classify, cls, cls_names。
        """
        cls_list = self.get_cls_list()
        cls_names = list(self.names.values())

        # 分类任务：无需提取几何数据
        if self.classify_cls >= 0:
            return {
                "bboxes": None,
                "segments": None,
                "keypoints": None,
                "obbs": None,
                "classify": np.array([self.classify_cls, self.classify_conf], dtype=np.float32),
                "cls": cls_list,
                "cls_names": cls_names,
            }

        self.getBoundingRect()

        ori_shape = self.ori_shape or (0, 0)
        w, h = ori_shape[1], ori_shape[0]
        is_norm = self.normalized

        bboxes = (self.bboxes.get_save_data(w, h, is_norm)
                  if self.bboxes is not None and len(self.bboxes) > 0 else None)
        segments = (self.segments.get_save_data(w, h, is_norm)
                    if self.segments is not None and len(self.segments) > 0 else None)
        keypoints = (self.keypoints.get_save_data(w, h, is_norm)
                     if self.keypoints is not None and len(self.keypoints) > 0 else None)
        obbs = (self.obbs.get_save_data(w, h, is_norm)
                if self.obbs is not None and len(self.obbs) > 0 else None)

        return {
            "bboxes": bboxes,
            "segments": segments,
            "keypoints": keypoints,
            "obbs": obbs,
            "classify": None,
            "cls": cls_list,
            "cls_names": cls_names,
        }

    def getBoundingRect(self) -> None:
        """根据分割或关键点计算边界框。"""
        if self.segments is not None and len(self.segments) > 0:
            # 从分割计算边界框
            self._bboxes = self.segments.to_bboxes()  # Bboxes 对象 (xyxy 格式)
        elif self.keypoints is not None and len(self.keypoints) > 0:
            # 从关键点计算边界框
            self._bboxes = self.keypoints.to_bboxes()  # Bboxes 对象 (xyxy 格式)
        elif self.obbs is not None and len(self.obbs) > 0:
            # 从定向框计算边界框
            self._bboxes = self.obbs.to_bboxes()  # Bboxes 对象 (xyxy 格式)

    def __len__(self) -> int:
        """返回实例数量。"""
        self.getBoundingRect()
        return len(self._bboxes) if self._bboxes is not None else 0

    def fliplr(self, w: int) -> None:
        """水平翻转坐标。

        Args:
            w: 图像宽度
        """
        if self._bboxes is not None and len(self._bboxes) > 0:
            for box in self._bboxes.boxes:
                box.fliplr(w)

        if self.segments is not None and len(self.segments) > 0:
            self.segments.fliplr(w)

        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.fliplr(w)

        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.fliplr(w)

    def flipud(self, h: int) -> None:
        """垂直翻转坐标。

        Args:
            h: 图像高度
        """
        if self._bboxes is not None and len(self._bboxes) > 0:
            for box in self._bboxes.boxes:
                box.flipud(h)

        if self.segments is not None and len(self.segments) > 0:
            self.segments.flipud(h)

        if self.keypoints is not None and len(self.keypoints) > 0:
            self.keypoints.flipud(h)

        if self.obbs is not None and len(self.obbs) > 0:
            self.obbs.flipud(h)

    def update(
        self,
        bboxes: Optional[Union[torch.Tensor, np.ndarray]] = None,
        segments: Optional[list] = None,
        keypoints: Optional[Union[torch.Tensor, np.ndarray]] = None,
        obbs: Optional[Union[torch.Tensor, np.ndarray, list]] = None,
    ) -> None:
        """更新实例变量。

        Args:
            bboxes: 边界框数据
            segments: 分割数据
            keypoints: 关键点数据
            obbs: 定向框数据
        """
        if bboxes is not None:
            boxes = self._array_to_boxes(bboxes)
            self._bboxes = Bboxes(boxes)
        if segments is not None:
            self.segments = segments
        if keypoints is not None:
            self.keypoints = keypoints
        if obbs is not None:
            self.obbs = obbs

    def __getitem__(self, index: Union[int, slice]) -> "AnnotationInstances":
        """取出指定的实例。

        Args:
            index: 索引（int、slice 或数组）

        Returns:
            AnnotationInstances: 新的实例对象
        """
        # 处理 bboxes
        bboxes = None
        if self._bboxes is not None and len(self._bboxes) > 0:
            result = self._bboxes[index]
            bboxes = Bboxes([result]) if isinstance(index, int) else result

        # 处理 segments
        segments = None
        if self.segments is not None and len(self.segments) > 0:
            result = self.segments[index]
            segments = Segments([result]) if isinstance(index, int) else result

        # 处理 keypoints
        keypoints = None
        if self.keypoints is not None and len(self.keypoints) > 0:
            result = self.keypoints[index]
            keypoints = KeyPoints([result]) if isinstance(index, int) else result

        # 处理 obbs
        obbs = None
        if self.obbs is not None and len(self.obbs) > 0:
            result = self.obbs[index]
            obbs = OBBS([result]) if isinstance(index, int) else result

        return AnnotationInstances(
            bboxes=bboxes,
            segments=segments,
            keypoints=keypoints,
            obbs=obbs,
            normalized=self.normalized
        )

    def save(self, label_file: Union[str, Path], cls: list, w: int, h: int) -> None:
        """保存标签到文件。

        Args:
            label_file: 标签文件路径
            cls: 类别列表
            w: 图像宽度
            h: 图像高度
        """
        self.getBoundingRect()  # 获取最新矩形框

        if self._bboxes is None or len(self._bboxes) == 0:
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
            with open(label_file, "w") as f:
                f.write("")  # 空白标签
            return

        texts = []
        for i in range(len(self._bboxes)):
            box = self._bboxes.boxes[i]

            # 裁剪并归一化坐标（不修改源数据）
            if self.normalized:
                x1 = max(0, min(box.x1, 1))
                y1 = max(0, min(box.y1, 1))
                x2 = max(0, min(box.x2, 1))
                y2 = max(0, min(box.y2, 1))
            else:
                x1 = max(0, min(box.x1, w)) / w
                y1 = max(0, min(box.y1, h)) / h
                x2 = max(0, min(box.x2, w)) / w
                y2 = max(0, min(box.y2, h)) / h

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w_box = x2 - x1
            h_box = y2 - y1

            line = (cls[i], cx, cy, w_box, h_box)

            if self.segments and len(self.segments) > 0:
                pts = self.segments.segments[i].points.copy()
                if not self.normalized:
                    pts[:, 0] = np.clip(pts[:, 0], 0, w) / w
                    pts[:, 1] = np.clip(pts[:, 1], 0, h) / h
                else:
                    pts[:, 0] = np.clip(pts[:, 0], 0, 1)
                    pts[:, 1] = np.clip(pts[:, 1], 0, 1)
                line = (cls[i], *pts.flatten().tolist())
            elif self.keypoints and len(self.keypoints) > 0:
                kp = self.keypoints.keypoints[i].points.copy()
                if not self.normalized:
                    kp[:, 0] = np.clip(kp[:, 0], 0, w) / w
                    kp[:, 1] = np.clip(kp[:, 1], 0, h) / h
                else:
                    kp[:, 0] = np.clip(kp[:, 0], 0, 1)
                    kp[:, 1] = np.clip(kp[:, 1], 0, 1)
                line = (cls[i], *kp.flatten().tolist())
            elif self.obbs and len(self.obbs) > 0:
                obb = self.obbs.obbs[i].points.copy()
                if not self.normalized:
                    obb[:, 0] = np.clip(obb[:, 0], 0, w) / w
                    obb[:, 1] = np.clip(obb[:, 1], 0, h) / h
                else:
                    obb[:, 0] = np.clip(obb[:, 0], 0, 1)
                    obb[:, 1] = np.clip(obb[:, 1], 0, 1)
                line = (cls[i], *obb.flatten().tolist())

            texts.append(("%g " * len(line)).rstrip() % line)

        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        with open(label_file, "w") as f:
            f.writelines(text + "\n" for text in texts)

    @classmethod
    def concatenate(cls, instances_list: List["AnnotationInstances"]) -> "AnnotationInstances":
        """连接多个 AnnotationInstances 对象为一个。

        Args:
            instances_list: 要连接的 AnnotationInstances 对象列表

        Returns:
            AnnotationInstances: 包含连接后的所有数据的新 AnnotationInstances 对象
        """
        assert isinstance(instances_list, (list, tuple)), "instances_list 必须是列表或元组"

        if not instances_list:
            return cls()

        assert all(isinstance(instance, AnnotationInstances) for instance in instances_list), \
            "所有项目都必须是 AnnotationInstances 对象"

        if len(instances_list) == 1:
            return instances_list[0]

        use_keypoint = any(ins.keypoints is not None for ins in instances_list)
        use_segment = any(ins.segments is not None for ins in instances_list)
        use_obb = any(ins.obbs is not None for ins in instances_list)
        normalized = instances_list[0].normalized

        # 连接 boxes
        bboxes_list = [ins.bboxes for ins in instances_list if ins.bboxes is not None]
        cat_boxes = Bboxes.concatenate(bboxes_list).bboxes if bboxes_list else None

        # 连接 segments
        cat_segments = None
        if use_segment:
            all_segs = []
            for ins in instances_list:
                if ins.segments is not None and len(ins.segments) > 0:
                    all_segs.extend(ins.segments.segments)
            cat_segments = Segments(all_segs) if all_segs else None

        # 连接 keypoints
        cat_keypoints = None
        if use_keypoint:
            all_kps = []
            for ins in instances_list:
                if ins.keypoints is not None and len(ins.keypoints) > 0:
                    all_kps.extend(ins.keypoints.keypoints)
            cat_keypoints = KeyPoints(all_kps) if all_kps else None

        # 连接 obbs
        cat_obbs = None
        if use_obb:
            all_obbs = []
            for ins in instances_list:
                if ins.obbs is not None and len(ins.obbs) > 0:
                    all_obbs.extend(ins.obbs.obbs)
            cat_obbs = OBBS(all_obbs) if all_obbs else None

        return cls(cat_boxes, cat_segments, cat_keypoints, cat_obbs, normalized)
