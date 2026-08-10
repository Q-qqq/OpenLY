from __future__ import annotations

import math
from typing import List, Optional, Union

import numpy as np
import torch

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from pathlib import Path

from openly.share.datamodel.LYBox import Box, Bboxes
from openly.share.datamodel.LyClassify import LyClassify
from openly.share.datamodel.LYOBB import OBB, OBBS
from openly.share.datamodel.LYSegment import Segment, Segments
from openly.share.datamodel.LYKeyPoint import KeyPoint, KeyPoints


class AnnotationInstances:
    """自定义 Instances 类，支持边界框、分割、关键点、定向框等多任务数据。"""

    @staticmethod
    def _array_to_obbs(
        arr: Union[list, torch.Tensor, np.ndarray],
        cls: Union[np.ndarray, torch.Tensor, list] = None,
        conf: Union[np.ndarray, torch.Tensor, list] = None,
    ) -> Optional[OBBS]:
        """将列表或数组转换为 OBBS 对象。

        Args:
            arr: OBB 数据列表或数组，每个元素形状为 [4, 2]。
            cls: 每个 OBB 的类别索引数组，长度与 arr 一致；为 None 时默认 -1。
            conf: 每个 OBB 的置信度数组，长度与 arr 一致；为 None 时默认 -1.0。

        Returns:
            OBBS 对象或 None。
        """
        if arr is None or (isinstance(arr, list) and len(arr) == 0):
            return None

        clses = AnnotationInstances._normalize_classes(cls)
        confs = AnnotationInstances._normalize_confs(conf)

        obbs = []
        if isinstance(arr, list):
            for i, item in enumerate(arr):
                if item is not None and len(item) > 0:
                    obbs.append(OBB(item, cls=clses[i] if i < len(clses) else -1,
                                    conf=confs[i] if i < len(confs) else -1.0))
        else:
            if isinstance(arr, torch.Tensor):
                arr = arr.cpu().numpy()
            arr = np.atleast_2d(arr.astype(np.float32))
            if arr.ndim == 2:
                arr = arr[np.newaxis, :, :]
            for i in range(arr.shape[0]):
                if len(arr[i]) > 0:
                    obbs.append(OBB(arr[i], cls=clses[i] if i < len(clses) else -1,
                                    conf=confs[i] if i < len(confs) else -1.0))

        return OBBS(obbs) if obbs else None

    @staticmethod
    def _array_to_boxes(
        arr: Union[torch.Tensor, np.ndarray],
        cls: Union[np.ndarray, torch.Tensor, list] = None,
        conf: Union[np.ndarray, torch.Tensor, list] = None,
    ) -> Optional[List[Box]]:
        """将张量或数组转换为 Box 对象列表（xyxy 格式）。

        Args:
            arr: 边界框数组 [N, 4]（xyxy 格式）。
            cls: 每个 Box 的类别索引数组，长度与 arr 一致；为 None 时默认 -1。
            conf: 每个 Box 的置信度数组，长度与 arr 一致；为 None 时默认 -1.0。

        Returns:
            Box 对象列表或 None。
        """
        if arr is None or not len(arr):
            return None
        if isinstance(arr, torch.Tensor):
            arr = arr.cpu().numpy()

        clses = AnnotationInstances._normalize_classes(cls)
        confs = AnnotationInstances._normalize_confs(conf)

        arr = np.atleast_2d(arr)
        boxes = []
        for i, row in enumerate(arr):
            if len(row) >= 4:
                boxes.append(Box(row[0], row[1], row[2], row[3],
                                 cls=clses[i] if i < len(clses) else -1,
                                 conf=confs[i] if i < len(confs) else -1.0))
        return boxes if boxes else None

    @staticmethod
    def _array_to_segments(
        arr: Union[list, torch.Tensor, np.ndarray],
        cls: Union[np.ndarray, torch.Tensor, list] = None,
        conf: Union[np.ndarray, torch.Tensor, list] = None,
    ) -> Optional[Segments]:
        """将列表或数组转换为 Segments 对象。

        Args:
            arr: 分割数据列表或数组。
            cls: 每个 Segment 的类别索引数组，长度与 arr 一致；为 None 时默认 -1。
            conf: 每个 Segment 的置信度数组，长度与 arr 一致；为 None 时默认 -1.0。

        Returns:
            Segments 对象或 None。
        """
        if arr is None or (isinstance(arr, list) and len(arr) == 0):
            return None

        clses = AnnotationInstances._normalize_classes(cls)
        confs = AnnotationInstances._normalize_confs(conf)

        segments = []
        if isinstance(arr, list):
            for i, item in enumerate(arr):
                if item is not None and len(item) > 0:
                    segments.append(Segment(item, cls=clses[i] if i < len(clses) else -1,
                                            conf=confs[i] if i < len(confs) else -1.0))
        else:
            arr = np.atleast_2d(arr) if isinstance(arr, np.ndarray) else arr
            for i in range(len(arr)):
                if len(arr[i]) > 0:
                    segments.append(Segment(arr[i], cls=clses[i] if i < len(clses) else -1,
                                            conf=confs[i] if i < len(confs) else -1.0))

        return Segments(segments) if segments else None

    @staticmethod
    def _array_to_keypoints(
        arr: Union[torch.Tensor, np.ndarray],
        cls: Union[np.ndarray, torch.Tensor, list] = None,
        conf: Union[np.ndarray, torch.Tensor, list] = None,
    ) -> Optional[KeyPoints]:
        """将张量或数组转换为 KeyPoints 对象。

        Args:
            arr: 关键点数据张量或数组，形状为 [N, M, 3] 或 [N, 3]。
            cls: 每个 KeyPoint 的类别索引数组，长度与 arr 一致；为 None 时默认 -1。
            conf: 每个 KeyPoint 的置信度数组，长度与 arr 一致；为 None 时默认 -1.0。

        Returns:
            KeyPoints 对象或 None。
        """
        if arr is None or not len(arr):
            return None

        if isinstance(arr, torch.Tensor):
            arr = arr.cpu().numpy()

        clses = AnnotationInstances._normalize_classes(cls)
        confs = AnnotationInstances._normalize_confs(conf)

        arr = np.atleast_2d(arr.astype(np.float32))

        if arr.ndim == 2:
            arr = arr[:, np.newaxis, :]

        keypoints = []
        for i in range(arr.shape[0]):
            keypoints.append(KeyPoint(arr[i], cls=clses[i] if i < len(clses) else -1,
                                      conf=confs[i] if i < len(confs) else -1.0))

        return KeyPoints(keypoints) if keypoints else None

    @staticmethod
    def _normalize_classes(
        cls: Union[np.ndarray, torch.Tensor, list] = None,
    ) -> np.ndarray:
        """将类别输入统一为 numpy 数组。

        Args:
            cls: 类别索引列表/数组/张量，可为 None。

        Returns:
            1D numpy int 数组；为 None 时返回空数组。
        """
        if cls is None:
            return np.array([], dtype=int)
        if isinstance(cls, torch.Tensor):
            cls = cls.cpu().numpy()
        return np.atleast_1d(np.array(cls, dtype=int))

    @staticmethod
    def _normalize_confs(
        conf: Union[np.ndarray, torch.Tensor, list] = None,
    ) -> np.ndarray:
        """将置信度输入统一为 numpy 数组。

        Args:
            conf: 置信度列表/数组/张量，可为 None。

        Returns:
            1D numpy float32 数组；为 None 时返回空数组。
        """
        if conf is None:
            return np.array([], dtype=np.float32)
        if isinstance(conf, torch.Tensor):
            conf = conf.cpu().numpy()
        return np.atleast_1d(np.array(conf, dtype=np.float32))

    @staticmethod
    def _to_classify(cls: int, conf: float = -1.0) -> LyClassify:
        """根据类别索引和置信度创建 LyClassify 对象。

        Args:
            cls: 类别索引。
            conf: 置信度，默认 -1.0。

        Returns:
            LyClassify 对象。
        """
        return LyClassify(cls=cls, conf=conf)

    def __init__(
        self,
        bboxes: Optional[Bboxes] = None,
        segments: Optional[Segments] = None,
        keypoints: Optional[KeyPoints] = None,
        obbs: Optional[OBBS] = None,
        classify: Optional[LyClassify] = None,
        normalized: bool = True,
        class_names: list[str] | None = None,
        ori_shape: Optional[tuple] = None,
        im_file: str = "",
    ) -> None:
        """初始化实例对象。

        Args:
            bboxes: Bboxes 对象，可为 None。
            segments: Segments 对象，可为 None。
            keypoints: KeyPoints 对象，可为 None。
            obbs: OBBS 对象，可为 None。
            classify: LyClassify 分类结果对象，可为 None（默认 cls=-1, conf=-1.0）。
            normalized: 是否为归一化坐标，默认 True。
            class_names: 类别名称列表。
            ori_shape: 原始图像尺寸 (height, width)。
            im_file: 图像文件路径。
        """
        self.normalized = normalized
        self.class_names: list[str] = class_names if class_names is not None else []
        self.ori_shape: Optional[tuple] = ori_shape
        self.im_file: str = im_file
        self._classify = classify if classify is not None else LyClassify()

        self._segments = segments
        self._keypoints = keypoints
        self._obbs = obbs

        if bboxes is not None:
            self._bboxes = bboxes
        else:
            self._bboxes = None
            self.getBoundingRect()
            if not self._bboxes:
                self._bboxes = Bboxes(bboxes=None)

    # ── 属性 ────────────────────────────────────────────────

    def class_name(self, cls_id: int) -> str:
        """获取类别名称。"""
        if 0 <= cls_id < len(self.class_names):
            return self.class_names[cls_id]
        return str(cls_id)

    @property
    def classify(self) -> LyClassify:
        """返回分类结果 LyClassify 对象。"""
        return self._classify

    @property
    def classify_cls(self) -> int:
        """返回分类类别索引（向后兼容属性，委托到 self._classify.cls）。"""
        return self._classify.cls

    @classify_cls.setter
    def classify_cls(self, value: int) -> None:
        self._classify.cls = value

    @property
    def classify_conf(self) -> float:
        """返回分类置信度（向后兼容属性，委托到 self._classify.conf）。"""
        return self._classify.conf

    @classify_conf.setter
    def classify_conf(self, value: float) -> None:
        self._classify.conf = value

    @property
    def bboxes(self) -> Optional[Bboxes]:
        """返回 Bboxes 对象。"""
        return self._bboxes

    @bboxes.setter
    def bboxes(self, value: Optional[Bboxes]) -> None:
        """设置 bboxes。"""
        self._bboxes = value

    @property
    def segments(self) -> Optional[Segments]:
        """返回 Segments 对象。"""
        return self._segments

    @segments.setter
    def segments(self, value: Optional[Segments]) -> None:
        """设置 segments。"""
        self._segments = value

    @property
    def keypoints(self) -> Optional[KeyPoints]:
        """返回 KeyPoints 对象。"""
        return self._keypoints

    @keypoints.setter
    def keypoints(self, value: Optional[KeyPoints]) -> None:
        """设置 keypoints。"""
        self._keypoints = value

    @property
    def obbs(self) -> Optional[OBBS]:
        """返回 OBBS 对象。"""
        return self._obbs

    @obbs.setter
    def obbs(self, value: Optional[OBBS]) -> None:
        """设置 obbs。"""
        self._obbs = value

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

    def transform_coords(
        self,
        rect_w: float,
        rect_h: float,
        offset_x: float = 0,
        offset_y: float = 0,
        src_w: float = 0,
        src_h: float = 0,
    ) -> None:
        """将坐标统一变换到目标矩形区域。

        自动识别当前坐标系：
        - 归一化 [0,1]：``scale(rect_w, rect_h)`` 后 ``add_padding``
        - 绝对像素：``scale(rect_w/src_w, rect_h/src_h)`` 后 ``add_padding``

        Args:
            rect_w: 目标矩形宽度。
            rect_h: 目标矩形高度。
            offset_x: x 方向偏移（像素）。
            offset_y: y 方向偏移（像素）。
            src_w: 源图像宽度（仅非归一化时需要）。
            src_h: 源图像高度（仅非归一化时需要）。
        """
        if self.normalized:
            self.scale(rect_w, rect_h, bbox_only=False)
            self.normalized = False
        elif src_w > 0 and src_h > 0:
            self.scale(rect_w / src_w, rect_h / src_h, bbox_only=False)
        else:
            raise ValueError(
                f"transform_coords: 非归一化坐标需要 src_w/src_h，"
                f"当前 src_w={src_w} src_h={src_h}"
            )
        self.add_padding(offset_x, offset_y)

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

    def convert_bbox(self, fmt: str) -> None:
        """bbox 格式转换（兼容 ultralytics Instances 接口）。

        Bboxes 内部始终为 xyxy，此方法为兼容性空操作。

        Args:
            fmt: 目标格式（如 "xyxy"），忽略。
        """
        pass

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
        if self._classify.cls >= 0:
            return [self._classify.cls]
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
        cls_names = self.class_names

        # 分类任务：无需提取几何数据
        if self._classify.cls >= 0:
            return {
                "bboxes": None,
                "segments": None,
                "keypoints": None,
                "obbs": None,
                "classify": np.array([self._classify.cls, self._classify.conf], dtype=np.float32),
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

    # ── 实例增删 ──────────────────────────────────────────────

    def add_instance(self, instance: Box | Segment | KeyPoint | OBB) -> None:
        """添加一个标注实例，自动识别类型并同步 bboxes。

        一个 AnnotationInstances 同时只存在一种主类型
        （segments / keypoints / obbs / bboxes），此方法根据类型自动分发。

        Args:
            instance: Box、Segment、KeyPoint 或 OBB 对象。
        """
        if isinstance(instance, Box):
            if self._bboxes is None or len(self._bboxes) == 0:
                self._bboxes = Bboxes([instance])
            else:
                self._bboxes.addBox(instance)
        elif isinstance(instance, Segment):
            if self._segments is None:
                self._segments = Segments([instance])
            else:
                self._segments.addSegment(instance)
            self.getBoundingRect()
        elif isinstance(instance, KeyPoint):
            nkpt = len(instance)
            ndim = instance.points.shape[1]
            if self._keypoints is None:
                self._keypoints = KeyPoints([instance], nkpt=nkpt, ndim=ndim)
            else:
                self._keypoints.addKeyPoint(instance)
            self.getBoundingRect()
        elif isinstance(instance, OBB):
            if self._obbs is None:
                self._obbs = OBBS([instance])
            else:
                self._obbs.addOBB(instance)
            self.getBoundingRect()
        else:
            raise TypeError(f"不支持的类型: {type(instance)}")

    def remove_instance(self, index: int) -> None:
        """移除指定索引的标注实例，自动识别类型并同步 bboxes。

        按 segments > keypoints > obbs > bboxes 顺序查找。

        Args:
            index: 实例索引。
        """
        for attr, cls in [
            ('_segments', Segments),
            ('_keypoints', KeyPoints),
            ('_obbs', OBBS),
            ('_bboxes', Bboxes),
        ]:
            data = getattr(self, attr)
            if data is not None and 0 <= index < len(data):
                n = len(data)
                keep = [data[i] for i in range(n) if i != index]
                if attr == '_bboxes':
                    setattr(self, attr, cls(keep) if keep else cls(None))
                else:
                    setattr(self, attr, cls(keep) if keep else None)
                    self.getBoundingRect()
                    if self._segments is None and self._keypoints is None and self._obbs is None:
                        self._bboxes = Bboxes(None)
                return

    def clear_instances(self) -> None:
        """清空所有标注实例。"""
        self._segments = None
        self._keypoints = None
        self._obbs = None
        self._bboxes = Bboxes(None)

    def __len__(self) -> int:
        """返回实例数量。"""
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
        bboxes: Optional[Bboxes] = None,
        segments: Optional[Segments] = None,
        keypoints: Optional[KeyPoints] = None,
        obbs: Optional[OBBS] = None,
    ) -> None:
        """更新实例变量。

        Args:
            bboxes: Bboxes 对象。
            segments: Segments 对象。
            keypoints: KeyPoints 对象。
            obbs: OBBS 对象。
        """
        if bboxes is not None:
            self._bboxes = bboxes
        if segments is not None:
            self._segments = segments
        if keypoints is not None:
            self._keypoints = keypoints
        if obbs is not None:
            self._obbs = obbs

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
            classify=self._classify,
            normalized=self.normalized,
            class_names=self.class_names,
            ori_shape=self.ori_shape,
            im_file=self.im_file,
        )

    def _clip_normalize_points(
        self, pts: np.ndarray, w: float, h: float
    ) -> np.ndarray:
        """裁剪并归一化点坐标（不修改源数据）。

        Args:
            pts: [N, 2] 或 [N, 3] 点数组。
            w: 图像宽度。
            h: 图像高度。

        Returns:
            归一化后的点数组副本。
        """
        pts = pts.copy()
        if not self.normalized:
            pts[:, 0] = np.clip(pts[:, 0], 0, w) / w
            pts[:, 1] = np.clip(pts[:, 1], 0, h) / h
        else:
            pts[:, 0] = np.clip(pts[:, 0], 0, 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, 1)
        return pts

    @staticmethod
    def _corners_to_xywhr(corners: np.ndarray) -> tuple[float, float, float, float, float]:
        """将 OBB 四角点转换为 xywhr 参数。

        Args:
            corners: [4, 2] 角点数组。

        Returns:
            (cx, cy, w, h, angle) 元组，angle 为弧度。
        """
        cx = float(np.mean(corners[:, 0]))
        cy = float(np.mean(corners[:, 1]))
        v1 = corners[1] - corners[0]  # 底边向量
        v2 = corners[3] - corners[0]  # 左边向量
        w = float(np.linalg.norm(v1))
        h = float(np.linalg.norm(v2))
        angle = float(math.atan2(v1[1], v1[0]))
        return cx, cy, w, h, angle

    def get_yolo_data(self) -> list[tuple]:
        """获取 YOLO 格式的标签数据。

        根据数据类型自动选择输出格式：
        - bbox: ``(cls, cx, cy, w, h)``
        - segment: ``(cls, x1, y1, x2, y2, ...)``
        - keypoint: ``(cls, x1, y1, v1, x2, y2, v2, ...)``
        - obb: ``(cls, cx, cy, w, h, angle)``

        当存在非默认置信度（≠ -1.0）时，统一在所有行尾追加 conf，
        保证文件内每行列数一致。

        Returns:
            YOLO 格式的标签行列表，每行为一个 tuple。
            无标签时返回空列表。

        Raises:
            ValueError: 非归一化坐标且 ``ori_shape`` 为 None 时抛出。
        """
        self.getBoundingRect()  # 获取最新矩形框

        if self._bboxes is None or len(self._bboxes) == 0:
            return []

        # 解析图像尺寸（仅在非归一化时需要）
        if not self.normalized:
            if self.ori_shape is None:
                raise ValueError(
                    "get_yolo_data: 非归一化坐标需要 ori_shape，但当前为 None。"
                    "请先设置 instances.ori_shape = (height, width)。"
                )
            w, h = self.ori_shape[1], self.ori_shape[0]
        else:
            w, h = 0, 0  # 归一化时不需要实际尺寸

        cls_list = self.get_cls_list()
        lines = []
        confs: list[float] = []
        for i in range(len(self._bboxes)):
            box = self._bboxes.boxes[i]
            c = cls_list[i] if i < len(cls_list) else 0
            conf = -1.0  # 默认值

            # 裁剪并归一化 bbox 坐标
            if self.normalized:
                x1 = max(0.0, min(box.x1, 1.0))
                y1 = max(0.0, min(box.y1, 1.0))
                x2 = max(0.0, min(box.x2, 1.0))
                y2 = max(0.0, min(box.y2, 1.0))
            else:
                x1 = max(0.0, min(box.x1, w)) / w
                y1 = max(0.0, min(box.y1, h)) / h
                x2 = max(0.0, min(box.x2, w)) / w
                y2 = max(0.0, min(box.y2, h)) / h

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w_box = x2 - x1
            h_box = y2 - y1

            if self.segments and len(self.segments) > 0 and i < len(self.segments):
                seg = self.segments.segments[i]
                pts = self._clip_normalize_points(seg.points, w, h)
                conf = seg.conf
                line = (c, *pts.flatten().tolist())
            elif self.keypoints and len(self.keypoints) > 0 and i < len(self.keypoints):
                kp_obj = self.keypoints.keypoints[i]
                kp = self._clip_normalize_points(kp_obj.points, w, h)
                conf = kp_obj.conf
                line = (c, *kp.flatten().tolist())
            elif self.obbs and len(self.obbs) > 0 and i < len(self.obbs):
                obb_obj = self.obbs.obbs[i]
                obb_pts = self._clip_normalize_points(obb_obj.points, w, h)
                conf = obb_obj.conf
                # 四角点 → xywhr（YOLO OBB 标准格式）
                cx_o, cy_o, w_o, h_o, angle = self._corners_to_xywhr(obb_pts)
                line = (c, cx_o, cy_o, w_o, h_o, angle)
            else:
                conf = box.conf
                line = (c, cx, cy, w_box, h_box)

            lines.append(line)
            confs.append(conf)

        # 置信度全部存在时，统一追加到所有行
        if all(c != -1.0 for c in confs):
            lines = [(*ln, cf) for ln, cf in zip(lines, confs)]

        return lines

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

        return cls(
            cat_boxes, cat_segments, cat_keypoints, cat_obbs,
            classify=instances_list[0]._classify,
            normalized=normalized,
            class_names=instances_list[0].class_names,
            ori_shape=instances_list[0].ori_shape,
            im_file=instances_list[0].im_file,
        )
