from typing import List, Optional, Union

import numpy as np

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from pathlib import Path
from openly.ui.commons.widget_utils import getcat
from ultralytics.utils.ops import segments2boxes, xyxy2xywh, xywh2xyxy

import torch
from openly.ui.widgets.geometry import segmentArea




class QBboxes:
    """自定义 Bboxes 类，支持多种边界框格式和操作。"""
    
    def __init__(self, bboxes: Optional[Union[torch.Tensor, np.ndarray]] = None, format: str = "xyxy") -> None:
        """初始化边界框对象。
        
        Args:
            bboxes: 边界框数据，形状 (N, 4) 的数组或张量或 None
            format: 边界框格式，支持 'xyxy', 'xywh', 'ltwh'，默认 'xyxy'
        """
        if bboxes is None:
            self.bboxes = torch.tensor([], dtype=torch.float32)
        else:
            self.bboxes = torch.as_tensor(bboxes, dtype=torch.float32) if not isinstance(bboxes, torch.Tensor) else bboxes
        self.format = format

    # ── 属性 ────────────────────────────────────────────────
    
    def __len__(self) -> int:
        """返回边界框数量。"""
        return len(self.bboxes) if self.bboxes is not None and self.bboxes.numel() > 0 else 0

    # ── 格式转换 ────────────────────────────────────────────

    def convert(self, format: str = "xyxy") -> None:
        """转换边界框格式。
        
        Args:
            format: 目标格式 'xyxy', 'xywh', 'ltwh'
        """
        assert format in ["xyxy", "xywh", "ltwh"], f"Unsupported format: {format}"
        if format == self.format or len(self) == 0:
            return
        
        if self.format == "xyxy":
            if format == "xywh":
                self.bboxes = torch.cat([
                    (self.bboxes[:, :2] + self.bboxes[:, 2:]) / 2,  # center
                    self.bboxes[:, 2:] - self.bboxes[:, :2]  # width, height
                ], dim=1)
            elif format == "ltwh":
                self.bboxes = torch.cat([
                    self.bboxes[:, :2],  # left, top
                    self.bboxes[:, 2:] - self.bboxes[:, :2]  # width, height
                ], dim=1)
        elif self.format == "xywh":
            if format == "xyxy":
                self.bboxes = torch.cat([
                    self.bboxes[:, :2] - self.bboxes[:, 2:] / 2,  # top-left
                    self.bboxes[:, :2] + self.bboxes[:, 2:] / 2  # bottom-right
                ], dim=1)
            elif format == "ltwh":
                self.bboxes = torch.cat([
                    self.bboxes[:, :2] - self.bboxes[:, 2:] / 2,  # left, top
                    self.bboxes[:, 2:]  # width, height
                ], dim=1)
        elif self.format == "ltwh":
            if format == "xyxy":
                self.bboxes = torch.cat([
                    self.bboxes[:, :2],  # top-left
                    self.bboxes[:, :2] + self.bboxes[:, 2:]  # bottom-right
                ], dim=1)
            elif format == "xywh":
                self.bboxes = torch.cat([
                    self.bboxes[:, :2] + self.bboxes[:, 2:] / 2,  # center
                    self.bboxes[:, 2:]  # width, height
                ], dim=1)
        
        self.format = format

    # ── 操作 ────────────────────────────────────────────────

    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标。
        
        Args:
            scale: int, float, tuple 或 list，长度应为 4 或 1
        """
        if isinstance(scale, (int, float)):
            self.bboxes *= scale
        elif isinstance(scale, (tuple, list)):
            assert len(scale) == 4, "scale tuple/list must have length 4"
            self.bboxes = self.bboxes * torch.tensor(scale, dtype=self.bboxes.dtype, device=self.bboxes.device)

    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量。
        
        Args:
            offset: int, float, tuple 或 list，长度应为 4 或 1
        """
        if isinstance(offset, (int, float)):
            self.bboxes += offset
        elif isinstance(offset, (tuple, list)):
            assert len(offset) == 4, "offset tuple/list must have length 4"
            self.bboxes = self.bboxes + torch.tensor(offset, dtype=self.bboxes.dtype, device=self.bboxes.device)

    def areas(self) -> torch.Tensor:
        """计算边界框面积。
        
        Returns:
            torch.Tensor: 面积数组，形状为 (N,)
        """
        if len(self) == 0:
            return torch.tensor([])
        
        if self.format == "xyxy":
            return (self.bboxes[:, 2] - self.bboxes[:, 0]) * (self.bboxes[:, 3] - self.bboxes[:, 1])
        elif self.format == "xywh":
            return self.bboxes[:, 2] * self.bboxes[:, 3]
        elif self.format == "ltwh":
            return self.bboxes[:, 2] * self.bboxes[:, 3]

    # ── 索引 ────────────────────────────────────────────────


    def translateVer(self, box_i: int, ori_y: float, y: float) -> None:
        """移动上边或下边
              0-----1
              |  4  |
              2-----3"""
        if self.format == "xyxy":
            x1, y1, x2, y2 = self.bboxes[box_i]
        else:
            x1, y1, x2, y2 = xywh2xyxy(self.bboxes[box_i])
        self.setItem(box_i, x1, min(ori_y, y), x2, max(ori_y, y), "xyxy")


    def translateHor(self, box_i: int, ori_x: float, x: float) -> None:
        """移动左边或右边"""
        if self.format == "xyxy":
            x1, y1, x2, y2 = self.bboxes[box_i]
        else:
            x1, y1, x2, y2 = xywh2xyxy(self.bboxes[box_i])
        self.setItem(box_i, min(ori_x, x), y1, max(ori_x, x), y2, "xyxy")

    def translatePoint(self, box_i: int, ori_x: float, ori_y: float, x: float, y: float) -> None:
        """移动点"""
        self.setItem(box_i, min(ori_x, x), min(ori_y, y), max(ori_x, x),  max(ori_y, y), "xyxy")

    def moveBox(self, box_i: int, center_x: float, center_y: float) -> None:
        if self.format == "xywh":
            x, y, w, h = self.bboxes[box_i]
        else:
            x,y,w,h = xyxy2xywh(self.bboxes[box_i])
        self.setItem(box_i, center_x, center_y, w, h, "xywh")
    
    def addBox(self, box: Union[torch.Tensor, np.ndarray], format: str) -> None:
        old_format = self.format
        self.convert(format)
        cat = getcat(box)
        self.bboxes = cat(
            (self.bboxes, box), 0) if len(self.bboxes) else box
        self.convert(old_format)

    # ── 索引 ────────────────────────────────────────────────

    def __getitem__(self, index: Union[int, slice]) -> "QBboxes":
        """获取指定索引的边界框。
        
        Args:
            index: int, slice, numpy array 或 torch tensor
            
        Returns:
            QBboxes: 新的 QBboxes 对象
        """
        if isinstance(index, int):
            return QBboxes(self.bboxes[index].view(1, -1), self.format)
        
        b = self.bboxes[index]
        assert b.ndim == 2, f"Expected 2D array, got {b.ndim}D for index {index}"
        return QBboxes(b, self.format)


    def setItem(self, *args) -> None:
        """设置指定索引的边界框坐标。"""
        if len(args) == 3:
            box_i, box, format = args
            assert len(box) == 1
            old_format = self.format
            if self.format != format:
                self.convert(format)
            self.bboxes[box_i] = box[0]
            if self.format != old_format:
                self.convert(old_format)
        elif len(args) == 5:
            i, x1, y1, x2, y2 = args
            self.bboxes[i, 0] = x1
            self.bboxes[i, 1] = y1
            self.bboxes[i, 2] = x2
            self.bboxes[i, 3] = y2
        elif len(args) == 6:
            i, x1, y1, x2, y2, format = args
            if self.format == format:
                self.bboxes[i, 0] = x1
                self.bboxes[i, 1] = y1
                self.bboxes[i, 2] = x2
                self.bboxes[i, 3] = y2
            elif self.format != format:
                old_format = self.format
                if format == "xyxy":
                    self.convert("xyxy")
                elif format == "xywh":
                    self.convert("xywh")
                self.bboxes[i, 0] = x1
                self.bboxes[i, 1] = y1
                self.bboxes[i, 2] = x2
                self.bboxes[i, 3] = y2
                if self.format != old_format:
                    self.convert(old_format)

    @classmethod
    def concatenate(cls, boxes_list: List["QBboxes"], axis: int = 0) -> "QBboxes":
        """连接多个 QBboxes 对象为一个。
        
        Args:
            boxes_list: QBboxes 对象列表
            axis: 连接轴，默认 0
            
        Returns:
            QBboxes: 合并后的新 QBboxes 对象
        """
        assert isinstance(boxes_list, (list, tuple))
        if not boxes_list:
            return cls(torch.empty((0, 4)))
        assert all(isinstance(box, QBboxes) for box in boxes_list)
        
        if len(boxes_list) == 1:
            return boxes_list[0]
        
        # 确保所有框的格式一致
        format = boxes_list[0].format
        cat_boxes = torch.cat([box.bboxes for box in boxes_list], dim=axis)
        return cls(cat_boxes, format)


class QInstances:
    """自定义 Instances 类，支持边界框、分割、关键点等多任务数据。"""
    
    def __init__(
        self,
        bboxes: Optional[Union[torch.Tensor, np.ndarray]] = None,
        segments: Optional[list] = None,
        keypoints: Optional[torch.Tensor] = None,
        bbox_format: str = "xywh",
        normalized: bool = True,
    ) -> None:
        """初始化实例对象。
        
        Args:
            bboxes: 目标检测框 [N,4]，可为 None
            segments: 分割坐标 [N,m,2] 列表，可为 None
            keypoints: 关键点坐标 [N,17,3]，可为 None
            bbox_format: 边界框格式，默认 'xywh'
            normalized: 是否为归一化坐标，默认 True
        """
        self.normalized = normalized
        self.segments = segments
        self.keypoints = keypoints
        self._bboxes = None
        if bboxes is None or not len(bboxes):
            self.getBoundingRect()
            if not self._bboxes:
                self._bboxes = QBboxes(bboxes=None, format=bbox_format)
        else:
            self._bboxes = QBboxes(bboxes=bboxes, format=bbox_format)

    # ── 属性 ────────────────────────────────────────────────
    
    @property
    def bboxes(self) -> Optional[torch.Tensor]:
        """返回边界框数组。"""
        return self._bboxes.bboxes if self._bboxes is not None else None
    
    @property
    def bbox_areas(self) -> torch.Tensor:
        """计算边界框的面积。"""
        self.getBoundingRect()
        if self._bboxes is None or len(self._bboxes) == 0:
            return torch.tensor([])
        self._bboxes.convert("xyxy")
        areas = (self._bboxes.bboxes[:, 2] - self._bboxes.bboxes[:, 0]) * \
                (self._bboxes.bboxes[:, 3] - self._bboxes.bboxes[:, 1])
        return areas

    def scale(self, scale_w: float, scale_h: float, bbox_only: bool = False) -> None:
        """对数据集进行缩放"""
        self._bboxes.mul(scale = (scale_w,scale_h,scale_w,scale_h))
        if bbox_only:
            return
        #分割数据
        if self.segments is not None:
            for i in range(len(self.segments)):
                for j in range(len(self.segments[i])):
                    self.segments[i][j, 0] *= scale_w
                    self.segments[i][j, 1] *= scale_h
        #关键点数据
        if self.keypoints is not None:
            self.keypoints[...,0] *= scale_w
            self.keypoints[...,1] *= scale_h

    def denormalize(self, w: int, h: int) -> None:
        """去除归一化"""
        if not self.normalized:
            return
        if len(self._bboxes):
            self._bboxes.mul(scale=(w, h, w, h))
        if self. segments is not None:
            for i in range(len(self.segments)):
                for j in range(len(self.segments[i])):
                    self.segments[i][j, 0] *= w
                    self.segments[i][j, 1] *= h
        if self.keypoints is not None:
            self.keypoints[...,0] *= w
            self.keypoints[...,1] *= h
        self.normalized = False

    def normalize(self, w: int, h: int) -> None:
        """归一化"""
        if self.normalized:
            return
        if len(self._bboxes):
            self._bboxes.mul(scale=(1/w,1/h,1/w,1/h))
        if self.segments is not None:
            for i in range(len(self.segments)):
                for j in range(len(self.segments[i])):
                    self.segments[i][j, 0] /= w
                    self.segments[i][j, 1] /= h
        if self.keypoints is not None:
            self.keypoints[...,0] /= w
            self.keypoints[...,1] /= h
        self.normalized = True

    def add_padding(self, padw: int, padh: int) -> None:
        assert not self.normalized,"需要在绝对坐标上进行填充"
        assert self._bboxes.format == "xyxy",f"目标检测框格式必须为xyxy"
        self._bboxes.add(offset=(padw,padh,padw,padh))
        if self.segments is not None:
            for i in range(len(self.segments)):
                for j in range(len(self.segments[i])):
                    self.segments[i][j, 0] += padw
                    self.segments[i][j, 1] += padh
        if self.keypoints is not None:
            self.keypoints[..., 0] += padw
            self.keypoints[..., 1] += padh

    def setItem(self, i: int, instance: "QInstances") -> None:
        if instance.bboxes is not None:
            self._bboxes.setItem(i, instance.bboxes, instance._bboxes.format)

        if instance.segments is not None:
            self.segments[i] = instance.segments[0]

        if instance.keypoints is not None:
            if instance.keypoints.ndim == 2:
                instance.keypoints = instance.keypoints[None, :]
            self.keypoints[i] = instance.keypoints[0]

    def clip_num(self, num: float, mi: float, ma: float) -> float:
        """限制一个数字的上下限"""
        if num < mi:
            return mi
        elif num > ma:
            return ma
        else:
            return num

    def segments_area(self, w: int, h: int) -> list:
        old_norm = self.normalized

        area = []
        if self.segments:
            if self.normalized:
                self.denormalize(w, h)
            for segment in self.segments:
                area.append(segmentArea(segment))
        if old_norm != self.normalized:
            self.normalize(w,  h)
        return area

    def clip(self, w: int, h: int) -> None:
        """限制数据集坐标在图像范围内"""
        ori_format = self._bboxes.format
        self.convert_bbox(format="xyxy")
        self.bboxes[:,[0,2]] = self.bboxes[:,[0,2]].clip(0,w)
        self.bboxes[:,[1,3]] = self.bboxes[:,[1,3]].clip(0,h)
        if ori_format != "xyxy":
            self.convert_bbox(format=ori_format)
        if self.segments is not None:
            for i in range(len(self.segments)):
                for j in range(len(self.segments[i])):
                        self.segments[i][j, 0] = self.clip_num(self.segments[i][j][0] , 0, w)
                        self.segments[i][j, 1] = self.clip_num(self.segments[i][j][1] , 0, h)
        if self.keypoints is not None:
            self.keypoints[...,0] = self.keypoints[..., 0].clip(0,w)
            self.keypoints[...,1] = self.keypoints[..., 1].clip(0,h)

    def clipMinMax(self, wmin: int, wmax: int, hmin: int, hmax: int) -> None:
        """限制数据集坐标在图像范围内"""
        old_format = self._bboxes.format
        self.convert_bbox(format="xyxy")
        self.bboxes[:,[0,2]] = self.bboxes[:,[0,2]].clip(wmin,wmax)
        self.bboxes[:,[1,3]] = self.bboxes[:,[1,3]].clip(hmin,hmax)
        if old_format != "xyxy":
            self.convert_bbox(format=old_format)
        if self.segments is not None:
            for i in range(len(self.segments)):
                for j in range(len(self.segments[i])):
                        self.segments[i][j, 0] = self.clip_num(self.segments[i][j][0] , wmin, wmax)
                        self.segments[i][j, 1] = self.clip_num(self.segments[i][j][1] , hmin, hmax)
        if self.keypoints is not None:
            self.keypoints[...,0] = self.keypoints[..., 0].clip(wmin,wmax)
            self.keypoints[...,1] = self.keypoints[..., 1].clip(wmin,wmax)

    def remove_zero_area_boxes(self) -> Optional[torch.Tensor]:
        """移除面积为0的标签"""
        self.getBoundingRect()
        if self._bboxes is not None:
            good = self.bbox_areas > 0
            if not all(good):
                self._bboxes = self._bboxes[good]
                if self.segments is not None and len(self.segments) > 0:
                    for i in range(len(good)):
                        if not good[i]:
                            #if 0 < len(self.segments[i]) < 3:
                            #    continue
                            self.segments.pop(i)
                if self.keypoints is not None:
                    self.keypoints = self.keypoints[good]
            self.getBoundingRect()
            return good

    def remove_same_point_segments(self) -> None:
        for i in range(len(self.segments)):
            uni, ind = np.unique(self.segments[i].sum(1), 1)
            self.segments[i] = self.segments[i][np.sort(ind)]


    def getBoundingRect(self) -> None:
        old_format = self._bboxes.format if self._bboxes else "xywh"
        if self.segments is not None:
            if len(self.segments) > 0:
                bboxes = segments2boxes(self.segments)   #numpy.array (n, 4) xywh
                self._bboxes = QBboxes(bboxes,"xywh")
                if old_format != "xywh":
                    self._bboxes.convert(old_format)
            else:
                self._bboxes = QBboxes(None, old_format)
        elif self.keypoints is not None:
            if len(self.keypoints) > 0:
                bboxes = segments2boxes(self.keypoints[..., :2])
                self._bboxes = QBboxes(bboxes, "xywh")
                if old_format != "xywh":
                    self._bboxes.convert(old_format)
            else:
                self._bboxes = QBboxes(None, old_format)
        


    def __len__(self) -> int:
        self.getBoundingRect()
        return len(self._bboxes) if self._bboxes is not None else 0

    def convert_bbox(self, format: str = "xyxy") -> None:
        """转换边界框格式。
        
        Args:
            format: 目标格式，支持 'xyxy', 'xywh', 'ltwh'
        """
        if self._bboxes is not None:
            self._bboxes.convert(format)

    def fliplr(self, w: int) -> None:
        """水平翻转坐标。
        
        Args:
            w: 图像宽度
        """
        if self._bboxes is not None:
            old_format = self._bboxes.format
            self._bboxes.convert("xyxy")
            self._bboxes.bboxes[:, [0, 2]] = w - self._bboxes.bboxes[:, [2, 0]]
            if old_format != "xyxy":
                self._bboxes.convert(old_format)
        
        if self.segments is not None:
            for i in range(len(self.segments)):
                self.segments[i][:, 0] = w - self.segments[i][:, 0]
        
        if self.keypoints is not None:
            self.keypoints[..., 0] = w - self.keypoints[..., 0]

    def flipud(self, h: int) -> None:
        """垂直翻转坐标。
        
        Args:
            h: 图像高度
        """
        if self._bboxes is not None:
            old_format = self._bboxes.format
            self._bboxes.convert("xyxy")
            self._bboxes.bboxes[:, [1, 3]] = h - self._bboxes.bboxes[:, [3, 1]]
            if old_format != "xyxy":
                self._bboxes.convert(old_format)
        
        if self.segments is not None:
            for i in range(len(self.segments)):
                self.segments[i][:, 1] = h - self.segments[i][:, 1]
        
        if self.keypoints is not None:
            self.keypoints[..., 1] = h - self.keypoints[..., 1]

    def update(
        self,
        bboxes: Optional[Union[torch.Tensor, np.ndarray]] = None,
        segments: Optional[list] = None,
        keypoints: Optional[torch.Tensor] = None,
    ) -> None:
        """更新实例变量。
        
        Args:
            bboxes: 边界框数据
            segments: 分割数据
            keypoints: 关键点数据
        """
        if bboxes is not None:
            self._bboxes = QBboxes(bboxes, format=self._bboxes.format if self._bboxes else "xywh")
        if segments is not None:
            self.segments = segments
        if keypoints is not None:
            self.keypoints = keypoints



    def __getitem__(self, index: Union[int, slice]) -> "QInstances":
        """
        取出指定的instance
        :param index:（int，slice or np.array）
        :return:
        """
        if self.segments is not None:
            segments = [self.segments[index]] if len(self.segments) else self.segments
        else:
            segments = None
        keypoints = self.keypoints[index] if self.keypoints is not None else None

        bboxes = self.bboxes[index] if self._bboxes is not None else None  #属性方法property
        bbox_format = self._bboxes.format if self._bboxes is not None else "xyxy"
        return QInstances(bboxes=bboxes,
                         segments=segments,
                         keypoints=keypoints,
                         bbox_format=bbox_format,
                         normalized=self.normalized)

    def save(self, label_file: Union[str, Path], cls: list, w: int, h: int) -> None:
        self.getBoundingRect()  #获取最新矩形框
        if self._bboxes and len(self._bboxes):
            self.clip(w, h)
            old_norm = self.normalized
            if not self.normalized:
                self.normalize(w, h)  # 归一化
            self._bboxes.convert("xywh")
            texts = []
            for i in range(len(self._bboxes)):
                line = (cls[i], *(
                    self.bboxes[i].view(-1) if isinstance(self.bboxes[i], torch.Tensor) else self.bboxes[i].reshape(
                        -1)))
                if self.segments:
                    line = (cls[i], *(
                        self.segments[i].view(-1) if isinstance(self.segments[i], torch.Tensor) else self.segments[
                            i].reshape(-1)))
                elif self.keypoints:
                    line = (cls[i], *(self.keypoints[i].view(-1) if isinstance(self.keypoints[i], torch.Tensor) else
                                        self.keypoints[i].reshape(-1)))
                texts.append(("%g " * len(line)).rstrip() % line)
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
            with open(label_file, "w") as f:
                f.writelines(text + "\n" for text in texts)
            if old_norm:
                self.normalize(w, h)
            else:
                self.denormalize(w, h)
        else:
            with open(label_file, "w") as f:
                f.write("")    #空白标签

    @classmethod
    def concatenate(cls, instances_list: List["QInstances"], axis: int = 0) -> "QInstances":
        """
        连接多个 QInstances 对象为一个。

        Args:
            instances_list (List[QInstances]): 要连接的 QInstances 对象列表
            axis (int, optional): 连接轴，默认为 0

        Returns:
            (QInstances): 包含连接后的边界框、分割和关键点的新 QInstances 对象
        """
        assert isinstance(instances_list, (list, tuple))
        if not instances_list:
            return cls(np.empty(0))
        assert all(isinstance(instance, QInstances) for instance in instances_list)

        if len(instances_list) == 1:
            return instances_list[0]

        use_keypoint = instances_list[0].keypoints is not None
        use_segment = instances_list[0].segments is not None
        bbox_format = instances_list[0]._bboxes.format
        normalized = instances_list[0].normalized

        cat_boxes = np.concatenate([ins.bboxes for ins in instances_list], axis=axis)
        if use_segment:
            cat_segments = [seg for b in instances_list for seg in b.segments]
        else:
            cat_segments = None
        cat_keypoints = np.concatenate([b.keypoints for b in instances_list], axis=axis) if use_keypoint else None
        return cls(cat_boxes, cat_segments, cat_keypoints, bbox_format, normalized)




