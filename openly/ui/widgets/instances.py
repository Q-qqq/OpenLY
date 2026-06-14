import shutil
from typing import List, Union

import cv2

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from pathlib import Path
from openly.ui.commons.widget_utils import getcat
from ultralytics.utils.instance import Bboxes,Instances
from ultralytics.utils.ops import  segments2boxes, xyxy2xywh,xywh2xyxy
from ultralytics.data.utils import IMG_FORMATS
import numpy as np
import copy
import torch
from openly.ui.widgets.geometry import cvImg2Qpix, generate_distinct_colors, segment2Box, segmentArea, twoPoints2box




class QBboxes(Bboxes):
    def __init__(self, bboxes, format="xyxy") -> None:
        if bboxes is None:
            self.bboxes = torch.tensor([], dtype=torch.float32)
            self.format = format
        else:
            super().__init__(bboxes, format)


    def translateVer(self, box_i, ori_y, y):
        """移动上边或下边
              0-----1
              |  4  |
              2-----3"""
        if self.format == "xyxy":
            x1, y1, x2, y2 = self.bboxes[box_i]
        else:
            x1, y1, x2, y2 = xywh2xyxy(self.bboxes[box_i])
        self.setItem(box_i, x1, min(ori_y, y), x2, max(ori_y, y), "xyxy")


    def translateHor(self, box_i, ori_x, x):
        """移动左边或右边"""
        if self.format == "xyxy":
            x1, y1, x2, y2 = self.bboxes[box_i]
        else:
            x1, y1, x2, y2 = xywh2xyxy(self.bboxes[box_i])
        self.setItem(box_i, min(ori_x, x), y1, max(ori_x, x), y2, "xyxy")

    def translatePoint(self, box_i, ori_x, ori_y, x, y):
        """移动点"""
        self.setItem(box_i, min(ori_x, x), min(ori_y, y), max(ori_x, x),  max(ori_y, y), "xyxy")

    def moveBox(self,box_i, center_x, center_y):
        if self.format == "xywh":
            x, y, w, h = self.bboxes[box_i]
        else:
            x,y,w,h = xyxy2xywh(self.bboxes[box_i])
        self.setItem(box_i, center_x, center_y, w, h, "xywh")
    
    def addBox(self, box, format):
        old_format = self.format
        self.convert(format)
        cat = getcat(box)
        self.bboxes = cat(
            (self.bboxes, box), 0) if len(self.bboxes) else box
        self.convert(old_format)

    def __getitem__(self, index) -> "Bboxes":
        """
        取出一个指定的检测框的BBoxes类或者一个集合的检测框BBoxes类
        :param index（int,slice or np.ndarray）: 指定检测框的索引
        :return: 指定检测框的BBoxes类
        """
        if isinstance(index, int):
            return QBboxes(self.bboxes[index].view(1,-1))

        b = self.bboxes[index]
        assert b.ndim == 2, f"对于指定的Bboxes{index},无法返回一个正常的二维矩阵"
        return QBboxes(b)


    def setItem(self, *args):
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
            i,x1,y1,x2,y2,format = args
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


class QInstances(Instances):
    def __init__(self, bboxes=None, segments=None, keypoints=None, bbox_format="xywh", normalized=True):
        """
        :param bboxes(ndarray):  目标检测框[N,4]
        :param segments(list|ndarray): 分割坐标[N,m,2]
        :param keypoints(ndarray): 关键点坐标[N,17,3]
        :param bbox_format:目标检测框格式
        :param normalized:是否归一化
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

    def scale(self, scale_w, scale_h, bbox_only=False):
        '''对数据集进行缩放'''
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

    def denormalize(self,w,h):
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

    def normalize(self, w, h):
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

    def add_padding(self, padw, padh):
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

    def setItem(self, i, instance):
        if instance.bboxes is not None:
            self._bboxes.setItem(i, instance.bboxes, instance._bboxes.format)

        if instance.segments is not None:
            self.segments[i] = instance.segments[0]

        if instance.keypoints is not None:
            if instance.keypoints.ndim == 2:
                instance.keypoints = instance.keypoints[None, :]
            self.keypoints[i] = instance.keypoints[0]

    def clip_num(self, num, mi, ma):
        """限制一个数字的上下限"""
        if num < mi:
            return mi
        elif num > ma:
            return ma
        else:
            return num

    def segments_area(self, w, h):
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

    def clip(self,w,h):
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

    def clipMinMax(self, wmin, wmax, hmin, hmax):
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

    def remove_zero_area_boxes(self):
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

    def remove_same_point_segments(self):
        for i in range(len(self.segments)):
            uni, ind = np.unique(self.segments[i].sum(1), 1)
            self.segments[i] = self.segments[i][np.sort(ind)]


    def getBoundingRect(self):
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
        


    def __len__(self):
        self.getBoundingRect()
        return len(self._bboxes) if self._bboxes is not None else 0



    def __getitem__(self, index) -> "QInstances":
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

    def save(self, label_file, cls, w, h):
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
    def concatenate(cls, instances_list: List["Instances"], axis=0) -> "Instances":
        """
        Concatenate a list of Instances objects into a single Instances object.

        Args:
            instances_list (List[Instances]): A list of Instances objects to concatenate.
            axis (int, optional): The axis along which the arrays will be concatenated.

        Returns:
            (Instances): A new Instances object containing the concatenated bounding boxes,
                       segments, and keypoints if present.

        Note:
            The `Instances` objects in the list should have the same properties, such as
            the format of the bounding boxes, whether keypoints are present, and if the
            coordinates are normalized.
        """
        assert isinstance(instances_list, (list, tuple))
        if not instances_list:
            return cls(np.empty(0))
        assert all(isinstance(instance, Instances) for instance in instances_list)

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




