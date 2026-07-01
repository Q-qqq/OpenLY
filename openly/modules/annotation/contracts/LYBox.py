from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import torch


class Box:
    """边界框单元类，总是以 xyxy 格式存储坐标。

    坐标总是最小化处理，保证 x1 < x2, y1 < y2
    """

    def __init__(
        self,
        x1: Optional[float],
        y1: Optional[float],
        x2: Optional[float],
        y2: Optional[float],
        cls: int = -1,
        conf: float = 0.0,
    ):
        """初始化 Box，坐标会自动调整为 min/max 形式。"""
        self.setBox(x1, y1, x2, y2)
        self.cls: int = cls
        self.conf: float = conf

    def setBox(self, x1: float, y1: float, x2: float, y2: float) -> None:
        """设置边界框坐标，自动处理最小最大值。"""
        self.x1 = min(x1, x2)
        self.y1 = min(y1, y2)
        self.x2 = max(x1, x2)
        self.y2 = max(y1, y2)
    
    def to_tensor(self) -> torch.Tensor:
        """转换为张量 [x1, y1, x2, y2]"""
        return torch.tensor([self.x1, self.y1, self.x2, self.y2], dtype=torch.float32)
    
    def to_list(self) -> list:
        """转换为列表 [x1, y1, x2, y2]"""
        return [self.x1, self.y1, self.x2, self.y2]
    
    def to_tuple(self) -> tuple:
        """转换为元组 (x1, y1, x2, y2)"""
        return (self.x1, self.y1, self.x2, self.y2)
    
    def area(self) -> float:
        """计算边界框面积"""
        return (self.x2 - self.x1) * (self.y2 - self.y1)
    
    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标"""
        if isinstance(scale, (int, float)):
            self.x1 *= scale
            self.y1 *= scale
            self.x2 *= scale
            self.y2 *= scale
        elif isinstance(scale, (tuple, list)):
            assert len(scale) == 4, "scale tuple/list must have length 4"
            self.x1 *= scale[0]
            self.y1 *= scale[1]
            self.x2 *= scale[2]
            self.y2 *= scale[3]
    
    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量"""
        if isinstance(offset, (int, float)):
            self.x1 += offset
            self.y1 += offset
            self.x2 += offset
            self.y2 += offset
        elif isinstance(offset, (tuple, list)):
            assert len(offset) == 4, "offset tuple/list must have length 4"
            self.x1 += offset[0]
            self.y1 += offset[1]
            self.x2 += offset[2]
            self.y2 += offset[3]
    
    def clip(self, w: int, h: int) -> None:
        """限制坐标在图像范围内 [0, w] × [0, h]"""
        self.x1 = max(0, min(self.x1, w))
        self.y1 = max(0, min(self.y1, h))
        self.x2 = max(0, min(self.x2, w))
        self.y2 = max(0, min(self.y2, h))
    
    def fliplr(self, w: int) -> None:
        """水平翻转"""
        self.x1, self.x2 = w - self.x2, w - self.x1
    
    def flipud(self, h: int) -> None:
        """垂直翻转"""
        self.y1, self.y2 = h - self.y2, h - self.y1
    
    def translate(self, dx: float, dy: float) -> None:
        """平移边界框"""
        self.x1 += dx
        self.y1 += dy
        self.x2 += dx
        self.y2 += dy
    
    def __repr__(self) -> str:
        return f"Box(x1={self.x1}, y1={self.y1}, x2={self.x2}, y2={self.y2})"
    
    @staticmethod
    def from_xywh(x: float, y: float, w: float, h: float) -> "Box":
        """从 xywh 格式创建 Box（中心坐标和宽高）"""
        half_w = w / 2
        half_h = h / 2
        return Box(x - half_w, y - half_h, x + half_w, y + half_h)
    
    @staticmethod
    def from_ltwh(l: float, t: float, w: float, h: float) -> "Box":
        """从 ltwh 格式创建 Box（左上角和宽高）"""
        return Box(l, t, l + w, t + h)
    
    def to_xywh(self) -> tuple:
        """转换为 xywh 格式（中心坐标和宽高）"""
        cx = (self.x1 + self.x2) / 2
        cy = (self.y1 + self.y2) / 2
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        return (cx, cy, w, h)
    
    def to_ltwh(self) -> tuple:
        """转换为 ltwh 格式（左上角和宽高）"""
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        return (self.x1, self.y1, w, h)
    

class Bboxes:
    """自定义 Bboxes 类，使用 Box 对象作为边界框单元。内部总是使用 xyxy 格式。"""
    
    def __init__(self, bboxes: Optional[List[Box]] = None) -> None:
        """初始化边界框对象。
        
        Args:
            bboxes: Box 对象列表，或 None
        """
        self._boxes: List[Box] = []
        
        if bboxes is not None:
            if isinstance(bboxes, list):
                if len(bboxes) > 0:
                    assert isinstance(bboxes[0], Box), "List 中所有元素必须是 Box 对象"
                self._boxes = bboxes.copy()
            else:
                raise TypeError(f"Expected List[Box] or None, got {type(bboxes)}")

    # ── 属性 ────────────────────────────────────────────────
    
    @property
    def bboxes(self) -> torch.Tensor:
        """返回边界框张量（xyxy 格式），用于向后兼容。"""
        if len(self._boxes) == 0:
            return torch.tensor([], dtype=torch.float32).reshape(0, 4)
        
        data = [box.to_tensor() for box in self._boxes]
        return torch.stack(data) if data else torch.tensor([], dtype=torch.float32).reshape(0, 4)
    
    @property
    def boxes(self) -> List[Box]:
        """返回 Box 对象列表"""
        return self._boxes
    
    def __len__(self) -> int:
        """返回边界框数量。"""
        return len(self._boxes)

    # ── 操作 ────────────────────────────────────────────────

    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标。
        
        Args:
            scale: int, float, tuple 或 list，长度应为 4 或 1
        """
        for box in self._boxes:
            box.mul(scale)

    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量。
        
        Args:
            offset: int, float, tuple 或 list，长度应为 4 或 1
        """
        for box in self._boxes:
            box.add(offset)

    def areas(self) -> torch.Tensor:
        """计算边界框面积。
        
        Returns:
            torch.Tensor: 面积数组，形状为 (N,)
        """
        if len(self) == 0:
            return torch.tensor([], dtype=torch.float32)
        
        areas = [box.area() for box in self._boxes]
        return torch.tensor(areas, dtype=torch.float32)

    # ── 坐标调整 ────────────────────────────────────────────

    def translateVer(self, box_i: int, ori_y: float, y: float) -> None:
        """移动上边或下边
              0-----1
              |  4  |
              2-----3"""
        box = self._boxes[box_i]
        self.setItemCoords(box_i, box.x1, min(ori_y, y), box.x2, max(ori_y, y))

    def translateHor(self, box_i: int, ori_x: float, x: float) -> None:
        """移动左边或右边"""
        box = self._boxes[box_i]
        self.setItemCoords(box_i, min(ori_x, x), box.y1, max(ori_x, x), box.y2)

    def translatePoint(self, box_i: int, ori_x: float, ori_y: float, x: float, y: float) -> None:
        """移动点"""
        self.setItemCoords(box_i, min(ori_x, x), min(ori_y, y), max(ori_x, x), max(ori_y, y))

    def moveBox(self, box_i: int, center_x: float, center_y: float) -> None:
        """移动到新的中心位置"""
        box = self._boxes[box_i]
        w = box.x2 - box.x1
        h = box.y2 - box.y1
        half_w = w / 2
        half_h = h / 2
        self.setItemCoords(box_i, center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h)
    
    def addBox(self, box: Box) -> None:
        """添加一个 Box 对象。
        
        Args:
            box: Box 对象
        """
        if not isinstance(box, Box):
            raise TypeError(f"Expected Box, got {type(box)}")
        self._boxes.append(box)

    # ── 索引 ────────────────────────────────────────────────

    def __getitem__(self, index: Union[int, slice, List[int]]) -> Union[Box, "Bboxes"]:
        """获取指定索引的边界框。

        Args:
            index: int, slice 或 List[int]

        Returns:
            int: Box 对象
            slice/List[int]: 新的 Bboxes 对象
        """
        if isinstance(index, int):
            if index < 0:
                index = len(self._boxes) + index
            return self._boxes[index]
        elif isinstance(index, slice):
            return Bboxes(self._boxes[index])
        elif isinstance(index, list):
            selected_boxes = [self._boxes[i] for i in index]
            return Bboxes(selected_boxes)
        else:
            raise TypeError(f"Unsupported index type: {type(index)}")

    def setItem(self, i: int, box: Box) -> None:
        """设置指定索引的 Box 对象。
        
        Args:
            i: 索引
            box: Box 对象
        """
        if not isinstance(box, Box):
            raise TypeError(f"Expected Box, got {type(box)}")
        self._boxes[i] = box

    def setItemCoords(self, i: int, x1: float, y1: float, x2: float, y2: float) -> None:
        """用 xyxy 坐标设置指定索引的边界框。

        Args:
            i: 索引
            x1, y1, x2, y2: 左上角和右下角坐标
        """
        self._boxes[i] = Box(x1, y1, x2, y2)

    def setItemData(self, i: int, x1: float, y1: float, x2: float, y2: float) -> None:
        """设置指定索引的边界框坐标，保留 cls 和 conf。

        Args:
            i: 索引
            x1, y1, x2, y2: 左上角和右下角坐标
        """
        box = self._boxes[i]
        box.setBox(x1, y1, x2, y2)

    @classmethod
    def concatenate(cls, boxes_list: List["Bboxes"]) -> "Bboxes":
        """连接多个 Bboxes 对象为一个。

        Args:
            boxes_list: Bboxes 对象列表

        Returns:
            Bboxes: 合并后的新 Bboxes 对象
        """
        assert isinstance(boxes_list, (list, tuple))
        if not boxes_list:
            return cls(None)
        assert all(isinstance(box, Bboxes) for box in boxes_list)

        if len(boxes_list) == 1:
            return cls(boxes_list[0].boxes.copy())

        all_boxes = []
        for Bboxes in boxes_list:
            all_boxes.extend(Bboxes.boxes)

        return cls(all_boxes)

    # ── 保存数据 ────────────────────────────────────────────

    def get_save_data(self, w: int = 1, h: int = 1, normalized: bool = True) -> np.ndarray:
        """获取用于保存的归一化 bbox 数据（xywh 格式）。

        将内部 xyxy 格式转换为 YOLO 保存格式 (cx, cy, w, h)，
        并根据 normalized 参数进行归一化处理。

        Args:
            w: 图像宽度（仅 normalized=False 时使用）。
            h: 图像高度（仅 normalized=False 时使用）。
            normalized: 坐标是否已归一化。

        Returns:
            [N, 4] 数组，每行 [cx, cy, w, h]，归一化到 [0,1]。
        """
        if len(self) == 0:
            return np.empty((0, 4), dtype=np.float32)
        data = np.zeros((len(self), 4), dtype=np.float32)
        for i, box in enumerate(self._boxes):
            if normalized:
                x1 = max(0.0, min(float(box.x1), 1.0))
                y1 = max(0.0, min(float(box.y1), 1.0))
                x2 = max(0.0, min(float(box.x2), 1.0))
                y2 = max(0.0, min(float(box.y2), 1.0))
            else:
                x1 = max(0.0, min(float(box.x1), float(w))) / float(w)
                y1 = max(0.0, min(float(box.y1), float(h))) / float(h)
                x2 = max(0.0, min(float(box.x2), float(w))) / float(w)
                y2 = max(0.0, min(float(box.y2), float(h))) / float(h)
            data[i, 0] = (x1 + x2) / 2.0
            data[i, 1] = (y1 + y2) / 2.0
            data[i, 2] = x2 - x1
            data[i, 3] = y2 - y1
        return data