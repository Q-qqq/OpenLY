from typing import List, Optional, Union

import numpy as np
import torch
from openly.share.datamodel.LYBox import Box, Bboxes


class Segment:
    """分割单元类，存储分割点集。
    
    格式为 [n, 2]，其中 n 是分割点数，每个点包含 (x, y) 坐标。
    """
    
    def __init__(
        self,
        points: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        cls: int = -1,
        conf: float = -1,
    ):
        """初始化分割对象。

        Args:
            points: 分割点集，形状为 [n, 2]，可为 None
            cls: 类别 ID
            conf: 置信度
        """
        self.cls: int = cls
        self.conf: float = conf
        if points is None:
            self._points = np.empty((0, 2), dtype=np.float32)
        elif isinstance(points, (list, tuple)):
            self._points = np.array(points, dtype=np.float32)
            if self._points.ndim == 1:
                self._points = self._points.reshape(-1, 2)
        elif isinstance(points, torch.Tensor):
            self._points = points.numpy().astype(np.float32)
            if self._points.ndim == 1:
                self._points = self._points.reshape(-1, 2)
        elif isinstance(points, np.ndarray):
            self._points = points.astype(np.float32)
            if self._points.ndim == 1:
                self._points = self._points.reshape(-1, 2)
        else:
            raise TypeError(f"Unsupported type for points: {type(points)}")
    
    @property
    def points(self) -> np.ndarray:
        """返回分割点集 [n, 2]"""
        return self._points
    
    def to_tensor(self) -> torch.Tensor:
        """转换为张量"""
        return torch.from_numpy(self._points).float()
    
    def to_list(self) -> list:
        """转换为列表"""
        return self._points.tolist()
    
    def to_array(self) -> np.ndarray:
        """转换为数组"""
        return self._points.copy()
    
    def __len__(self) -> int:
        """返回分割点数"""
        return len(self._points)
    
    def area(self) -> float:
        """计算分割区域面积（使用鞋带公式）"""
        if len(self._points) < 3:
            return 0.0
        
        x = self._points[:, 0]
        y = self._points[:, 1]
        
        # 鞋带公式计算多边形面积
        area = 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
        return float(area)
    
    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标。
        
        Args:
            scale: int, float, tuple 或 list，长度应为 2 (x,y) 或 1
        """
        if isinstance(scale, (int, float)):
            self._points *= scale
        elif isinstance(scale, (tuple, list)):
            if len(scale) == 2:
                self._points[:, 0] *= scale[0]
                self._points[:, 1] *= scale[1]
            elif len(scale) == 1:
                self._points *= scale[0]
            else:
                raise ValueError("scale tuple/list must have length 1 or 2")
    
    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量。
        
        Args:
            offset: int, float, tuple 或 list，长度应为 2 (dx,dy) 或 1
        """
        if isinstance(offset, (int, float)):
            self._points += offset
        elif isinstance(offset, (tuple, list)):
            if len(offset) == 2:
                self._points[:, 0] += offset[0]
                self._points[:, 1] += offset[1]
            elif len(offset) == 1:
                self._points += offset[0]
            else:
                raise ValueError("offset tuple/list must have length 1 or 2")
    
    def clip(self, w: int, h: int) -> None:
        """限制坐标在图像范围内 [0, w] × [0, h]"""
        self._points[:, 0] = np.clip(self._points[:, 0], 0, w)
        self._points[:, 1] = np.clip(self._points[:, 1], 0, h)
    
    def fliplr(self, w: int) -> None:
        """水平翻转"""
        self._points[:, 0] = w - self._points[:, 0]
    
    def flipud(self, h: int) -> None:
        """垂直翻转"""
        self._points[:, 1] = h - self._points[:, 1]
    
    def translate(self, dx: float, dy: float) -> None:
        """平移分割"""
        self._points[:, 0] += dx
        self._points[:, 1] += dy

    def add_point(self, x: float, y: float) -> None:
        """添加一个点到分割点集末尾。

        Args:
            x: 点的 x 坐标。
            y: 点的 y 坐标。
        """
        pt = np.array([[x, y]], dtype=np.float32)
        self._points = np.concatenate([self._points, pt], axis=0)

    def insert_point(self, idx: int, x: float, y: float) -> None:
        """在指定位置插入一个点。

        Args:
            idx: 插入位置索引。
            x: 点的 x 坐标。
            y: 点的 y 坐标。
        """
        pt = np.array([[x, y]], dtype=np.float32)
        self._points = np.concatenate(
            [self._points[:idx], pt, self._points[idx:]], axis=0)

    def change_point(self, idx: int, x: float, y: float) -> None:
        """修改指定位置的点的坐标。

        Args:
            idx: 点的索引（支持负数索引）。
            x: 新的 x 坐标。
            y: 新的 y 坐标。
        """
        self._points[idx] = [x, y]

    def delete_point(self, idx: int) -> None:
        """删除指定位置的点。

        Args:
            idx: 要删除的点的索引（支持负数索引）。
        """
        if idx < 0:
            idx = len(self._points) + idx
        if idx < 0 or idx >= len(self._points):
            return
        self._points = np.concatenate(
            [self._points[:idx], self._points[idx + 1:]], axis=0)

    def remove_duplicate_points(self) -> None:
        """移除坐标相同的重复点。"""
        if len(self._points) == 0:
            return
        point_sums = self._points.sum(1)
        _, indices = np.unique(point_sums, return_index=True)
        self._points = self._points[np.sort(indices)]
    
    def bounding_box(self) -> Box:
        """计算分割的边界框 (Box 对象，xyxy 格式)。
        
        Returns:
            Box: 边界框对象，如果点集为空返回 Box(0, 0, 0, 0)
        """
        if len(self._points) == 0:
            return Box(0, 0, 0, 0)
        
        x_min = float(np.min(self._points[:, 0]))
        y_min = float(np.min(self._points[:, 1]))
        x_max = float(np.max(self._points[:, 0]))
        y_max = float(np.max(self._points[:, 1]))
        
        return Box(x_min, y_min, x_max, y_max)
    
    def __repr__(self) -> str:
        return f"Segment(points={self._points.shape})"


class Segments:
    """分割集合类，使用 Segment 对象作为分割单元。"""
    
    def __init__(self, segments: Optional[List[Segment]] = None) -> None:
        """初始化分割集合对象。
        
        Args:
            segments: Segment 对象列表，或 None
        """
        self._segments: List[Segment] = []
        
        if segments is not None:
            if isinstance(segments, list):
                if len(segments) > 0:
                    assert isinstance(segments[0], Segment), "List 中所有元素必须是 Segment 对象"
                self._segments = segments.copy()
            else:
                raise TypeError(f"Expected List[Segment] or None, got {type(segments)}")
    
    # ── 属性 ────────────────────────────────────────────────
    
    @property
    def segments(self) -> List[Segment]:
        """返回 Segment 对象列表"""
        return self._segments
    
    def __len__(self) -> int:
        """返回分割数量。"""
        return len(self._segments)
    
    # ── 操作 ────────────────────────────────────────────────
    
    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标。
        
        Args:
            scale: int, float, tuple 或 list，长度应为 2 或 1
        """
        for seg in self._segments:
            seg.mul(scale)
    
    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量。
        
        Args:
            offset: int, float, tuple 或 list，长度应为 2 或 1
        """
        for seg in self._segments:
            seg.add(offset)
    
    def areas(self) -> np.ndarray:
        """计算分割区域面积。
        
        Returns:
            np.ndarray: 面积数组，形状为 (N,)
        """
        if len(self) == 0:
            return np.array([], dtype=np.float32)
        
        areas = [seg.area() for seg in self._segments]
        return np.array(areas, dtype=np.float32)
    
    def to_bboxes(self) -> Bboxes:
        """将所有分割转换为 Bboxes 对象 (xyxy 格式)。
        
        Returns:
            Bboxes: Bboxes 对象
        """
        if len(self) == 0:
            return Bboxes(None)
        
        boxes = [seg.bounding_box() for seg in self._segments]
        return Bboxes(boxes)
    
    def clip(self, w: int, h: int) -> None:
        """限制坐标在图像范围内"""
        for seg in self._segments:
            seg.clip(w, h)
    
    def fliplr(self, w: int) -> None:
        """水平翻转坐标。
        
        Args:
            w: 图像宽度
        """
        for seg in self._segments:
            seg.fliplr(w)
    
    def flipud(self, h: int) -> None:
        """垂直翻转坐标。
        
        Args:
            h: 图像高度
        """
        for seg in self._segments:
            seg.flipud(h)
    
    def addSegment(self, segment: Segment) -> None:
        """添加一个分割对象。
        
        Args:
            segment: Segment 对象
        """
        if not isinstance(segment, Segment):
            raise TypeError(f"Expected Segment, got {type(segment)}")
        self._segments.append(segment)
    
    # ── 索引 ────────────────────────────────────────────────
    
    def __getitem__(self, index: Union[int, slice, List[int]]) -> Union[Segment, "Segments"]:
        """获取指定索引的分割。

        Args:
            index: int, slice 或 List[int]

        Returns:
            int: Segment 对象
            slice/List[int]: 新的 Segments 对象
        """
        if isinstance(index, int):
            if index < 0:
                index = len(self._segments) + index
            return self._segments[index]
        elif isinstance(index, slice):
            return Segments(self._segments[index])
        elif isinstance(index, list):
            selected_segs = [self._segments[i] for i in index]
            return Segments(selected_segs)
        else:
            raise TypeError(f"Unsupported index type: {type(index)}")
    
    def setItem(self, i: int, segment: Segment) -> None:
        """设置指定索引的分割。

        Args:
            i: 索引
            segment: Segment 对象
        """
        if not isinstance(segment, Segment):
            raise TypeError(f"Expected Segment, got {type(segment)}")
        self._segments[i] = segment

    def setItemData(
        self,
        i: int,
        points: np.ndarray | torch.Tensor | list | None = None,
    ) -> None:
        """设置指定索引的分割点集，保留 cls 和 conf。

        Args:
            i: 索引
            points: 分割点集，形状为 [n, 2]
        """
        seg = self._segments[i]
        prev_cls = seg.cls
        prev_conf = seg.conf
        self._segments[i] = Segment(points, cls=prev_cls, conf=prev_conf)
    
    @classmethod
    def concatenate(cls, segments_list: List["Segments"]) -> "Segments":
        """连接多个 Segments 对象为一个。

        Args:
            segments_list: Segments 对象列表

        Returns:
            Segments: 合并后的新 Segments 对象
        """
        assert isinstance(segments_list, (list, tuple))
        if not segments_list:
            return cls(None)
        assert all(isinstance(seg, Segments) for seg in segments_list)

        if len(segments_list) == 1:
            return cls([Segment(seg.points) for seg in segments_list[0].segments])

        all_segs = []
        for Segments in segments_list:
            all_segs.extend(Segments.segments)

        return cls(all_segs)

    # ── 保存数据 ────────────────────────────────────────────

    def get_save_data(self, w: int = 1, h: int = 1, normalized: bool = True) -> list[np.ndarray]:
        """获取用于保存的归一化 segments 数据（扁平化点集）。

        每个 segment 的点集被扁平化为 [x1, y1, x2, y2, ...] 格式，
        坐标归一化到 [0,1] 范围。

        Args:
            w: 图像宽度（仅 normalized=False 时使用）。
            h: 图像高度（仅 normalized=False 时使用）。
            normalized: 坐标是否已归一化。

        Returns:
            扁平化的归一化点集列表，每个元素为一维 float32 数组。
        """
        if len(self) == 0:
            return []
        data = []
        for seg in self._segments:
            pts = seg.points.copy()
            if not normalized:
                pts[:, 0] = np.clip(pts[:, 0], 0, w) / w
                pts[:, 1] = np.clip(pts[:, 1], 0, h) / h
            else:
                pts[:, 0] = np.clip(pts[:, 0], 0, 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, 1)
            data.append(pts.flatten())
        return data
