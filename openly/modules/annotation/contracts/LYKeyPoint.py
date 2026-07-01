from typing import List, Optional, Union

import numpy as np
import torch
from openly.modules.annotation.contracts.LYBox import Box, Bboxes


class KeyPoint:
    """单个对象的关键点集合，格式为 [M, 3]。

    M: 该对象的关键点数量
    3: (x, y, confidence)
    """

    def __init__(
        self,
        keypoints: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        cls: int = -1,
        conf: float = 0.0,
    ):
        """初始化关键点对象。

        Args:
            keypoints: 关键点数据，形状为 [M, 3] 或 [M, 2]，可为 None
                      如果是 [M, 2]，confidence 默认为 1.0
            cls: 类别 ID
            conf: 置信度
        """
        self.cls: int = cls
        self.conf: float = conf
        if keypoints is None:
            self._keypoints = np.empty((0, 3), dtype=np.float32)
        elif isinstance(keypoints, (list, tuple)):
            arr = np.array(keypoints, dtype=np.float32)
            self._keypoints = self._ensure_valid(arr)
        elif isinstance(keypoints, torch.Tensor):
            arr = keypoints.cpu().numpy().astype(np.float32)
            self._keypoints = self._ensure_valid(arr)
        elif isinstance(keypoints, np.ndarray):
            arr = keypoints.astype(np.float32)
            self._keypoints = self._ensure_valid(arr)
        else:
            raise TypeError(f"Unsupported type for keypoints: {type(keypoints)}")

    @staticmethod
    def _ensure_valid(arr: np.ndarray) -> np.ndarray:
        """验证并规范化数组为 [M, 3] 格式。

        支持输入:
            - [3] 或 [2]: 单个关键点 → [1, 3]
            - [M, 3] 或 [M, 2]: M 个关键点
        """
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D")

        if arr.shape[1] == 2:
            confidence = np.ones((arr.shape[0], 1), dtype=np.float32)
            return np.concatenate([arr, confidence], axis=1)
        elif arr.shape[1] == 3:
            return arr
        else:
            raise ValueError(f"Last dimension must be 2 or 3, got {arr.shape[1]}")

    # ── 属性 ────────────────────────────────────────────────

    @property
    def points(self) -> np.ndarray:
        """返回关键点数组 [M, 3]"""
        return self._keypoints

    @property
    def x(self) -> float:
        """第一个关键点的 x 坐标（M=1 时的便捷属性）"""
        return float(self._keypoints[0, 0])

    @x.setter
    def x(self, value: float) -> None:
        self._keypoints[0, 0] = value

    @property
    def y(self) -> float:
        """第一个关键点的 y 坐标（M=1 时的便捷属性）"""
        return float(self._keypoints[0, 1])

    @y.setter
    def y(self, value: float) -> None:
        self._keypoints[0, 1] = value

    @property
    def confidence(self) -> float:
        """第一个关键点的置信度（M=1 时的便捷属性）"""
        return float(self._keypoints[0, 2])

    @confidence.setter
    def confidence(self, value: float) -> None:
        self._keypoints[0, 2] = value

    def __len__(self) -> int:
        """返回关键点数量 M"""
        return self._keypoints.shape[0]

    def to_tensor(self) -> torch.Tensor:
        """转换为张量 [M, 3]"""
        return torch.from_numpy(self._keypoints).float()

    def to_list(self) -> list:
        """转换为列表"""
        return self._keypoints.tolist()

    def to_array(self) -> np.ndarray:
        """转换为数组副本"""
        return self._keypoints.copy()

    # ── 操作 ────────────────────────────────────────────────

    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标（不影响 confidence）。

        Args:
            scale: int, float, tuple 或 list
                  - float/int: 同时缩放 x, y
                  - tuple/list: [scale_x, scale_y] 或 [scale_x, scale_y, scale_conf]
        """
        if isinstance(scale, (int, float)):
            self._keypoints[:, 0] *= scale
            self._keypoints[:, 1] *= scale
        elif isinstance(scale, (tuple, list)):
            if len(scale) >= 1:
                self._keypoints[:, 0] *= scale[0]
            if len(scale) >= 2:
                self._keypoints[:, 1] *= scale[1]
            if len(scale) >= 3:
                self._keypoints[:, 2] *= scale[2]

    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量（不影响 confidence）。

        Args:
            offset: int, float, tuple 或 list
                   - float/int: 同时偏移 x, y
                   - tuple/list: [offset_x, offset_y] 或 [offset_x, offset_y, offset_conf]
        """
        if isinstance(offset, (int, float)):
            self._keypoints[:, 0] += offset
            self._keypoints[:, 1] += offset
        elif isinstance(offset, (tuple, list)):
            if len(offset) >= 1:
                self._keypoints[:, 0] += offset[0]
            if len(offset) >= 2:
                self._keypoints[:, 1] += offset[1]
            if len(offset) >= 3:
                self._keypoints[:, 2] += offset[2]

    def clip(self, w: int, h: int) -> None:
        """限制坐标在图像范围内 [0, w] × [0, h]"""
        self._keypoints[:, 0] = np.clip(self._keypoints[:, 0], 0, w)
        self._keypoints[:, 1] = np.clip(self._keypoints[:, 1], 0, h)
        self._keypoints[:, 2] = np.clip(self._keypoints[:, 2], 0.0, 1.0)

    def fliplr(self, w: int) -> None:
        """水平翻转"""
        self._keypoints[:, 0] = w - self._keypoints[:, 0]

    def flipud(self, h: int) -> None:
        """垂直翻转"""
        self._keypoints[:, 1] = h - self._keypoints[:, 1]

    def translate(self, dx: float, dy: float) -> None:
        """平移关键点"""
        self._keypoints[:, 0] += dx
        self._keypoints[:, 1] += dy

    def bounding_box(self) -> Box:
        """计算关键点的边界框 (Box 对象，xyxy 格式)。

        Returns:
            Box: 边界框对象，如果无关键点返回 Box(0, 0, 0, 0)
        """
        if len(self._keypoints) == 0:
            return Box(0, 0, 0, 0)

        x_min = float(np.min(self._keypoints[:, 0]))
        y_min = float(np.min(self._keypoints[:, 1]))
        x_max = float(np.max(self._keypoints[:, 0]))
        y_max = float(np.max(self._keypoints[:, 1]))

        return Box(x_min, y_min, x_max, y_max)

    def __repr__(self) -> str:
        return f"KeyPoint(num_keypoints={len(self)})"


class KeyPoints:
    """关键点集合类，存储多个对象的关键点。

    内部为 List[KeyPoint]，每个 KeyPoint 对应一个对象的 [M, 3] 关键点。
    """

    def __init__(
        self,
        keypoints: Optional[Union[List[KeyPoint], np.ndarray, torch.Tensor]] = None,
        nkpt: Optional[int] = None,
        ndim: Optional[int] = None,
    ) -> None:
        """初始化关键点集合对象。

        Args:
            keypoints: KeyPoint 对象列表、[N, M, 3] 数组，或 None
            nkpt: 每个对象的关键点数量
            ndim: 关键点维度（2 或 3）

        Raises:
            TypeError: 如果 keypoints 中的元素不是 KeyPoint 对象
            ValueError: 如果 keypoints 中的 KeyPoint 对象具有不同的点数量
        """
        self.nkpt: Optional[int] = nkpt
        self.ndim: Optional[int] = ndim
        self._keypoints_list: List[KeyPoint] = []

        if keypoints is not None:
            if isinstance(keypoints, list):
                if len(keypoints) > 0:
                    assert isinstance(keypoints[0], KeyPoint), "List 中所有元素必须是 KeyPoint 对象"
                    self._validate_num_keypoints(keypoints)
                self._keypoints_list = keypoints.copy()
            elif isinstance(keypoints, (np.ndarray, torch.Tensor)):
                # [N, M, 3] or [N, M, 2] 数组 → List[KeyPoint]
                if isinstance(keypoints, torch.Tensor):
                    arr = keypoints.cpu().numpy().astype(np.float32)
                else:
                    arr = keypoints.astype(np.float32)

                if arr.ndim == 2:
                    # [N, 3] → [N, 1, 3]
                    arr = arr[:, np.newaxis, :]
                elif arr.ndim != 3:
                    raise ValueError(f"Expected 2D or 3D array, got {arr.ndim}D")

                for i in range(arr.shape[0]):
                    self._keypoints_list.append(KeyPoint(arr[i]))
            else:
                raise TypeError(f"Expected List[KeyPoint], array, or None, got {type(keypoints)}")

    def _validate_num_keypoints(self, keypoints: List[KeyPoint]) -> None:
        """验证所有 KeyPoint 对象具有相同的关键点数量。

        Args:
            keypoints: KeyPoint 对象列表

        Raises:
            ValueError: 如果 KeyPoint 对象具有不同的关键点数量
        """
        if len(keypoints) == 0:
            return

        num_kps = len(keypoints[0])
        for i, kp in enumerate(keypoints):
            if len(kp) != num_kps:
                raise ValueError(
                    f"KeyPoint at index {i} has {len(kp)} keypoints, "
                    f"but expected {num_kps} keypoints to match the first KeyPoint"
                )

    def _get_expected_num_keypoints(self) -> int:
        """获取期望的关键点数量。

        Returns:
            int: 关键点数量，如果集合为空则返回 0
        """
        if len(self._keypoints_list) == 0:
            return 0
        return len(self._keypoints_list[0])

    # ── 属性 ────────────────────────────────────────────────

    @property
    def keypoints(self) -> List[KeyPoint]:
        """返回 KeyPoint 对象列表"""
        return self._keypoints_list

    @property
    def keypoints_tensor(self) -> torch.Tensor:
        """返回关键点张量 [N, M, 3]"""
        if len(self._keypoints_list) == 0:
            return torch.empty((0, 0, 3), dtype=torch.float32)
        tensors = [kp.to_tensor() for kp in self._keypoints_list]
        return torch.stack(tensors)

    def __len__(self) -> int:
        """返回对象数量 N"""
        return len(self._keypoints_list)

    # ── 操作 ────────────────────────────────────────────────

    def mul(self, scale: Union[int, float, tuple, list]) -> None:
        """按缩放因子乘以坐标。

        Args:
            scale: int, float, tuple 或 list
        """
        for kp in self._keypoints_list:
            kp.mul(scale)

    def add(self, offset: Union[int, float, tuple, list]) -> None:
        """对坐标添加偏移量。

        Args:
            offset: int, float, tuple 或 list
        """
        for kp in self._keypoints_list:
            kp.add(offset)

    def clip(self, w: int, h: int) -> None:
        """限制坐标在图像范围内"""
        for kp in self._keypoints_list:
            kp.clip(w, h)

    def fliplr(self, w: int) -> None:
        """水平翻转坐标。

        Args:
            w: 图像宽度
        """
        for kp in self._keypoints_list:
            kp.fliplr(w)

    def flipud(self, h: int) -> None:
        """垂直翻转坐标。

        Args:
            h: 图像高度
        """
        for kp in self._keypoints_list:
            kp.flipud(h)

    def translate(self, dx: float, dy: float) -> None:
        """平移所有关键点。

        Args:
            dx: x 轴偏移
            dy: y 轴偏移
        """
        for kp in self._keypoints_list:
            kp.translate(dx, dy)

    def to_bboxes(self) -> Bboxes:
        """将所有关键点转换为 Bboxes 对象 (xyxy 格式)。

        返回所有对象的关键点的统一边界框集合。

        Returns:
            Bboxes: 包含所有边界框的 Bboxes 对象
        """
        if len(self) == 0:
            return Bboxes(None)

        boxes = [kp.bounding_box() for kp in self._keypoints_list]
        return Bboxes(boxes)

    def addKeyPoint(self, keypoint: KeyPoint) -> None:
        """添加一个关键点对象。

        Args:
            keypoint: KeyPoint 对象

        Raises:
            TypeError: 如果 keypoint 不是 KeyPoint 对象
            ValueError: 如果 keypoint 的关键点数量与现有的不同
        """
        if not isinstance(keypoint, KeyPoint):
            raise TypeError(f"Expected KeyPoint, got {type(keypoint)}")

        if len(self._keypoints_list) == 0:
            self._keypoints_list.append(keypoint)
            return

        expected = self._get_expected_num_keypoints()
        if len(keypoint) != expected:
            raise ValueError(
                f"Cannot add KeyPoint with {len(keypoint)} keypoints. "
                f"Expected {expected} keypoints to match existing KeyPoints"
            )

        self._keypoints_list.append(keypoint)

    # ── 索引 ────────────────────────────────────────────────

    def __getitem__(self, index: Union[int, slice, List[int]]) -> Union[KeyPoint, "KeyPoints"]:
        """获取指定索引的关键点对象。

        Args:
            index: int, slice 或 List[int]

        Returns:
            int: KeyPoint 对象
            slice/List[int]: 新的 KeyPoints 对象
        """
        if isinstance(index, int):
            if index < 0:
                index = len(self._keypoints_list) + index
            return self._keypoints_list[index]
        elif isinstance(index, slice):
            return KeyPoints(self._keypoints_list[index])
        elif isinstance(index, list):
            selected = [self._keypoints_list[i] for i in index]
            return KeyPoints(selected)
        else:
            raise TypeError(f"Unsupported index type: {type(index)}")

    def setItem(self, i: int, keypoint: KeyPoint) -> None:
        """设置指定索引的关键点对象。

        Args:
            i: 索引
            keypoint: KeyPoint 对象

        Raises:
            TypeError: 如果 keypoint 不是 KeyPoint 对象
            ValueError: 如果 keypoint 的关键点数量与现有的不同
        """
        if not isinstance(keypoint, KeyPoint):
            raise TypeError(f"Expected KeyPoint, got {type(keypoint)}")

        expected = self._get_expected_num_keypoints()
        if len(keypoint) != expected:
            raise ValueError(
                f"Cannot set KeyPoint with {len(keypoint)} keypoints. "
                f"Expected {expected} keypoints to match existing KeyPoints"
            )

        self._keypoints_list[i] = keypoint

    def setItemData(
        self,
        i: int,
        keypoints: np.ndarray | torch.Tensor | list | None = None,
    ) -> None:
        """设置指定索引的关键点数据，保留 cls 和 conf。

        Args:
            i: 索引
            keypoints: 关键点数据，形状为 [M, 3] 或 [M, 2]
        """
        kp = self._keypoints_list[i]
        prev_cls = kp.cls
        prev_conf = kp.conf
        self._keypoints_list[i] = KeyPoint(keypoints, cls=prev_cls, conf=prev_conf)

    @classmethod
    def concatenate(cls, keypoints_list: List["KeyPoints"]) -> "KeyPoints":
        """连接多个 KeyPoints 对象为一个。

        Args:
            keypoints_list: KeyPoints 对象列表

        Returns:
            KeyPoints: 合并后的新 KeyPoints 对象
        """
        assert isinstance(keypoints_list, (list, tuple))
        if not keypoints_list:
            return cls(None)
        assert all(isinstance(kp, KeyPoints) for kp in keypoints_list)

        all_kps = []
        for kps in keypoints_list:
            all_kps.extend(kps.keypoints)

        return cls(all_kps)

    # ── 保存数据 ────────────────────────────────────────────

    def get_save_data(self, w: int = 1, h: int = 1, normalized: bool = True) -> np.ndarray:
        """获取用于保存的归一化 keypoints 数据。

        每个对象的关键点被扁平化为 [x1, y1, c1, x2, y2, c2, ...] 格式，
        坐标归一化到 [0,1] 范围，置信度裁剪到 [0,1]。

        Args:
            w: 图像宽度（仅 normalized=False 时使用）。
            h: 图像高度（仅 normalized=False 时使用）。
            normalized: 坐标是否已归一化。

        Returns:
            [N, M*3] 数组，每行为扁平化的归一化关键点数据。
        """
        if len(self) == 0:
            return np.empty((0, 0), dtype=np.float32)
        data = []
        for kp in self._keypoints_list:
            pts = kp.points.copy()
            if not normalized:
                pts[:, 0] = np.clip(pts[:, 0], 0, w) / w
                pts[:, 1] = np.clip(pts[:, 1], 0, h) / h
            else:
                pts[:, 0] = np.clip(pts[:, 0], 0, 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, 1)
            pts[:, 2] = np.clip(pts[:, 2], 0.0, 1.0)
            data.append(pts.flatten())
        return np.array(data, dtype=np.float32)

    def __repr__(self) -> str:
        return f"KeyPoints(num_objects={len(self)})"
