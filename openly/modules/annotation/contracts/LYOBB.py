from typing import List, Optional, Union

import numpy as np
import torch

from openly.modules.annotation.contracts.LYSegment import Segment, Segments


class OBB(Segment):
    """定向边界框单元，继承自 Segment，固定 4 个角点 [4, 2]。

    点顺序为顺时针或逆时针排列的四个角点。
    """

    def __init__(
        self,
        points: Optional[Union[np.ndarray, torch.Tensor, List]] = None,
        cls: int = -1,
        conf: float = 0.0,
    ):
        """初始化定向边界框。

        Args:
            points: 角点数据，形状为 [4, 2]，可为 None
            cls: 类别 ID
            conf: 置信度
        """
        super().__init__(points, cls=cls, conf=conf)
        self._validate()

    def _validate(self) -> None:
        """验证角点数量为 4。"""
        if len(self._points) != 4:
            raise ValueError(f"OBB must have 4 points, got {len(self._points)}")

    def set_points(self, points: Union[np.ndarray, torch.Tensor, List]) -> None:
        """设置新的角点数据。

        Args:
            points: 角点数据，形状为 [4, 2]
        """
        if isinstance(points, (list, tuple)):
            self._points = np.array(points, dtype=np.float32)
        elif isinstance(points, torch.Tensor):
            self._points = points.cpu().numpy().astype(np.float32)
        elif isinstance(points, np.ndarray):
            self._points = points.astype(np.float32)
        else:
            raise TypeError(f"Unsupported type for points: {type(points)}")
        self._validate()

    def __repr__(self) -> str:
        return f"OBB(points={self._points.tolist()})"


class OBBS(Segments):
    """定向边界框集合类，继承自 Segments，使用 OBB 对象作为单元。"""

    def __init__(self, obbs: Optional[List[OBB]] = None) -> None:
        """初始化定向边界框集合。

        Args:
            obbs: OBB 对象列表，或 None
        """
        self._segments: List[Segment] = []

        if obbs is not None:
            if isinstance(obbs, list):
                if len(obbs) > 0:
                    assert isinstance(obbs[0], OBB), "List 中所有元素必须是 OBB 对象"
                self._segments = obbs.copy()
            else:
                raise TypeError(f"Expected List[OBB] or None, got {type(obbs)}")

    # ── 属性 ────────────────────────────────────────────────

    @property
    def obbs(self) -> List[OBB]:
        """返回 OBB 对象列表"""
        return self._segments  # type: ignore[return]

    # ── 索引 ────────────────────────────────────────────────

    def __getitem__(self, index: Union[int, slice, List[int]]) -> Union[OBB, "OBBS"]:
        """获取指定索引的定向框。

        Args:
            index: int, slice 或 List[int]

        Returns:
            int: OBB 对象
            slice/List[int]: 新的 OBBS 对象
        """
        if isinstance(index, int):
            if index < 0:
                index = len(self._segments) + index
            return self._segments[index]  # type: ignore[return]
        elif isinstance(index, slice):
            return OBBS(self._segments[index])  # type: ignore[arg-type]
        elif isinstance(index, list):
            selected = [self._segments[i] for i in index]
            return OBBS(selected)  # type: ignore[arg-type]
        else:
            raise TypeError(f"Unsupported index type: {type(index)}")

    def addOBB(self, obb: OBB) -> None:
        """添加一个定向框对象。

        Args:
            obb: OBB 对象
        """
        if not isinstance(obb, OBB):
            raise TypeError(f"Expected OBB, got {type(obb)}")
        self._segments.append(obb)

    def setItemData(
        self,
        i: int,
        points: np.ndarray | torch.Tensor | list | None = None,
    ) -> None:
        """设置指定索引的定向框角点，保留 cls 和 conf。

        Args:
            i: 索引
            points: 角点数据，形状为 [4, 2]
        """
        obb = self._segments[i]
        prev_cls = obb.cls
        prev_conf = obb.conf
        self._segments[i] = OBB(points, cls=prev_cls, conf=prev_conf)

    @classmethod
    def concatenate(cls, obbs_list: List["OBBS"]) -> "OBBS":
        """连接多个 OBBS 对象为一个。

        Args:
            obbs_list: OBBS 对象列表

        Returns:
            OBBS: 合并后的新 OBBS 对象
        """
        assert isinstance(obbs_list, (list, tuple))
        if not obbs_list:
            return cls(None)
        assert all(isinstance(o, OBBS) for o in obbs_list)

        if len(obbs_list) == 1:
            return cls(list(obbs_list[0].obbs))

        all_obbs = []
        for obbs in obbs_list:
            all_obbs.extend(obbs.obbs)

        return cls(all_obbs)

    def __repr__(self) -> str:
        return f"OBBS(num_obbs={len(self)})"
