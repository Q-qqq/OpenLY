"""铅笔设置模型 —— 铅笔模式和大小的纯数据管理。

无 Qt 依赖。供 ``PencilSetViewModel`` 使用。
"""

from __future__ import annotations

import numpy as np


class PencilSetModel:
    """铅笔设置数据模型 —— 管理铅笔模式（添加/删除）和笔触大小。"""

    def __init__(self) -> None:
        self._mode: str = "add"
        self._size: int = 30

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        self._mode = value

    @property
    def size(self) -> int:
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        self._size = value

    @staticmethod
    def get_max_pencil_size(img: np.ndarray | None = None) -> int:
        """获取基于图像尺寸的最大笔触大小。

        Args:
            img: 当前图像（用于计算最大尺寸）。

        Returns:
            最大笔触大小。
        """
        if img is not None:
            h, w = img.shape[:2]
            return max(h, w)
        return 255
