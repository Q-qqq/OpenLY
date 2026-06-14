"""光标方向枚举模块。

定义窗口边缘调整大小时的光标方向。
"""

from __future__ import annotations

import enum


class CursorDirection(enum.Enum):
    """窗口边缘调整大小的光标方向。"""

    Default = -1
    Up = 0
    Down = 1
    Left = 2
    Right = 3
    LeftTop = 4
    LeftBottom = 5
    RightBottom = 6
    RightTop = 7
