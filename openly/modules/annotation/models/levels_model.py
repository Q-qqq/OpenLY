"""色阶增强模型 —— 图像色阶调整的纯数据逻辑。

无 Qt 依赖。供 ``LevelsAugmentViewModel`` 使用。
"""

from __future__ import annotations

import numpy as np


class LevelsModel:
    """色阶增强数据模型 —— 管理 RGB 通道的色阶参数和图像处理逻辑。"""

    def __init__(self) -> None:
        self._channel: str = "RGB"

        # 色阶参数 [in_black, in_gamma, in_white, out_black, out_white]
        self.rgb_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.r_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.g_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.b_levels: list[float] = [0, 1.0, 255, 0, 255]

    # ── 通道管理 ──

    @property
    def channel(self) -> str:
        return self._channel

    @channel.setter
    def channel(self, value: str) -> None:
        self._channel = value

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道的色阶参数。"""
        ch = channel or self._channel
        mapping = {"RGB": self.rgb_levels, "R": self.r_levels,
                   "G": self.g_levels, "B": self.b_levels}
        return mapping.get(ch, self.rgb_levels)

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """设置指定通道的色阶参数。"""
        ch = channel or self._channel
        mapping = {"RGB": "rgb_levels", "R": "r_levels",
                   "G": "g_levels", "B": "b_levels"}
        if ch in mapping:
            setattr(self, mapping[ch], list(levels))

    # ── 色阶计算 ──

    def compute_levels(self, img: np.ndarray) -> np.ndarray | None:
        """对图像应用色阶调整。

        Args:
            img: 输入图像（BGR/灰度）。

        Returns:
            调整后的图像，或 None。
        """
        if img is None:
            return None

        levels = self.get_levels()

        if self._channel == "RGB":
            return self._apply_levels(img, levels)

        result = img.copy()
        ch_map = {"R": 2, "G": 1, "B": 0}
        ch_idx = ch_map.get(self._channel, -1)
        if ch_idx >= 0 and img.ndim >= 3:
            result[:, :, ch_idx] = self._apply_levels(img[:, :, ch_idx], levels)
        return result

    @staticmethod
    def _apply_levels(img: np.ndarray, levels: list[float]) -> np.ndarray:
        """对单通道或多通道图像应用色阶映射。"""
        in_black, in_gamma, in_white, out_black, out_white = levels
        in_range = in_white - in_black
        out_range = out_white - out_black

        if in_range <= 0:
            return img

        img_f = img.astype(np.float32)
        img_f = np.clip(img_f, in_black, in_white)
        img_f = (img_f - in_black) / in_range
        img_f = np.power(img_f, 1.0 / max(in_gamma, 0.01))
        img_f = img_f * out_range + out_black
        return np.clip(img_f, 0, 255).astype(np.uint8)

    def reset_levels(self) -> None:
        """重置所有通道色阶到默认值。"""
        default = [0, 1.0, 255, 0, 255]
        self.rgb_levels = list(default)
        self.r_levels = list(default)
        self.g_levels = list(default)
        self.b_levels = list(default)
