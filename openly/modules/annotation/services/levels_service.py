"""色阶增强纯算法服务。"""

from __future__ import annotations

import numpy as np


class LevelsService:
    """色阶 LUT 合成与应用（无 Qt 依赖）。"""

    DEFAULT_LEVELS: tuple[float, ...] = (0, 1.0, 255, 0, 255)

    @classmethod
    def is_default(cls, levels: list[float]) -> bool:
        """判断色阶是否为无变化的默认值。"""
        d = cls.DEFAULT_LEVELS
        return (
            int(levels[0]) == d[0]
            and abs(float(levels[1]) - d[1]) < 1e-6
            and int(levels[2]) == d[2]
            and int(levels[3]) == d[3]
            and int(levels[4]) == d[4]
        )

    @staticmethod
    def apply_levels(img: np.ndarray, levels: list[float]) -> np.ndarray:
        """对单通道或 RGB 图像应用色阶映射（256 项 LUT）。

        Args:
            img: 输入图像（单通道或 RGB）。
            levels: [in_black, in_gamma, in_white, out_black, out_white]。

        Returns:
            色阶调整后的 uint8 图像。
        """
        in_black, in_gamma, in_white, out_black, out_white = levels
        if in_white <= in_black:
            in_white = in_black + 1
        gamma = max(float(in_gamma), 0.01)

        xs = np.arange(256, dtype=np.float32)
        xs = np.clip((xs - in_black) / (in_white - in_black), 0.0, 1.0)
        if gamma != 1.0:
            xs = np.power(xs, 1.0 / gamma)
        xs = xs * (out_white - out_black) + out_black
        lut = np.clip(xs, 0, 255).astype(np.uint8)
        return lut[img]

    @classmethod
    def compose(
        cls,
        img: np.ndarray,
        rgb: list[float],
        r: list[float],
        g: list[float],
        b: list[float],
    ) -> np.ndarray | None:
        """把 RGB 与单通道色阶合成到一张图上。

        全部为默认值时返回 None。

        Args:
            img: 源图像（BGR 或单通道）。
            rgb / r / g / b: 各通道色阶参数。

        Returns:
            调整后的 uint8 图像；无需调整时返回 None。
        """
        result = img
        if not cls.is_default(rgb):
            result = cls.apply_levels(img, rgb)

        if result.ndim >= 3 and result.shape[2] >= 3:
            for levels, idx in ((b, 0), (g, 1), (r, 2)):
                if cls.is_default(levels):
                    continue
                if result is img:
                    result = img.copy()
                result[:, :, idx] = cls.apply_levels(result[:, :, idx], levels)

        if result is img:
            return None
        return result

    @staticmethod
    def to_pixmap(img: np.ndarray):
        """把色阶结果转成可绘制的 QPixmap。

        Args:
            img: uint8 图像，BGR 或单通道。

        Returns:
            对应的 QPixmap。
        """
        from openly.ui.widgets.geometry import cvImg2Qpix

        src = img
        if img.ndim == 2:
            src = np.stack((img, img, img), axis=-1)
        elif img.ndim == 3 and img.shape[2] == 4:
            src = img[:, :, :3]
        return cvImg2Qpix(np.ascontiguousarray(src))
