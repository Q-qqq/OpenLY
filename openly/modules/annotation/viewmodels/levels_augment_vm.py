"""色阶增强 ViewModel —— 管理色阶参数和计算逻辑。

从 ``LevelsAugmentDialog`` 提取，遵循 MVVM 原则：
VM 持有色阶参数和 Mixin 引用，色阶计算逻辑收归 VM。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from openly.core.observable import Observable

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.levels import LevelsMixin


class LevelsAugmentViewModel(Observable):
    """色阶增强 ViewModel —— 管理四通道色阶参数和计算。

    色阶参数格式:
        [in_black, in_gamma, in_white, out_black, out_white]
        - in_black / in_white:   输入黑/白场 (0–255)
        - in_gamma:              中间调 Gamma (0.01–10.0，UI 显示为 1–1000)
        - out_black / out_white: 输出黑/白场 (0–255)
    """

    def __init__(self, parent=None) -> None:
        """初始化色阶增强 ViewModel。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._mixin_tool: LevelsMixin | None = None

    # ═══════════════════════════════════════════════════════
    # Mixin 引用管理
    # ═══════════════════════════════════════════════════════

    def set_mixin(self, mixin: LevelsMixin) -> None:
        """注入 ``LevelsMixin`` 实例。

        Args:
            mixin: 实现了 LevelsMixin 的对象实例。
        """
        self._mixin_tool = mixin

    @property
    def mixin_tool(self) -> LevelsMixin | None:
        """当前绑定的 LevelsMixin 实例。"""
        return self._mixin_tool

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def channel(self) -> str:
        """当前选中的色阶通道（"RGB" / "R" / "G" / "B"）。"""
        return getattr(self, "_channel", "RGB")

    def set_channel(self, value: str) -> None:
        """设置当前色阶通道。

        Args:
            value: 通道名。
        """
        self.set_prop("channel", value)

    # ── 色阶参数访问 ──────────────────────────────────────

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道的色阶参数。

        Args:
            channel: 通道名。为 None 时使用当前选中通道。

        Returns:
            [in_black, in_gamma, in_white, out_black, out_white]。
        """
        ch = channel or self.channel
        mapping = {
            "RGB": "_rgb_levels", "R": "_r_levels",
            "G": "_g_levels", "B": "_b_levels",
        }
        attr = mapping.get(ch, "_rgb_levels")
        return getattr(self, attr, [0, 1.0, 255, 0, 255])

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """设置指定通道的色阶参数并通过 ``notify_prop`` 发射信号。

        使用 ``notify_prop`` 而非 ``set_prop``，因为 list 对象可变，
        外部调用方每次构建新的 list 对象。

        Args:
            levels: [in_black, in_gamma, in_white, out_black, out_white]。
            channel: 通道名。为 None 时写入当前选中通道。
        """
        ch = channel or self.channel
        mapping = {
            "RGB": "_rgb_levels", "R": "_r_levels",
            "G": "_g_levels", "B": "_b_levels",
        }
        attr = mapping.get(ch, "_rgb_levels")
        setattr(self, attr, list(levels))
        self.notify_prop("levels", levels)

    def reset_levels(self) -> None:
        """重置所有通道色阶到默认值 [0, 1.0, 255, 0, 255]（无变化）。"""
        default = [0, 1.0, 255, 0, 255]
        self._rgb_levels = list(default)
        self._r_levels = list(default)
        self._g_levels = list(default)
        self._b_levels = list(default)
        self.notify_prop("levels_reset", True)

    # ═══════════════════════════════════════════════════════
    # 色阶计算
    # ═══════════════════════════════════════════════════════

    def compute_levels(self) -> None:
        """对当前图像应用色阶调整，直接写回 ``mixin_tool.levels_img``。

        源图像从 ``mixin_tool.img`` 读取。
        """
        if self._mixin_tool is None or self._mixin_tool.img is None:
            return

        img = self._mixin_tool.img
        levels = self.get_levels()

        # RGB 通道：全图应用色阶
        if self.channel == "RGB":
            result = self._apply_levels(img, levels)
        # 单通道：仅对指定通道应用，其余通道保持不变
        else:
            result = img.copy()
            # OpenCV 色彩顺序: B=0, G=1, R=2
            ch_map = {"R": 2, "G": 1, "B": 0}
            ch_idx = ch_map.get(self.channel, -1)
            if ch_idx >= 0 and img.ndim >= 3:
                result[:, :, ch_idx] = self._apply_levels(
                    img[:, :, ch_idx], levels,
                )

        self._mixin_tool.levels_img = result

    @staticmethod
    def _apply_levels(img: np.ndarray, levels: list[float]) -> np.ndarray:
        """对单通道图像应用色阶映射（纯数学运算，无副作用）。

        公式:
            output = ((input - in_black) / (in_white - in_black)) ^ (1/gamma)
                      * (out_white - out_black) + out_black

        Args:
            img: 单通道 uint8 图像。
            levels: [in_black, in_gamma, in_white, out_black, out_white]。

        Returns:
            处理后的 uint8 图像。
        """
        in_black, in_gamma, in_white, out_black, out_white = levels
        in_range = in_white - in_black
        out_range = out_white - out_black

        # 输入范围无效时不做处理
        if in_range <= 0:
            return img

        img_f = img.astype(np.float32)
        img_f = np.clip(img_f, in_black, in_white)          # 截断到输入范围
        img_f = (img_f - in_black) / in_range               # 归一化到 [0, 1]
        img_f = np.power(img_f, 1.0 / max(in_gamma, 0.01))  # Gamma 校正
        img_f = img_f * out_range + out_black                # 映射到输出范围
        return np.clip(img_f, 0, 255).astype(np.uint8)
