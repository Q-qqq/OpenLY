"""色阶增强 ViewModel —— 图像色阶调整逻辑。

从 ``APP.Make.levelsaugmentM.Ui_LevelsAugment`` 提取。

**MVVM 原则**：ViewModel 不持有任何 Qt widget 引用。
所有图像数据通过方法参数传入，计算结果通过 Signal 传出。
纯数据逻辑委托给 ``LevelsModel``。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.modules.annotation.models.levels_model import LevelsModel


class LevelsAugmentViewModel(Observable):
    """色阶增强的 ViewModel。

    管理 RGB 通道的色阶参数和图像处理逻辑。
    **不持有 img_label 控件引用** —— 所有数据通过参数传入。
    """

    levels_applied = Signal(object)  # 发射处理后的图像 (np.ndarray)

    def __init__(self, model: LevelsModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model

    # ── 通道管理 ──

    @property
    def channel(self) -> str:
        return self._model.channel

    @channel.setter
    def channel(self, value: str) -> None:
        self._model.channel = value
        self.notify_prop("channel", value)

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道的色阶参数。"""
        return self._model.get_levels(channel)

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """设置指定通道的色阶参数。"""
        self._model.set_levels(levels, channel)

    def compute_levels(self, img) -> object:
        """对图像应用色阶调整。委托给 Model，发射信号。"""
        result = self._model.compute_levels(img)
        self.levels_applied.emit(result)
        return result

    def reset_levels(self) -> None:
        """重置所有通道色阶到默认值。"""
        self._model.reset_levels()
