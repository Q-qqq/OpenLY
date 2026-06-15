"""铅笔设置 ViewModel —— 铅笔模式和大小的管理。

从 ``APP.Make.pencilsetM.Ui_PencilSet`` 提取。

**MVVM 原则**：ViewModel 不持有任何 Qt widget 引用。
状态通过 Signal 通知 View 层，View 负责将状态同步到控件。
纯数据逻辑委托给 ``PencilSetModel``。
"""

from __future__ import annotations

from PySide6.QtCore import QObject

from openly.core.observable import Observable
from openly.modules.annotation.models.pencilset_model import PencilSetModel


class PencilSetViewModel(Observable):
    """铅笔设置 ViewModel —— 管理铅笔模式（添加/删除）和笔触大小。

    **不持有 img_label 控件引用**。View 负责读取/写入控件属性。
    状态委托给 ``PencilSetModel``，通过 ``notify_prop`` 通知变更。
    """

    def __init__(self, model: PencilSetModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model

    @property
    def mode(self) -> str:
        return self._model.mode

    @mode.setter
    def mode(self, value: str) -> None:
        if self._model.mode == value:
            return
        self._model.mode = value
        self.notify_prop("pencil_mode", value)

    @property
    def size(self) -> int:
        return self._model.size

    @size.setter
    def size(self, value: int) -> None:
        if self._model.size == value:
            return
        self._model.size = value
        self.notify_prop("pencil_size", value)

    def get_max_size(self, img=None) -> int:
        """获取基于图像尺寸的最大笔触大小。委托给 Model。"""
        return self._model.get_max_pencil_size(img)
