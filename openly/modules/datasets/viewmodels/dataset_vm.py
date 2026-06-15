"""数据集 ViewModel —— Qt 感知的外观层。

包装 ``DatasetModel``，提供 Qt 信号接口。
从 ``APP.Data.datasets.Dataset(QObject)`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.modules.datasets.models.dataset_model import DatasetModel


class DatasetViewModel(Observable):
    """数据集 ViewModel —— 将纯 Python 模型连接到 Qt 信号/槽。"""

    Add_Images_Signal = Signal(list)
    Update_Images_Signal = Signal(list, list, bool)
    Delete_Images_Signal = Signal(list)
    Tip_Signal = Signal(str)
    Update_Tags_Signal = Signal(list)

    def __init__(self, model: DatasetModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self._wire_callbacks()

    @property
    def model(self) -> DatasetModel:
        return self._model

    def _wire_callbacks(self) -> None:
        """将模型回调桥接到 Qt 信号。"""
        self._model.on("images_added", lambda *args: self.Add_Images_Signal.emit(list(args)))
        self._model.on("images_updated", lambda *args: self.Update_Images_Signal.emit(*args))
        self._model.on("images_deleted", lambda *args: self.Delete_Images_Signal.emit(list(args)))
        self._model.on("tip", lambda msg: self.Tip_Signal.emit(str(msg)))
        self._model.on("tags_updated", lambda *args: self.Update_Tags_Signal.emit(list(args)))

    # ── 委托方法 ──

    @property
    def task(self) -> str:
        return self._model.task

    @property
    def class_names(self) -> dict:
        return self._model.class_names

    def img_infos(self) -> list[dict]:
        return self._model.img_infos()

    def read_label(self, im_file, width: int, height: int) -> dict:
        return self._model.read_label(im_file, width, height)

    def save_label(self, im_file, instances, cls, width: int, height: int) -> None:
        self._model.save_label(im_file, instances, cls, width, height)

    def get_confusion_im_files(self) -> list[str]:
        return self._model.get_confusion_im_files()
