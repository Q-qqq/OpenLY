"""VOC→YOLO 转换器 ViewModel。

从 ``APP.Make.convertM.Ui_VocToYolo`` 提取。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from openly.core.observable import Observable
from openly.data.formats.converters import VOC2YOLO


class VocToYoloViewModel(Observable):
    """VOC→YOLO 格式转换的 ViewModel。"""

    conversion_finished = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._converter = VOC2YOLO()
        self._voc_path: str = ""
        self._yolo_path: str = ""
        self._img_dn: str = "JPEGImages"
        self._label_dn: str = "Annotations"
        self._suffix: str = ".xml"
        self._sets_name: str = "ImageSets//Main"

    # ── 属性（使用 set_prop 自动通知变更） ──

    @property
    def voc_path(self) -> str:
        return self._voc_path

    @voc_path.setter
    def voc_path(self, value: str) -> None:
        self.set_prop("voc_path", value)

    @property
    def yolo_path(self) -> str:
        return self._yolo_path

    @yolo_path.setter
    def yolo_path(self, value: str) -> None:
        self.set_prop("yolo_path", value)

    @property
    def img_dn(self) -> str:
        return self._img_dn

    @img_dn.setter
    def img_dn(self, value: str) -> None:
        self.set_prop("img_dn", value)

    @property
    def label_dn(self) -> str:
        return self._label_dn

    @label_dn.setter
    def label_dn(self, value: str) -> None:
        self.set_prop("label_dn", value)

    @property
    def suffix(self) -> str:
        return self._suffix

    @suffix.setter
    def suffix(self, value: str) -> None:
        self.set_prop("suffix", value)

    @property
    def sets_name(self) -> str:
        return self._sets_name

    @sets_name.setter
    def sets_name(self, value: str) -> None:
        self.set_prop("sets_name", value)

    # ── 操作 ──

    def browse_voc_path(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "VOC 数据集路径")

    def browse_yolo_path(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "YOLO 数据保存路径")

    def convert(self) -> None:
        try:
            self._converter(
                self._voc_path, self._yolo_path,
                self._img_dn, self._label_dn, self._suffix, self._sets_name,
            )
            self.conversion_finished.emit(self._yolo_path)
        except Exception as e:
            self.error_occurred.emit(str(e))
