"""VOC→YOLO 转换器 ViewModel。

从 ``APP.Make.convertM.Ui_VocToYolo`` 提取。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from openly.data.formats.converters import VOC2YOLO


class VocToYoloViewModel(QObject):
    """VOC→YOLO 格式转换的 ViewModel。"""

    conversion_finished = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._converter = VOC2YOLO()
        self.voc_path: str = ""
        self.yolo_path: str = ""
        self.img_dn: str = "JPEGImages"
        self.label_dn: str = "Annotations"
        self.suffix: str = ".xml"
        self.sets_name: str = "ImageSets//Main"

    def browse_voc_path(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "VOC 数据集路径")

    def browse_yolo_path(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "YOLO 数据保存路径")

    def convert(self) -> None:
        try:
            self._converter(
                self.voc_path, self.yolo_path,
                self.img_dn, self.label_dn, self.suffix, self.sets_name,
            )
            self.conversion_finished.emit(self.yolo_path)
        except Exception as e:
            self.error_occurred.emit(str(e))
