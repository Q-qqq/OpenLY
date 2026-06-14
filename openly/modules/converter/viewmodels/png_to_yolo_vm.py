"""PNG→YOLO 转换器 ViewModel。

从 ``APP.Make.convertM.Ui_PngToYolo`` 提取。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from openly.data.formats.converters import PNG2YOLO


class PngToYoloViewModel(QObject):
    """PNG→YOLO 格式转换的 ViewModel。"""

    conversion_finished = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._converter = PNG2YOLO()
        self.seg_train_p: str = ""
        self.seg_val_p: str = ""
        self.seg_suffix: str = "png"
        self.ori_train_p: str = ""
        self.ori_val_p: str = ""
        self.ori_suffix: str = "jpg"
        self.yolo_p: str = ""

    def browse_seg_train(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "训练集分割图像路径")

    def browse_seg_val(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "验证集分割图像路径")

    def browse_ori_train(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "训练集原始图像路径")

    def browse_ori_val(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "验证集原始图像路径")

    def browse_yolo(self, parent=None) -> str:
        return QFileDialog.getExistingDirectory(parent, "YOLO 数据保存路径")

    def convert(self) -> None:
        try:
            self._converter(
                self.seg_train_p or None,
                self.seg_val_p or None,
                self.seg_suffix,
                self.ori_train_p,
                self.ori_val_p or None,
                self.ori_suffix,
                self.yolo_p,
            )
            self.conversion_finished.emit(self.yolo_p)
        except Exception as e:
            self.error_occurred.emit(str(e))
