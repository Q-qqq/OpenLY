"""PNG→YOLO 转换器 ViewModel。

从 ``APP.Make.convertM.Ui_PngToYolo`` 提取。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from openly.core.observable import Observable
from openly.data.formats.converters import PNG2YOLO


class PngToYoloViewModel(Observable):
    """PNG→YOLO 格式转换的 ViewModel。"""

    conversion_finished = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._converter = PNG2YOLO()
        self._seg_train_p: str = ""
        self._seg_val_p: str = ""
        self._seg_suffix: str = "png"
        self._ori_train_p: str = ""
        self._ori_val_p: str = ""
        self._ori_suffix: str = "jpg"
        self._yolo_p: str = ""

    # ── 属性（使用 set_prop 自动通知变更） ──

    @property
    def seg_train_p(self) -> str:
        return self._seg_train_p

    @seg_train_p.setter
    def seg_train_p(self, value: str) -> None:
        self.set_prop("seg_train_p", value)

    @property
    def seg_val_p(self) -> str:
        return self._seg_val_p

    @seg_val_p.setter
    def seg_val_p(self, value: str) -> None:
        self.set_prop("seg_val_p", value)

    @property
    def seg_suffix(self) -> str:
        return self._seg_suffix

    @seg_suffix.setter
    def seg_suffix(self, value: str) -> None:
        self.set_prop("seg_suffix", value)

    @property
    def ori_train_p(self) -> str:
        return self._ori_train_p

    @ori_train_p.setter
    def ori_train_p(self, value: str) -> None:
        self.set_prop("ori_train_p", value)

    @property
    def ori_val_p(self) -> str:
        return self._ori_val_p

    @ori_val_p.setter
    def ori_val_p(self, value: str) -> None:
        self.set_prop("ori_val_p", value)

    @property
    def ori_suffix(self) -> str:
        return self._ori_suffix

    @ori_suffix.setter
    def ori_suffix(self, value: str) -> None:
        self.set_prop("ori_suffix", value)

    @property
    def yolo_p(self) -> str:
        return self._yolo_p

    @yolo_p.setter
    def yolo_p(self, value: str) -> None:
        self.set_prop("yolo_p", value)

    # ── 操作 ──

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
                self._seg_train_p or None,
                self._seg_val_p or None,
                self._seg_suffix,
                self._ori_train_p,
                self._ori_val_p or None,
                self._ori_suffix,
                self._yolo_p,
            )
            self.conversion_finished.emit(self._yolo_p)
        except Exception as e:
            self.error_occurred.emit(str(e))
