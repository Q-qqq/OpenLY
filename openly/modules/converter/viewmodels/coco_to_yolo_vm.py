"""COCO→YOLO 转换器 ViewModel。

从 ``APP.Make.convertM.Ui_CocoToYolo`` 提取。
后端转换器已在 ``openly.data.formats.converters.COCO2YOLO``。
"""

from __future__ import annotations

import glob
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.data.formats.converters import COCO2YOLO


class CocoToYoloViewModel(Observable):
    """COCO→YOLO 格式转换的 ViewModel。"""

    conversion_started = Signal()
    conversion_finished = Signal(str)  # yolo_path
    error_occurred = Signal(str)

    def __init__(
        self,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._converter = COCO2YOLO()
        self._coco_path: str = ""
        self._yolo_path: str = ""
        self._train_img_dn: str = "train2017"
        self._val_img_dn: str = "val2017"
        self._annotation_dn: str = "annotations"
        self._annotation_type: str = "instances"
        self._suffix: str = ".json"
        self._task: str = "detect"

    # ── 属性（使用 set_prop 自动通知变更） ──

    @property
    def coco_path(self) -> str:
        return self._coco_path

    @coco_path.setter
    def coco_path(self, value: str) -> None:
        self.set_prop("coco_path", value)

    @property
    def yolo_path(self) -> str:
        return self._yolo_path

    @yolo_path.setter
    def yolo_path(self, value: str) -> None:
        self.set_prop("yolo_path", value)

    @property
    def train_img_dn(self) -> str:
        return self._train_img_dn

    @train_img_dn.setter
    def train_img_dn(self, value: str) -> None:
        self.set_prop("train_img_dn", value)

    @property
    def val_img_dn(self) -> str:
        return self._val_img_dn

    @val_img_dn.setter
    def val_img_dn(self, value: str) -> None:
        self.set_prop("val_img_dn", value)

    @property
    def annotation_dn(self) -> str:
        return self._annotation_dn

    @annotation_dn.setter
    def annotation_dn(self, value: str) -> None:
        self.set_prop("annotation_dn", value)

    @property
    def annotation_type(self) -> str:
        return self._annotation_type

    @annotation_type.setter
    def annotation_type(self, value: str) -> None:
        self.set_prop("annotation_type", value)

    @property
    def suffix(self) -> str:
        return self._suffix

    @suffix.setter
    def suffix(self, value: str) -> None:
        self.set_prop("suffix", value)

    @property
    def task(self) -> str:
        return self._task

    @task.setter
    def task(self, value: str) -> None:
        self.set_prop("task", value)

    # ── 操作 ──

    def browse_coco_path(self, parent=None) -> str:
        """打开文件夹选择器获取 COCO 路径。"""
        from PySide6.QtWidgets import QFileDialog
        return QFileDialog.getExistingDirectory(parent, "COCO 数据集路径")

    def browse_yolo_path(self, parent=None) -> str:
        """打开文件夹选择器获取 YOLO 输出路径（必须为空目录）。"""
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        directory = QFileDialog.getExistingDirectory(parent, "YOLO 数据集路径")
        if directory:
            fs = glob.glob(str(Path(directory) / "*.*"))
            if fs:
                QMessageBox.warning(parent, "警告", "YOLO 数据集路径应该是一个空文件夹")
                return ""
        return directory

    def convert(self) -> None:
        """执行转换。"""
        try:
            self.conversion_started.emit()
            self._converter(
                self._coco_path,
                self._yolo_path,
                self._train_img_dn,
                self._val_img_dn,
                self._annotation_dn,
                self._annotation_type,
                self._task,
                self._suffix,
            )
            self.conversion_finished.emit(self._yolo_path)
        except Exception as e:
            self.error_occurred.emit(str(e))
