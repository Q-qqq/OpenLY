"""COCO→YOLO 转换器 ViewModel。

从 ``APP.Make.convertM.Ui_CocoToYolo`` 提取。
后端转换器已在 ``openly.data.formats.converters.COCO2YOLO``。
"""

from __future__ import annotations

import glob
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.data.formats.converters import COCO2YOLO


class CocoToYoloViewModel(QObject):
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
        self.coco_path: str = ""
        self.yolo_path: str = ""
        self.train_img_dn: str = "train2017"
        self.val_img_dn: str = "val2017"
        self.annotation_dn: str = "annotations"
        self.annotation_type: str = "instances"
        self.suffix: str = ".json"
        self.task: str = "detect"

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
                self.coco_path,
                self.yolo_path,
                self.train_img_dn,
                self.val_img_dn,
                self.annotation_dn,
                self.annotation_type,
                self.task,
                self.suffix,
            )
            self.conversion_finished.emit(self.yolo_path)
        except Exception as e:
            self.error_occurred.emit(str(e))
