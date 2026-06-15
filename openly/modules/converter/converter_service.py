"""转换器模块服务 —— 封装格式转换对话框。

对外唯一接口。外部代码只与 ``ConverterService`` 交互，不感知内部
``CocoToYoloViewModel`` / ``CocoToYoloView`` 等细节。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.modules.converter.viewmodels.coco_to_yolo_vm import CocoToYoloViewModel
from openly.modules.converter.viewmodels.voc_to_yolo_vm import VocToYoloViewModel
from openly.modules.converter.viewmodels.png_to_yolo_vm import PngToYoloViewModel
from openly.modules.converter.views.coco_to_yolo_view import CocoToYoloView
from openly.modules.converter.views.voc_to_yolo_view import VocToYoloView
from openly.modules.converter.views.png_to_yolo_view import PngToYoloView


class ConverterService(QObject):
    """转换器模块对外接口。

    封装 COCO/YOLO、VOC/YOLO、PNG/YOLO 三种格式转换的对话框。
    外部仅需调用 show_*_dialog 方法即可弹出对应转换器。
    """

    conversion_finished = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

    def show_coco_dialog(self, parent=None) -> None:
        """创建并执行 COCO→YOLO 转换对话框。"""
        vm = CocoToYoloViewModel(parent)
        vm.conversion_finished.connect(self.conversion_finished)
        view = CocoToYoloView(vm, parent)
        view.exec()

    def show_voc_dialog(self, parent=None) -> None:
        """创建并执行 VOC→YOLO 转换对话框。"""
        vm = VocToYoloViewModel(parent)
        vm.conversion_finished.connect(self.conversion_finished)
        view = VocToYoloView(vm, parent)
        view.exec()

    def show_png_dialog(self, parent=None) -> None:
        """创建并执行 PNG→YOLO 转换对话框。"""
        vm = PngToYoloViewModel(parent)
        vm.conversion_finished.connect(self.conversion_finished)
        view = PngToYoloView(vm, parent)
        view.exec()
