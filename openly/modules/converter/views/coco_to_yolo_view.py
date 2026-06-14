"""COCO→YOLO 转换器 View。"""

from PySide6.QtWidgets import QMessageBox

from openly.modules.converter.views import coco2yoloQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.converter.viewmodels.coco_to_yolo_vm import CocoToYoloViewModel


class CocoToYoloView(FramelessDialog):
    def __init__(self, view_model: CocoToYoloViewModel, parent=None):
        super().__init__(parent)
        self.vm = view_model
        self.ui = coco2yoloQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._connect()

    def _connect(self):
        self.ui.Convert_pb.clicked.connect(self._on_convert)
        self.ui.Browse_coco_pb.clicked.connect(lambda: self._browse("coco"))
        self.ui.Browse_yolo_pb.clicked.connect(lambda: self._browse("yolo"))

    def _browse(self, target: str):
        if target == "coco":
            d = self.vm.browse_coco_path(self)
            if d: self.ui.COCO_path_le.setText(d)
        else:
            d = self.vm.browse_yolo_path(self)
            if d: self.ui.YOLO_path_le.setText(d)

    def _on_convert(self):
        self.vm.coco_path = self.ui.COCO_path_le.text()
        self.vm.yolo_path = self.ui.YOLO_path_le.text()
        try:
            self.vm.convert()
        except Exception as e:
            QMessageBox.warning(self, "报错", str(e))
