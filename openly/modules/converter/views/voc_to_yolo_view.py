"""VOC→YOLO 转换器 View。"""

from PySide6.QtWidgets import QMessageBox

from openly.modules.converter.views import voc2yoloQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.converter.viewmodels.voc_to_yolo_vm import VocToYoloViewModel


class VocToYoloView(FramelessDialog):
    def __init__(self, view_model: VocToYoloViewModel, parent=None):
        super().__init__(parent)
        self.vm = view_model
        self.ui = voc2yoloQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.ui.Convert_pb.clicked.connect(self._on_convert)
        self.ui.Browse_voc_pb.clicked.connect(lambda: self._set("voc"))
        self.ui.Browse_yolo_pb.clicked.connect(lambda: self._set("yolo"))

    def _set(self, t):
        d = self.vm.browse_voc_path(self) if t == "voc" else self.vm.browse_yolo_path(self)
        if d:
            (self.ui.VOC_path_le if t == "voc" else self.ui.YOLO_path_le).setText(d)

    def _on_convert(self):
        self.vm.voc_path = self.ui.VOC_path_le.text()
        self.vm.yolo_path = self.ui.YOLO_path_le.text()
        try:
            self.vm.convert()
        except Exception as e:
            QMessageBox.warning(self, "报错", str(e))
