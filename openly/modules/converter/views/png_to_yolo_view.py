"""PNG→YOLO 转换器 View。"""

from PySide6.QtWidgets import QMessageBox

from openly.modules.converter.views import png2yoloQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.converter.viewmodels.png_to_yolo_vm import PngToYoloViewModel


class PngToYoloView(FramelessDialog):
    def __init__(self, view_model: PngToYoloViewModel, parent=None):
        super().__init__(parent)
        self.vm = view_model
        self.ui = png2yoloQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.ui.Convert_pb.clicked.connect(self._on_convert)
        self.ui.Browse_seg_train_pb.clicked.connect(lambda: self._browse("seg_train"))
        self.ui.Browse_seg_val_pb.clicked.connect(lambda: self._browse("seg_val"))
        self.ui.Browse_ori_train_pb.clicked.connect(lambda: self._browse("ori_train"))
        self.ui.Browse_ori_val_pb.clicked.connect(lambda: self._browse("ori_val"))
        self.ui.Browse_yolo_pb.clicked.connect(lambda: self._browse("yolo"))

    def _browse(self, t):
        m = {"seg_train": self.vm.browse_seg_train, "seg_val": self.vm.browse_seg_val,
             "ori_train": self.vm.browse_ori_train, "ori_val": self.vm.browse_ori_val,
             "yolo": self.vm.browse_yolo}
        d = m.get(t, lambda p: "") (self)
        if d:
            {"seg_train": self.ui.Seg_train_le, "seg_val": self.ui.Seg_val_le,
             "ori_train": self.ui.Ori_train_le, "ori_val": self.ui.Ori_val_le,
             "yolo": self.ui.YOLO_path_le}.get(t).setText(d)

    def _on_convert(self):
        self.vm.seg_train_p = self.ui.Seg_train_le.text()
        self.vm.seg_val_p = self.ui.Seg_val_le.text()
        self.vm.ori_train_p = self.ui.Ori_train_le.text()
        self.vm.ori_val_p = self.ui.Ori_val_le.text()
        self.vm.yolo_p = self.ui.YOLO_path_le.text()
        try:
            self.vm.convert()
        except Exception as e:
            QMessageBox.warning(self, "报错", str(e))
