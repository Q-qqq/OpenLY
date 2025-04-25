
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP import APP_ROOT
from APP.Design import pencil_setQT_ui
from APP.Frameless import FramelessDialog

# theme window(qt-material library themes)
class PencilSet(FramelessDialog):

    def __init__(self, parent=None, img_label=None):
        super().__init__(parent)
        self.ui = Ui_PencilSet(self)
        self.init_ui()

    def showEvent(self, arg__1):
        self.ui.show()
        return super().showEvent(arg__1)



class Ui_PencilSet(pencil_setQT_ui.Ui_Dialog):
    def __init__(self,parent):
        self.setupUi(parent)
        self.img_label = None
        self.eventConnect()

    def eventConnect(self):
        self.Pencil_add_rb.clicked.connect(self.pencilModeChanged)
        self.Pencil_sub_pb.clicked.connect(self.pencilModeChanged)
        self.Pencil_size_hs.valueChanged.connect(self.pencilSizeChanged)

    def setImageLabel(self, img_label):
        self.img_label = img_label
    
    def setMaxSize(self):
        if self.img_label is not None:
            h, w = self.img_label.img.shape[:2]
            self.Pencil_size_hs.setMaximum(max(h,w))
            self.Pencil_size_sb.setMaximum(max(h,w))

    def show(self) -> None:
        if self.img_label.pencil_mode == "add":
            self.Pencil_add_rb.setChecked(True)
        else:
            self.Pencil_sub_pb.setChecked(True)
        self.setMaxSize()

    def pencilModeChanged(self):
        if self.Pencil_add_rb.isChecked():
            self.img_label.pencil_mode = "add"
        else:
            self.img_label.pencil_mode = "sub"

    def pencilSizeChanged(self):
        self.img_label.line_width = self.Pencil_size_hs.value()