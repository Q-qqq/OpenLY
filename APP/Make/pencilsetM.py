
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP import APP_ROOT
from APP.Design import pencil_setQT_ui


# theme window(qt-material library themes)
class PencilSet(QDialog):

    def __init__(self, parent=None, img_label=None):
        super().__init__(parent)
        self.is_moving = None
        self.start_point = None
        self.window_point = None

        self.ui = Ui_PencilSet(self)

        self.init_window()
        self.init_menu()

    def init_window(self):
        self.ui.logo_l.setMinimumSize(QSize(24, 24))
        self.ui.logo_l.setMaximumSize(QSize(24, 24))
        self.ui.logo_l.setPixmap(QPixmap(APP_ROOT / "APP" / "resources" / "images"/ "logo.png").scaled(QSize(24,24)))
        self.ui.logo_l.setScaledContents(True)
        self.ui.logo_l.setText('')
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)

    def init_menu(self):
        self.ui.Close_pb.setText('Χ')
        self.ui.Close_pb.clicked.connect(self.on_exit)


    def on_exit(self):
        self.close()
    
    def show(self):
        self.ui.show()
        return super().show()

    # process mouse event when dragging the window
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.is_moving = True
            self.start_point = e.globalPosition().toPoint()
            self.window_point = self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self.is_moving and e.buttons() == Qt.MouseButton.LeftButton:
            pos = e.globalPosition().toPoint() - self.start_point
            self.move(self.window_point + pos)

    def mouseReleaseEvent(self, e):
        self.is_moving = False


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