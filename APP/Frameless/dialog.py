from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP import APP_ROOT

class FramelessDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_moving = None
        self.start_point = None
        self.window_point = None
        self.ui = None
    
    def init_ui(self):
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
        self.ui.Close_pb.setText('X')
        self.ui.Close_pb.clicked.connect(self.on_exit)


    def on_exit(self):
        self.close()
    
    # process mouse event when dragging the window
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            head_pos = self.ui.layout_head.geometry()
            if not head_pos.contains(e.position().toPoint()):
                return
            self.is_moving = True
            self.start_point = e.globalPosition().toPoint()
            self.window_point = self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e:QMouseEvent):
        if self.is_moving and e.buttons() == Qt.MouseButton.LeftButton:
            pos = e.globalPosition().toPoint() - self.start_point
            self.move(self.window_point + pos)

    def mouseReleaseEvent(self, e):
        self.is_moving = False
