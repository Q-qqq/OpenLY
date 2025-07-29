from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Frameless import FramelessDialog
from APP.Design.sift_dateQT_ui import Ui_Dialog


class SiftDate(FramelessDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_SiftDate(self)
        self.init_ui()
        self.date = ""
        self.state = False
        self.ui.OKCliekedSignal.connect(self._on_ok_clicked_slot)

    def _on_ok_clicked_slot(self, date):
        self.state = True
        self.date = date
        self.done(1)
    
    def exec(self):
        super().exec()
        return self.state, self.date


class Ui_SiftDate(QObject, Ui_Dialog):
    OKCliekedSignal = Signal(str)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(parent)
        self.Date_de.setDate(QDate.currentDate())
        self.OK_pb.clicked.connect(self._on_ok_clicked)
        
    
    def _on_ok_clicked(self):
        self.OKCliekedSignal.emit(self.Date_de.date().toString("yyyy-MM-dd"))
    


