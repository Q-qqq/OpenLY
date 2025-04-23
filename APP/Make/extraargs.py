from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Design import extra_argsQT_ui
from APP.Data.sahi import createSliceDataset



class ExtraArgs(QDialog):
    def __init__(self, parent):
        super().__init__(parent)


class Ui_ExtraArgs(extra_argsQT_ui.Ui_Dialog):
    def __init__(self, parent):
        self.setupUi(parent)


    def eventConnect(self):
        pass

    def ok_clicked(self):
        try:
            train_dataset = self.parent().parent().sift_dataset.train_dataset
            val_dataset = self.parent().parent().sift_dataset.val_dataset
            slice_w, slice_h = [int(s) for s in self.Slice_size_cbb.currentText().split("*")]
            overlap_w_r, overlap_h_r = [int(s) for s in self.Overlap_cbb.currentText().split("*")]
            createSliceDataset(train_dataset, val_dataset, slice_w, slice_h, overlap_w_r, overlap_h_r)
        except ProcessLookupError as e:
            QMessageBox.information(self, "提示", "中断成功")



