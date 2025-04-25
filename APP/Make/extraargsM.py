from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from pathlib import Path

from ultralytics.utils import yaml_load, yaml_save

from APP.Design import extra_argsQT_ui
from APP.Data.sahi import createSliceDataset
from APP.Frameless import FramelessDialog
from APP import APP_SETTINGS
from APP.Utils import getExperimentPath



class ExtraArgs(FramelessDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.ui = Ui_ExtraArgs(self)
        self.init_ui()

    def eventConnect(self):
        self.ui.OK_Signal.connect(self.ok_slot)
    
    def ok_slot(self):
        self.done(1)

    def exec(self):
        super().exec()
        return self.ui.dataset, self.ui.scale_model

    


class Ui_ExtraArgs(QObject, extra_argsQT_ui.Ui_Dialog):
    OK_Signal = Signal()
    def __init__(self, parent):
        super().__init__(parent)
        self.setupUi(parent)
        self.model = None
        self.slice_cfg_p = Path(APP_SETTINGS["current_project"]) / "data" / "slice_data" / "slice.yaml"
        self.dataset = ""
        self.scale_model = ""
        self.setScalescbb()
        self.setSlice()

    def eventConnect(self):
        self.OK_pb.clicked.connect(self.ok_clicked)

    def ok_clicked(self):
        try:
            self.sliceDataset()
            self.getScaleModel()
            self.OK_Signal.emit()
        except ProcessLookupError as e:
            self.scale_model = ""
            self.dataset = ""
            QMessageBox.information(self, "提示", str(e))
    
    def currentSliceArgs(self):
        return {
                "use": self.Slice_gb.isChecked(),
                "slice_size": self.Slice_size_cbb.currentText(),
                "overlap": self.Overlap_cbb.currentText(),
            }
    
    def setSlice(self):
        if not self.slice_cfg_p.exists():
            self.slice_cfg_p.mkdir(parents=True, exist_ok=True)
            slice_cfg = self.currentSliceArgs()
        else:
            slice_cfg = yaml_load(self.slice_cfg_p)
            self.Slice_gb.setChecked(slice_cfg["use"])
            self.Slice_size_cbb.setCurrentText(slice_cfg["slice_size"])
            self.Overlap_cbb.setCurrentText(slice_cfg["overlap"])


    def sliceDataset(self):
        yaml_save(self.slice_cfg_p, self.currentSliceArgs())
        if self.Slice_gb.isChecked():
            self.dataset = str(Path(APP_SETTINGS["current_project"]) /"data" / "slice_data")
            train_dataset = self.parent().parent().sift_dataset.train_dataset
            val_dataset = self.parent().parent().sift_dataset.val_dataset
            slice_w, slice_h = [int(s) for s in self.Slice_size_cbb.currentText().split("*")]
            overlap_w_r, overlap_h_r = [int(s) for s in self.Overlap_cbb.currentText().split("*")]
            createSliceDataset(train_dataset, val_dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, self.dataset)
    
    def setScalescbb(self):
        args = self.parent().parent().cfgs_widget.args
        model = args["model"]
        if model.endswith(".pt") or model.endswith(".pth") or args["resume"]:
            self.Scale_gb.setEnabled(False)
            return ""
        self.model = yaml_load(model)
        scales = self.model.get("scales", None)
        assert scales is not None, f"模型{args["model"]}没有设置scales参数"
        scales = scales.keys().tolist()
        self.Scales_cbb.addItems(scales)
        scale = "n"
        slice_model = Path(getExperimentPath()) / "cfgs" / "scalemodel.yaml"
        if slice_model.exists():
            m = yaml_load(slice_model)
            scale = m.get("scale", "n")
        self.Scales_cbb.setCurrentText(scale)
        self.Scale_gb.setEnabled(True)
    
    def getScaleModel(self):
        if self.model:
            self.model["scale"] = self.Scales_cbb.currentText()
            self.scale_model = str(Path(getExperimentPath()) / "cfgs" / "scalemodel.yaml")
            yaml_save(self.scale_model, self.model)


        

        


