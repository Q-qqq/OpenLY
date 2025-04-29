from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from pathlib import Path

from ultralytics.utils import yaml_load, yaml_save
from ultralytics.nn.tasks import yaml_model_load

from APP.Design import extra_argsQT_ui
from APP.Data.sahi import createSliceDataset
from APP.Frameless import FramelessDialog
from APP import APP_SETTINGS, PROJ_SETTINGS
from APP.Utils import getExperimentPath



class ExtraArgs(FramelessDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.ui = Ui_ExtraArgs(self)
        self.state = False
        self.init_ui()
        self.eventConnect()

    def eventConnect(self):
        self.ui.OK_Signal.connect(self.ok_slot)
    
    def ok_slot(self):
        self.state = True
        self.done(1)

    def exec(self):
        super().exec()
        return self.state, self.ui.slice_dataset, self.ui.slice_model, self.ui.slice_size

    


class Ui_ExtraArgs(QObject, extra_argsQT_ui.Ui_Dialog):
    OK_Signal = Signal()
    def __init__(self, parent):
        super().__init__(parent)
        self.setupUi(parent)
        self.model = None
        self.slice_cfg_p = Path(APP_SETTINGS["current_project"]) / "data" / "slice_data" / "slice.yaml"
        self.slice_dataset = ""
        self.slice_model = ""
        self.slice_size = None
        self.setScalescbb()
        self.setSlice()
        self.eventConnect()

    def eventConnect(self):
        self.OK_pb.clicked.connect(self.ok_clicked)

    def ok_clicked(self):
        try:
            self.sliceDataset()
            self.getScaleModel()
            self.slice_size = int(self.Slice_size_cbb.currentText().split("*")[0])
            self.OK_Signal.emit()
        except ProcessLookupError as e:
            self.slice_model = ""
            self.slice_dataset = ""
            self.slice_size = None
            QMessageBox.information(self, "提示", str(e))
    
    def currentSliceArgs(self):
        return {
                "slice_size": self.Slice_size_cbb.currentText(),
                "overlap": self.Overlap_cbb.currentText(),
            }
    
    def setSlice(self):
        if not self.slice_cfg_p.exists():
            self.slice_cfg_p.parent.mkdir(parents=True, exist_ok=True)
            slice_cfg = self.currentSliceArgs()
        else:
            slice_cfg = yaml_load(self.slice_cfg_p)
            self.Slice_gb.setChecked(PROJ_SETTINGS["slice_use"])
            self.Slice_size_cbb.setCurrentText(slice_cfg["slice_size"])
            self.Overlap_cbb.setCurrentText(slice_cfg["overlap"])


    def sliceDataset(self):    
        yaml_save(self.slice_cfg_p, self.currentSliceArgs())
        PROJ_SETTINGS.update({"slice_use": self.Slice_gb.isChecked()})
        if self.Slice_gb.isChecked():
            self.slice_dataset = str(Path(APP_SETTINGS["current_project"]) /"data" / "slice_data"/ "dataset.yaml")
            train_dataset = self.parent().parent().sift_dataset.train_set
            val_dataset = self.parent().parent().sift_dataset.val_set
            slice_w, slice_h = [int(s) for s in self.Slice_size_cbb.currentText().split("*")]
            overlap_w_r, overlap_h_r = [float(s) for s in self.Overlap_cbb.currentText().split("*")]
            createSliceDataset(train_dataset, val_dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, Path(self.slice_dataset).parent)
    
    def setScalescbb(self):
        args = self.parent().parent().cfgs_widget.args
        model = args["model"]
        if model.endswith(".pt") or model.endswith(".pth") or args["resume"]:
            self.Scale_gb.setEnabled(False)
            return
        self.model = yaml_model_load(model)
        scales = self.model.get("scales", None)
        assert scales is not None, f"模型{args["model"]}没有设置scales参数"
        scales = list(scales.keys())
        self.Scales_cbb.addItems(scales)
        scale = self.model["scale"] or "n"
        slice_model = Path(getExperimentPath()) / "cfgs" / "scalemodel.yaml"
        if slice_model.exists():
            m = yaml_load(slice_model)
            scale = m.get("scale", "n")
        self.Scales_cbb.setCurrentText(scale)
        self.Scale_gb.setEnabled(True)
    
    def getScaleModel(self):
        if self.model:
            self.model["scale"] = self.Scales_cbb.currentText()
            self.slice_model = str(Path(getExperimentPath()) / "cfgs" / "scalemodel.yaml")
            yaml_save(self.slice_model, self.model)


        

        


