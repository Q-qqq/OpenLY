from pathlib import Path
from PySide6.QtCore import *


from APP import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Data.sahi import createSliceDataset

class Model(QObject):
    Interrupt_Signal = Signal(str)
    Predict_Finish_Signal = Signal(dict)
    def __init__(self, configs, dataset):
        super().__init__(None)
        self.dataset = dataset
        self.configs = configs
        self.configs["project"] = str(Path(PROJ_SETTINGS["name"]) / "experiments")
        self.configs["name"] = EXPERIMENT_SETTINGS["name"]
        
        self.slice_dataset = str(Path(PROJ_SETTINGS["name"]) /"data" / "slice_data"/ "dataset.yaml")
        

    def train(self, configs):
        pass

    def val(self, configs):
        pass

    def predict(self, configs):
        pass

    def export(self, configs):
        pass

    def sliceDataset(self, slice_w, slice_h, overlap_w_r, overlap_h_r, bg_scale):
        try:
            createSliceDataset(self.dataset,
                            slice_w,
                            slice_h,
                            overlap_w_r,
                            overlap_h_r,
                            Path(self.slice_dataset).parent,
                            bg_scale,
                            )
            EXPERIMENT_SETTINGS.update({"slice": True})
            return True
        except:
            return False

