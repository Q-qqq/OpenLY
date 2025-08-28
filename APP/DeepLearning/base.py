from pathlib import Path
from PySide6.QtCore import *
from ultralytics.utils import LOGGER

from APP import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Data.sahi import createSliceDataset

class Model(QObject):
    Train_Interrupt_Signal = Signal(str)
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

    def sliceDataset(self):
        if self.configs.get("slice", False):
            try:
                slice_w = self.configs.get("slice_w", 256)
                slice_h = self.configs.get("slice_h", 256)
                overlap_w_r = self.configs.get("slice_overlap_w_r", 0.25)
                overlap_h_r = self.configs.get("slice_overlap_h_r", 0.25)
                bg_scale = self.configs.get("bg_scale", 0.5)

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
        EXPERIMENT_SETTINGS.update({"slice": False})
        return False

