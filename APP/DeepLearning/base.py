from pathlib import Path
from PySide6.QtCore import *
import torch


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

    def save_pred_label(self, label_file, conf, cls, bboxes=None, segments=None, keypoints=None):
        if bboxes is None:
            return
        if not Path(label_file).parent.exists():
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        if not self.dataset.use_classify:
            texts = []
            for i in range(len(bboxes)):
                line = (cls[i], *(bboxes[i].view(-1) if isinstance(bboxes[i], torch.Tensor) else bboxes[i].reshape(-1)))
                if segments:
                    line = (cls[i], *(
                        segments[i].view(-1) if isinstance(segments[i], torch.Tensor) else segments[i].reshape(-1)))
                elif keypoints:
                    line = (cls[i], *(keypoints[i].view(-1) if isinstance(keypoints[i], torch.Tensor) else
                                        keypoints[i].reshape(-1)))
                line += (conf[i],)
                texts.append(("%g " * len(line)).rstrip() % line)
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)

            with open(label_file, "w") as f:
                f.writelines(text + "\n" for text in texts)
        else:
            with open(label_file, "w") as f:
                f.write(f"{conf},{cls}")
