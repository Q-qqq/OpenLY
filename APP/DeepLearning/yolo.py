import glob
import os
from pathlib import Path

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

import pandas as pd

from APP.Utils import getExperimentPath
from ultralytics import YOLO,RTDETR
from ultralytics.utils import LOGGER, threaded, yaml_load
from APP.DeepLearning.base import Model

from APP import PROJ_SETTINGS, EXPERIMENT_SETTINGS


class Yolo(Model):
    def __init__(self, configs, dataset):
        super().__init__(configs, dataset)
        self.configs["exist_ok"] = True

    def load_model(self, model, task):
        if task == "rt_detr":
            return RTDETR(model)
        return YOLO(model, task)
    
    def train(self):
        self.configs["data"] = str(Path(PROJ_SETTINGS["name"]) / "data" / "dataset" / "dataset.yaml")

        # check val
        val_path = Path(self.configs["data"]).parent / "val"
        vals = glob.glob(str(val_path / "**"/ "**.txt"), recursive=True)
        assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"
        
        #恢复训练
        if self.configs["resume"]:
            assert Path(self.configs("model")).suffix not in (".pt", ".pth"), "恢复训练时必须选择一个恢复训练的pt模型"
            if self.configs["slice"]: # 切分
                slice_data = yaml_load(self.slice_dataset)
                slice_sz = max(slice_data["slice_w"], slice_data["slice_h"])
                self.configs["imgsz"] = slice_sz
                self.configs["data"] = self.slice_dataset
        else:
            #切分数据集
            if self.configs["slice"]:
                if self.sliceDataset():
                    self.configs["imgsz"] = max(self.configs["slice_w"], self.configs["slice_h"])
                    self.configs["data"] = self.slice_dataset
                else:
                    LOGGER.warning(self.parent(), "提示", "切分数据集失败，将默认不使用切分数据集")
                    self.configs["slice"] = False
        
        for k in ("slice", "slice_w", "slice_h", "overlap_w_r", "overlap_h_r", "bg_scale"):
            if k in self.configs:
                self.configs.pop(k, None)

        model = self.load_model(self.configs.get("model", ""), self.configs.get("task", "detect"))

        #预训练模型
        if isinstance(self.configs["pretrained"], str) and Path(self.configs["pretrained"]).exists():
            model.load(self.configs["pretrained"])

        #是否覆盖实验
        results = Path(getExperimentPath()) / "results.csv"
        if results.exists():   #覆盖实验将删除前实验结果数据
            data = pd.read_csv(results)
            x = data.values[:, 0]
            if not model.ckpt or ( model.ckpt and model.ckpt["epoch"] != int(x[-1])-1):  #ckpt为空 或 不为空且epoch与训练数据epoch不符合
                req = QMessageBox.question(self, "训练提示", "实验已存在训练结果，是否重新进行训练")
                if req == QMessageBox.StandardButton.Yes:
                    os.remove(results)
                else:
                    return
        
        model.train(**self.configs)

    def val(self):
        pass