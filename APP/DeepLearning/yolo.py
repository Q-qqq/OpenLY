import glob
import os
from pathlib import Path
import traceback

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

import pandas as pd

from APP.Utils import getExperimentPath
from ultralytics import YOLO,RTDETR
from ultralytics.nn.tasks import guess_model_scale, torch_safe_load
from ultralytics.utils import LOGGER, threaded, yaml_load, yaml_save
from APP.DeepLearning.base import Model

from APP import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from ultralytics.utils.checks import check_yaml


class Yolo(Model):
    def __init__(self, configs, dataset):
        super().__init__(configs, dataset)
        self.configs["exist_ok"] = True

    def load_model(self, model, task):
        if task == "rt_detr":
            return RTDETR(model)
        return YOLO(model, task)
    
    def get_model_path(self, model, scale):
        """复制yaml模型至实验路径，并重命名设置模型尺寸nmslx"""
        if Path(model).suffix in (".yaml",".yam"):
            model_path = check_yaml(model)
            s = guess_model_scale(model_path)
            model_cfg = yaml_load(model_path)
            scales = model_cfg.get("scales", {})
            if s != "":
                LOGGER.info(f"模型{model}已指定模型尺寸{s},无法更改")
            if scales and scale not in scales:
                LOGGER.info(f"模型{model}不存在尺寸{scale},请在{list(scales.keys)}中选择")

            new_model = Path(model)
            if s == "" and scale in scales:
                model_name = Path(model).stem
                names = model_name.split("-")
                names[0] +=  scale
                new_model = Path(model).with_stem("-".join(names))
            new_model_path = Path(getExperimentPath()) / "cfgs" / "models"/ new_model.name 
            if not new_model_path.parent.exists():
                new_model_path.parent.mkdir(parents=True, exist_ok=True)
            yaml_save(new_model_path, model_cfg)
            return str(new_model_path)
        return model

    @threaded
    def train(self):
        # try:
        LOGGER.training = True
        self.configs["data"] = str(Path(PROJ_SETTINGS["name"]) / "data" / "dataset" / "dataset.yaml")
        #恢复训练
        if self.configs["resume"]:
            if self.configs["model"] in ("last.pt", "best.pt"):
                self.configs["model"] = str(Path(getExperimentPath()) / self.configs["model"])
            assert Path(self.configs["model"]).exists(), f"模型{self.configs["model"]}不存在"
            assert Path(self.configs["model"]).suffix in (".pt", ".pth"), "恢复训练时必须选择一个恢复训练的pt模型"
            ckpt = torch_safe_load(self.configs["model"])
            if "save_dir" in ckpt["train_args"]:
                save_dir = Path(self.configs["project"]) / self.configs["name"]
                assert save_dir == str(Path(ckpt["train_args"]["save_dir"])), f"需要恢复训练的模型{self.configs["model"]}与当前实验路径不符，请选择当前实验训练的模型"
        
        # check val
        val_path = Path(self.configs["data"]).parent / "val"
        vals = glob.glob(str(val_path / "**"/ "**.txt"), recursive=True)
        assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"
        
        # 设置模型尺寸
        scale = self.configs.pop("model_scale", "n")
        model = self.configs["model"]
        self.configs["model"] = self.get_model_path(model, scale)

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


        #切分
        if self.configs["slice"]: # 切分
            if self.configs["resume"]:
                slice_data = yaml_load(self.slice_dataset)
                slice_sz = max(slice_data.get("slice_w", 256), slice_data.get("slice_h", 256))
                self.configs["imgsz"] = slice_sz
                self.configs["data"] = self.slice_dataset
            else:
                #切分数据集
                if self.sliceDataset():
                    self.configs["imgsz"] = max(self.configs.get("slice_w", 256), self.configs.get("slice_h", 256))
                    self.configs["data"] = self.slice_dataset
                else:
                    LOGGER.warning(self.parent(), "提示", "切分数据集失败，将默认不使用切分数据集")
                    self.configs["slice"] = False
        
        
        #去除yolo外参数
        for k in ("slice", "slice_w", "slice_h", "slice_overlap_w_r", "slice_overlap_h_r", "bg_scale"):
            if k in self.configs:
                self.configs.pop(k, None)

        model.train(**self.configs)
        # except Exception as ex:
        #     # 获取详细的异常信息，包括堆栈跟踪
        #     detailed_error = f"错误类型: {type(ex).__name__}\n错误信息: {str(ex)}\n\n堆栈跟踪:\n{traceback.format_exc()}"
        #     self.Train_Interrupt_Signal.emit(detailed_error)

    def val(self):
        pass