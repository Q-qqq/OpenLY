from functools import wraps
import torch
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *


from pathlib import Path
from ultralytics_old.utils import yaml_load, yaml_save, LOGGER


import time
import copy
import math
import numpy as np
import glob

__version__ = "洛业LY:2.2.3"

FILE = Path(__file__).resolve()
APP_ROOT = FILE.parents[1]  # APP根目录


FILL_RULE = Qt.WindingFill

class Setting(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)  # 创建字典
        self.file = None

    def save(self):
        """保存当前配置到YAML文件"""
        if self.file:
            yaml_save(self.file, dict(self))

    def load(self, path):
        """加载新的项目或者切换项目"""
        self.file = Path(path)

        if not self.file.exists():
            self.save()
        self.update(yaml_load(self.file))
        correct_keys = self.keys() == self.defaults.keys()
        correct_type = all(type(a) is type(b) for a, b in zip(self.values(), self.defaults.values()))
        if self.get("version"):
            correct_version = self["version"].split(":")[0] == self.defaults["version"].split(":")[0]
        if not (correct_keys and correct_type and correct_version):
            LOGGER.warning(f"项目配置与软件不匹配，配置将恢复默认状态，更新至{self.file}")
            self.reset()

    def checkVersion(self, version):
        """检查版本是否与软件版本匹配"""
        pass

    def update(self, *args, **kwargs):
        """更新一个配置值"""
        super().update(*args, **kwargs)
        self.save()

    def reset(self):
        """重置"""
        self.clear()
        self.update(self.defaults)
        self.save()

class APPSetting(Setting):
    """
        管理存储在yaml文件中的APP设置
        """

    def __init__(self):
        self.defaults = {
            "version": __version__,
            "projects": [],
            "current_project":"",
            "default_dir": "C://",
            "default_file": "C://",
            "style": "technology",
            
        }
        super().__init__(copy.deepcopy(self.defaults))  # 创建字典
        self.load(APP_ROOT / "SETTINGS.yaml")
        self.checkProjects()

    def addProject(self, project):
        project = str(Path(project))
        self["projects"].append(project)
        self["current_project"] = project
        self.checkProjects()
        self.save()
    
    def removeProject(self, project):
        """从项目列表中删除一个项目"""
        project = str(Path(project))
        if project in self["projects"]:
            self["projects"].remove(project)
            if self["current_project"] == project:
                self["current_project"] = ""
        self.checkProjects()
        self.save()
    
    def checkProjects(self):
        """检查项目是否存在且不重复"""
        self["projects"] = [str(Path(p)) for p in self["projects"]]
        projects = copy.copy(self["projects"])
        for project in projects:
            if self["projects"].count(project) > 1:
                self["projects"].remove(project)
            if not Path(project).exists() or project == "":
                self["projects"].remove(project)
        self.save()
    
    @property
    def projects(self):
        """返回所有存在的项目"""
        self.checkProjects()
        return copy.deepcopy(self["projects"])
    

class ProjectSetting(Setting):
    def __init__(self):
        self.defaults = {
            "name": "",
            "version": __version__,
            "time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
            "save_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
            "experiments": [],
            "current_experiment": "",
            "init_task": "detect", # 初始任务
            
        }
        super().__init__(copy.deepcopy(self.defaults))

    def save(self):
        """保存当前配置到YAML文件"""
        if self.file:
            self["save_time"] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            yaml_save(self.file, dict(self))

    def load(self,project_path):
        """加载新的项目或者切换项目"""
        super().load(Path(project_path) / "SETTINGS.yaml")
        self["name"] = str(Path(project_path))
    @property
    def dataset(self):
        root = Path(self["name"]) / "data" / "dataset"
        return root / "dataset.yaml" if self["init_task"] != "classify" else root
    
    def addExperiment(self, experiment):
        """向实验列表中添加一个实验"""
        if experiment not in self["experiments"]:
            self["experiments"].append(experiment)
            self.save()
    
    def removeExperiment(self, experiment):
        """从实验列表中删除一个实验"""
        if experiment in self["experiments"]:
            self["experiments"].remove(experiment)
            if self["current_experiment"] == experiment:
                self["current_experiment"] = ""
            self.save()
    
    def renameExperiment(self, old_experiment, new_experiment):
        """重命名实验"""
        if old_experiment in self["experiments"]:
            index = self["experiments"].index(old_experiment)
            self["experiments"][index] = new_experiment
            if self["current_experiment"] == old_experiment:
                self["current_experiment"] = new_experiment
            self.save()
    
    def checkExperiments(self):
        project = PROJ_SETTINGS["name"]
        experiments_path = Path(project) / "experiments"
        checked_experiments = []
        for experiment in self["experiments"]:
            if experiment in checked_experiments:
                continue
            if (experiments_path / experiment).exists():
                checked_experiments.append(experiment)
        self["experiments"] = checked_experiments
        self.save()
    
    @property
    def experiments(self):
        self.checkExperiments()
        return copy.deepcopy(self["experiments"])
    
    @property
    def slice_dataset_path(self):
        root = Path(self["name"]) / "data" / "slice_data"
        return root / "dataset.yaml"


class ExperimentSetting(Setting):
    def __init__(self):
        self.defaults = {
            "name": "",
            "version": __version__,
            "time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
            "save_time": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
            "task": "detect",
            "description": "暂无描述",
            "confusion": [],
            "slice": False,
            "level": "初学者",
        }
        super().__init__(copy.deepcopy(self.defaults))

    def save(self):
        """保存当前配置到YAML文件"""
        if self.file:
            self["save_time"] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
            yaml_save(self.file, dict(self))

    def load(self, experiment):
        """加载新的实验或者切换实验"""
        super().load(Path(PROJ_SETTINGS["name"]) / "experiments" /  experiment / "SETTINGS.yaml")
        self["name"] = experiment
        self.save()
        PROJ_SETTINGS["current_experiment"] = experiment
        PROJ_SETTINGS.save()
    
    def setDescription(self, des):
        self.update({"description": des})
    
    def get_pred_path(self, im_file):
        im_name = Path(im_file).stem
        return self.path / "labels" / f"{im_name}.txt"
    @property
    def path(self):
        return Path(PROJ_SETTINGS["name"]) / "experiments" / self["name"]
    
    @property
    def loss_path(self):
        return self.path / "metrics" / "loss.csv"
    
    @property
    def pr_path(self):
        return self.path / "metrics" / "PR.csv"
    
    @property
    def map_path(self):
        return self.path / "metrics" / "map.csv"

    @property
    def confusion_path(self):
        return self.path / "metrics" / "Confusion_Matrix_Imfiles.yaml"

    @property
    def train_cfg_path(self):
        return self.path / "cfgs" / "train_cfg.yaml"
    
    @property
    def val_cfg_path(self):
        return self.path / "cfgs" / "val_cfg.yaml"
    
    @property
    def predict_cfg_path(self):
        return self.path / "cfgs" / "predict_cfg.yaml"



APP_SETTINGS = APPSetting()
PROJ_SETTINGS = ProjectSetting()
EXPERIMENT_SETTINGS = ExperimentSetting()














