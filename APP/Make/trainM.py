import copy
import glob
import os
import time


from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from APP.Design import trainQT_ui

from pathlib import Path
import shutil
import torch
import numpy as np
import pandas as pd

from ultralytics.utils import yaml_load, yaml_save, DEFAULT_CFG_DICT, DEFAULT_CFG, LOGGER


from APP  import  APP_SETTINGS, PROJ_SETTINGS, EXPERIMENT_SETTINGS, APP_ROOT
from APP.Make.startM import Start
from APP.Make.extraargsM import ExtraArgs
from APP.Label.base import QInstances, QTransformerLabel
from APP.Label.labels import (DetectTransformerLabel,
                             SegmentTransformerLabel,
                             KeypointsTransformerLabel,
                             ClassifyTransformerLabel,
                             ObbTransformerLabel,
                             ConfusionMatrixLabel,
                             ShowLabel)
from APP.Ops.cfgs import CfgsTreeWidget
from APP.Ops.classes_show import ClassesView
from APP.Utils.scroll import ImageScroll
from APP.Utils.plotting import PgPlotLossWidget
from APP.Ops import SiftDataset, LabelOps, MenuTool, RunMes
from APP.Utils.ultralytics_enginer import Yolo, Rtdetr
from APP.Utils import guess_pt_task, guess_yaml_task, guess_dataset_task, getExperimentPath, getOpenFileName, get_models



class Train(QMainWindow, trainQT_ui.Ui_MainWindow):
    def __init__(self, app):
        super(Train, self).__init__()
        self.setupUi(self)
        self.screen = QApplication.primaryScreen()
        avail_size = self.screen.availableSize()
        self.resize(avail_size.width()*0.7, avail_size.height()*0.8)
        self.setStatusBar(QStatusBar())
        self.app = app

        self.cfg_path = ""
        self.pred_labels = {}
        self.img_label = None
        self.image_scroll=None
        self.label_ops = LabelOps(self)
        self.classes_view = ClassesView(self.Classes_lv)
        self.setUI()
        self.setPlot()
        self.sift_dataset = SiftDataset(self)
        self.eventConnect()
        self.start_w.show()


    def setUI(self):
        self.setLabel()
        self.setCfgsTree()
        self.menu_tool = MenuTool(self)
        self.start_w = Start(self)
        self.run = RunMes(self)
        self.Select_image_spliter.setStretchFactor(0,1)
        self.Select_image_spliter.setStretchFactor(1,0)
        self.tabifyDockWidget(self.Progress_dw, self.Sift_image_dw)
        self.Progress_dw.raise_()


    def setCfgsTree(self):
        self.cfgs_gl = QGridLayout(self.Args_dwc)
        self.cfgs_gl.setObjectName(u"cfgs_gl")
        self.cfgs_gl.setContentsMargins(0,0,0,0)
        self.cfgs_widget = CfgsTreeWidget(self)
        self.cfgs_widget.setObjectName(u"cfgs_widget")
        self.cfgs_gl.addWidget(self.cfgs_widget, 0, 0, 1, 1)

    def setLabel(self):
        self.images_label = ShowLabel(self, self.label_ops)
        self.images_label.setObjectName(u"images_label")

        self.image_select_gl = QGridLayout(self.Image_select_f)
        self.image_select_gl.setObjectName(u"image_select_gl")
        self.image_select_gl.setContentsMargins(0,0,0,0)
        self.image_scroll = ImageScroll(self.Image_select_f, self.images_label)
        self.image_scroll.setObjectName(u"image_scroll")
        self.image_select_gl.addWidget(self.image_scroll, 0, 0, 1, 1)

        self.show_img_gl = QGridLayout(self.Source_show_f)
        self.show_img_gl.setObjectName(u"show_img_gl")
        self.show_img_gl.setContentsMargins(2,2,2,2)
        self.setImgLabel(QTransformerLabel)

        self.show_confusion_norm_gl = QGridLayout(self.Confusion_norm_w)
        self.show_confusion_norm_gl.setObjectName(u"show_confusion_norm_gl")
        self.confusion_norm_label = ConfusionMatrixLabel(self.Confusion_norm_w)
        self.confusion_norm_label.setObjectName(u"confusion_norm_label")
        self.show_confusion_norm_gl.addWidget(self.confusion_norm_label, 0, 0, 1, 1)

        self.show_confusion_denorm_gl = QGridLayout(self.Confusion_denorm_w)
        self.show_confusion_denorm_gl.setObjectName(u"show_confusion_denorm_gl")
        self.confusion_denorm_label = ConfusionMatrixLabel(self.Confusion_denorm_w)
        self.confusion_denorm_label.setObjectName(u"confusion_denorm_label")
        self.show_confusion_denorm_gl.addWidget(self.confusion_denorm_label, 0, 0, 1, 1)





    def setImgLabel(self, transformerLabel):
        if self.img_label:
            self.img_label.deleteLater()
        self.img_label = transformerLabel(self)
        self.img_label.setObjectName(u"image_label")
        self.img_label.Show_Status_Signal.connect(self.showStatusMessage)
        self.show_img_gl.addWidget(self.img_label, 0, 0, 1, 1)
        self.show_img_gl.setContentsMargins(0,0,0,0)
        self.classes_view.setImgLabel(self.img_label)

        if self.label_ops:
            self.label_ops.updateImgLabel(self.img_label)
        if self.image_scroll:
            self.img_label.Next_Image_Signal.connect(self.image_scroll.nextImage)
            self.img_label.Last_Image_Signal.connect(self.image_scroll.lastImage)
            

    def setPlot(self):
        self.loss_plot = PgPlotLossWidget(self.Show_loss_f, background=QColor(255, 255, 243, 0))
        self.show_loss_gl = QGridLayout(self.Show_loss_f)
        self.show_loss_gl.setObjectName(u"show_loss_gl")
        self.show_loss_gl.setContentsMargins(0,0,5,0)
        self.show_loss_gl.addWidget(self.loss_plot, 0, 0)


    def eventConnect(self):
        self.start_w.ui.Start_Signal.connect(self.openExperiment)
        self.cfgs_widget.Task_Change_Signal.connect(self.changeTaskSlot)
        self.Train_a.triggered.connect(self.startTrain)
        self.Val_a.triggered.connect(self.startVal)
        self.Predict_a.triggered.connect(self.startPredict)
        self.Export_a.triggered.connect(self.startExport)
        self.confusion_norm_label.Select_signal.connect(self.ConfusionImagesSlot)
        self.confusion_denorm_label.Select_signal.connect(self.ConfusionImagesSlot)

        self.images_label.Click_Signal.connect(self.selectImageSlot)


    def getModel(self, weight, task):
        if task == "rt-detr":
            model = Rtdetr(weight)
        else:
            model = Yolo(weight, task)
        
        return model
    
    def checkPtModel(self, weight):
        """检查模型是否pt模型"""
        if not Path(weight).suffix in (".pt", ".pth"):
            QMessageBox.information(self, "提示", "模型错误，请检查模型是否为pt模型")
            return False
        return True

    def startTrain(self):
        if self.Train_a.text() == "训练":
            if Path(getExperimentPath()).parent.name == "expcache":
                QMessageBox.information(self, "提示", "检测到实验位于缓存区，请将实验保存至实验区再进行训练")
                if not self.saveAsExperiment(True, True):
                    return
            
            #核查恢复训练参数
            if self.cfgs_widget.getValue("resume") and Path(self.cfgs_widget.getValue("model")).suffix not in (".pt", ".pth"):  
                self.cfgs_widget.setValue("resume", False)

            #设置额外参数  "data", "imgsz", "epoch", "model", "batch", "epoch"
            extra_args = {}
            if not self.cfgs_widget.args["resume"]:
                ok, extra_args = ExtraArgs(self).exec()
                if not ok:
                    return
            self.Progress_dw.raise_()
            LOGGER.stop = False
            self.cfgs_widget.save()

            #获取模型
            weight = extra_args.get("model", None) or self.cfgs_widget.args["model"]
            task = self.cfgs_widget.args["task"]
            model = self.getModel(weight, task)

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
            
            #保存实验路径
            DEFAULT_CFG.save_dir = getExperimentPath()

            #加载预训练模型
            if isinstance(self.cfgs_widget.args["pretrained"], str):
                model.load(self.cfgs_widget.args["pretrained"])   

            #恢复训练时恢复切图参数
            if self.cfgs_widget.args["resume"]:  
                #继承切图数据集
                if EXPERIMENT_SETTINGS["slice"]:
                    sd = Path(APP_SETTINGS["current_project"]) /"data" / "slice_data"/ "dataset.yaml"
                    extra_args.update({"data", str(sd)})
                    extra_args.update({"imgsz": int(EXPERIMENT_SETTINGS["slice_size"].split("*")[0])})

            #将部分额外参数同步至训练参数
            for arg in ("imgsz", "batch", "epochs"):
                if extra_args.get(arg, None):
                    self.cfgs_widget.setValue(arg, extra_args.pop(arg))

            #训练补充参数
            kwargs = {
                "exist_ok": True,  #覆盖实验
                **extra_args
            }
            
            model.lyTrain(cfg=self.cfg_path, **kwargs)
            self.Train_a.setText("停止")
            self.Train_a.setEnabled(False)
        else:
            LOGGER.stop = True
            self.Train_a.setText("训练")
            self.Train_a.setEnabled(False)


    def startVal(self):
        self.Progress_dw.raise_()
        self.cfgs_widget.save()
        weight = self.cfgs_widget.args["model"]
        task = self.cfgs_widget.args["task"]
        model = self.getModel(weight, task)
        if not self.checkPtModel(weight): return
        args = copy.deepcopy(self.cfgs_widget.args)
        args["save_dir"] = getExperimentPath()
        model.lyVal(**args)

    def startPredict(self):
        self.cfgs_widget.save()
        weight = self.cfgs_widget.args["model"]
        task = self.cfgs_widget.args["task"]
        if self.cfgs_widget.args["source"] == "选中图像":
            source = self.images_label.getSelectedImgs()
        else:
            source = self.cfgs_widget.args["source"]
        model = self.getModel(weight, task)
        if not self.checkPtModel(weight): return
        model.overrides = {**self.cfgs_widget.args, **model.overrides}
        self.pred_labels = model.lyPredict(source=source, stream=True, save_dir=getExperimentPath(),conf=self.cfgs_widget.args["conf"], iou=self.cfgs_widget.args["iou"])
        if self.pred_labels is None:
            self.pred_labels = {}
        if self.img_label.im_file in self.pred_labels.keys():
            self.img_label.loadPredLabel(self.pred_labels[self.img_label.im_file])

    def startExport(self):
        self.cfgs_widget.save()
        weight = self.cfgs_widget.args["model"]
        task = self.cfgs_widget.args["task"]
        model = self.getModel(weight, task)
        if not self.checkPtModel(weight): return
        model.overrides = {**self.cfgs_widget.args, **model.overrides}
        model.lyExport(device="cpu" if self.cfgs_widget.getValue("device").lower() == "cpu" else "cuda")

    

    #SLOT 外部槽
    def changeTaskSlot(self, task):
        if task in ["detect", "v5detect", "rt-detr"]:
            transformerLabel = DetectTransformerLabel
        elif task in ["segment", "v5segment"]:
            transformerLabel = SegmentTransformerLabel
        elif task == "obb":
            transformerLabel = ObbTransformerLabel
        elif task == "pose":
            transformerLabel = KeypointsTransformerLabel
        elif task == "classify":
            transformerLabel = ClassifyTransformerLabel
        else:
            transformerLabel = QTransformerLabel
        self.show_img_gl.removeWidget(self.img_label)
        self.setImgLabel(transformerLabel)
        self.label_ops.updateTask(task)


    def ConfusionImagesSlot(self, key):
        """往scoll加载图像集"""
        self.Select_dataset_cbb.setCurrentText(key)
        self.Select_class_cbb.setCurrentText("all")
        self.Select_search_le.setText("")

    def selectImageSlot(self, label):
        """选中图像槽"""
        im_file = label["im_file"]
        self.img_label.load_image(im_file, label)
        if im_file in self.pred_labels.keys():
            self.img_label.loadPredLabel(self.pred_labels[im_file])
        else:
            self.img_label.pred_label = None
        self.Image_num_le.setText(str(self.images_label.show_files.index(im_file) + 1))
        self.label_ops.painter_tool.setTrainVal()
        if isinstance(self.img_label, SegmentTransformerLabel):
            self.label_ops.painter_tool.pencil_set.ui.setMaxSize()

    def showStatusMessage(self, str):
        self.statusBar().showMessage(str)


    def buildDataset(self, data):
        self.sift_dataset.build(data, self.cfgs_widget.args["task"], self.cfgs_widget.args)
        self.cfgs_widget.setValue("data", self.sift_dataset.data)
        self.cfgs_widget.save()
        self.label_ops.updateDataset(self.sift_dataset.train_set,
                                        self.sift_dataset.val_set,
                                        self.sift_dataset.train_path,
                                        self.sift_dataset.val_path)
        self.sift_dataset.initLoadDataset()
        self.sift_dataset.sift_tool.initSifter()  #初始化筛选器
        self.image_scroll.horBarValueChangedSlot()

    def openExperiment(self, experiment):
        experiment_path = Path(getExperimentPath(experiment))
        cfg_path = experiment_path / "cfgs" / "cfg.yaml"
        #检查实验是否存在,不存在则创建新实验
        if not experiment_path.exists():
            experiment_path.mkdir(parents=True,exist_ok=True)
        if not (experiment_path / "cfgs"/ "cfg.yaml").exists():
            (experiment_path / "cfgs").mkdir(parents=True, exist_ok=True)
            if self.cfg_path != "": #复制前一个实验参数
                shutil.copy(self.cfg_path, experiment_path / "cfgs")
                shutil.copy(str(Path(self.cfg_path).parents[1] / "SETTINGS.yaml"), experiment_path)
            else:  #新建默认参数
                cfg = copy.deepcopy(DEFAULT_CFG_DICT)
                cfg["task"] = PROJ_SETTINGS["task"]
                yaml_save(cfg_path, cfg)
        else:
            cfg = yaml_load(cfg_path)
            models = guess_dataset_task(cfg["data"])
            if cfg["task"] not in models:
                QMessageBox.information(self, "提示", f"实验任务{cfg['task']}与数据集{cfg["data"]}不兼容，已自动更改实验任务为{models[0]}")
                cfg["task"] = models[0]
                yaml_save(cfg_path, cfg)
        
        EXPERIMENT_SETTINGS.load(experiment)
        self.cfg_path = cfg_path
        self.cfgs_widget.updateTrees(self.cfg_path)
        self.changeTaskSlot(self.cfgs_widget.args["task"])
        self.setWindowTitle(str(experiment_path))
        self.buildDataset(self.cfgs_widget.args["data"])
        self.run.updateConfusion()
        self.run.updateLoss()

    def keyPressEvent(self, event):
        self.img_label.keyPressEvent(event)
    
    def saveExperiment(self):
        self.cfgs_widget.save()
    
    def saveAsExperiment(self, open=True, delete=False):
        """实验另存为
        Args:
            open: 是否打开新实验
            delete:是否删除旧实验
        Returns:
            (bool): 另存为成功返回True, 否则返回False"""
        name, ok = QInputDialog.getText(self, "实验另存为", "实验名称：", text=Path(getExperimentPath()).name+"_1")
        if ok and name != "":
            exp_p = Path(getExperimentPath(name))
            if exp_p.exists():
                QMessageBox.information(self, "提示", "实验已存在，请重新命名")
                return self.saveAsExperiment()
            self.saveExperiment()
            shutil.copytree(getExperimentPath(), str(exp_p))
            if delete:
                shutil.rmtree(getExperimentPath())
            PROJ_SETTINGS.update({"current_experiment":name})
            if open: 
                self.openExperiment(name)
            return True
        elif ok and name == "":
            QMessageBox.information(self, "提示", "保存失败，实验名称不能为空")
        return False

    def closeEvent(self, event: QCloseEvent):
        if self.Train_a.text() == "停止":
            ans = QMessageBox.information(self, "提示", "实验正训练中，请确认是否退出", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if ans == QMessageBox.Yes:
                event.accept()
            else:
                event.ignore()
        if getattr(self.cfgs_widget, "opt"):
            self.saveExperiment()
        if Path(getExperimentPath()).parent.name == "expcache":
            ans = QMessageBox.information(self, "提示", "实验未保存，请问是否保存实验", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if ans == QMessageBox.Yes:
                if not self.saveAsExperiment(False, True):
                    event.ignore()
            elif ans == QMessageBox.Cancel:
                event.ignore()
            else:
                shutil.rmtree(getExperimentPath())
                event.accept()

        




