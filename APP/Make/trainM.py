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
                             ConfusionMatrixLabel)
from APP.Ops.cfgs import CfgsTreeWidget
from APP.Ops.classes_show import ClassesView
from APP.Utils.scroll import ImageScroll
from APP.Utils.plotting import PgPlotLossWidget
from APP.Ops import MenuTool, RunMes
from APP.Utils.ultralytics_enginer import Yolo, Rtdetr
from APP.Utils import checkProject, guess_pt_task, guess_yaml_task, guess_dataset_task, getExperimentPath, getOpenFileName, get_models
from APP.Ops.sift import SiftTool
from ultralytics.utils.files import increment_path
from APP.Data.datasets import Dataset
from APP.Ops.label_tool import PainterTool
from APP.Utils.smooth_list_view import SmoothListView
from APP.Frameless.main import MainWindow
from APP.Make.argsconfigM import ArgsConfig

class Train(MainWindow):
    def __init__(self, app):
        super().__init__()
        self.ui = Ui_Train(self, app)
        # 初始化Frameless窗口属性
        self.init()

    def on_exit(self):
        if self.ui.close():
            super().on_exit()


class Ui_Train(QObject, trainQT_ui.Ui_MainWindow):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.setupUi(parent)
        self.screen = QApplication.primaryScreen()
        avail_size = self.screen.availableSize()
        self.parent().resize(avail_size.width()*0.8, avail_size.height()*0.9)
        qr = self.parent().frameGeometry()
        cp = QPoint(avail_size.width() // 2, avail_size.height() // 2)
        qr.moveCenter(cp)
        self.parent().move(qr.topLeft())
        self.parent().setStatusBar(QStatusBar())
        self.setSiftImagesLv()
        self.app = app
        self.cfg_path = ""
        self.pred_labels = {}
        self.img_label = None
        self.dataset = Dataset()
        self.painter_tool = PainterTool(self.parent(),
                                        self.Tool_show_pred_pb,
                                        self.Tool_show_true_pb,
                                        self.Tool_pred_to_true_pb,
                                        self.Tool_levels_augment_pb,
                                        self.Tool_train_rb,
                                        self.Tool_val_rb,
                                        self.Tool_no_label_rb,
                                        self.Tool_pen_pb,
                                        self.Tool_pencil_pb,
                                        self.Tool_fast_select_pb,
                                        self.Tool_paint_pb,
                                        self.img_label,
                                        self.dataset)
        self.sift_tool = SiftTool(self.parent(),
                                  self.statusbar,
                                  self.Select_id_cbb,
                                  self.Select_date_cbb,
                                  self.Select_date_pb,
                                  self.Select_dataset_cbb,
                                  self.Select_class_cbb,
                                  self.Select_confusion_cbb,
                                  self.Select_tags_cbb,
                                  self.Select_search_le,
                                  self.Select_ops_cbb,
                                  self.Select_batch_ops_pb,
                                  self.Select_all_pb,
                                  self.Select_update_pb,
                                  self.Select_reset_pb,
                                  self.Sift_images_lv,
                                  self.dataset)
        self.classes_view = ClassesView(self.parent(),
                                        self.dataset,
                                        self.Classes_lv)
        self.setUI()
        self.setPlot()
        self.eventConnect()
        # 将Start对话框设置为模态对话框，防止用户在显示时操作Train窗口
        self.start_w.setWindowModality(Qt.ApplicationModal)
        self.start_w.show()


    def setUI(self):
        self.setLabel()
        self.setCfgsTree()
        self.menu_tool = MenuTool(self.parent(), self.Head_layout)
        self.start_w = Start(self.parent())
        self.run = RunMes(self.parent(),
                          self.Run_mes_te,
                          self.Batch_mes_le,
                          self.Tip_te,
                          self.Train_progressbar,
                          self.confusion_label,
                          self.dataset,
                          )
        self.Select_image_splitter.setSizes([self.parent().width() * 0.7, self.parent().width() * 0.3])
        self.Show_splitter.setSizes([self.parent().width() * 0.25, self.parent().width() * 0.6, self.parent().width() * 0.25])
        self.Show_output_splitter.setSizes([self.parent().height() * 0.6, self.parent().height() * 0.4])
        self.Results_splitter.setSizes([self.parent().height() *0.5, self.parent().height() * 0.5])
        
    def setSiftImagesLv(self):
        self.sift_gl = QGridLayout(self.Sift_images_f)
        self.sift_gl.setContentsMargins(0 ,0 ,0 ,0)
        self.Sift_images_lv = SmoothListView(self.parent())
        self.Sift_images_lv.setSmoothScrollStep(horizontal_step=200)
        self.Sift_images_lv.setObjectName(u"sift_images_lv")
        self.sift_gl.addWidget(self.Sift_images_lv, 0 ,0 ,1, 1)
    def setCfgsTree(self):
        self.cfgs_gl = QGridLayout(self.Experiments_show_f)
        self.cfgs_gl.setObjectName(u"cfgs_gl")
        self.cfgs_gl.setContentsMargins(0,0,0,0)
        self.cfgs_widget = CfgsTreeWidget(self.parent())
        self.cfgs_widget.setObjectName(u"cfgs_widget")
        self.cfgs_gl.addWidget(self.cfgs_widget, 0, 0, 1, 1)

    def setLabel(self):
        self.show_img_gl = QGridLayout(self.Source_show_f)
        self.show_img_gl.setObjectName(u"show_img_gl")
        self.show_img_gl.setContentsMargins(2,2,2,2)
        self.setImgLabel(QTransformerLabel)

        self.show_confusion_gl = QGridLayout(self.Show_confusion_f)
        self.show_confusion_gl.setObjectName(u"show_confusion_gl")
        self.confusion_label = ConfusionMatrixLabel(self.Show_confusion_f)
        self.confusion_label.setObjectName(u"confusion_label")
        self.show_confusion_gl.addWidget(self.confusion_label, 0, 0, 1, 1)


    def setImgLabel(self, transformerLabel):
        if self.img_label:
            self.img_label.deleteLater()
        self.img_label = transformerLabel(self.parent())
        self.img_label.setObjectName(u"image_label")
        self.img_label.Show_Status_Signal.connect(self.showStatusMessage)
        self.img_label.Show_Classes_Signal.connect(self.classes_view.show)
        self.show_img_gl.addWidget(self.img_label, 0, 0, 1, 1)
        self.show_img_gl.setContentsMargins(0,0,0,0)
        self.dataset.Tip_Signal.connect(self.img_label.addTip)
        self.img_label.Next_Image_Signal.connect(self.nextImageSlot)
        self.img_label.Last_Image_Signal.connect(self.lastImageSlot)
            
    def setPlot(self):
        self.loss_plot = PgPlotLossWidget(self.Show_loss_f, background=QColor(255, 255, 243, 0))
        self.show_loss_gl = QGridLayout(self.Show_loss_f)
        self.show_loss_gl.setObjectName(u"show_loss_gl")
        self.show_loss_gl.setContentsMargins(0,0,5,0)
        self.show_loss_gl.addWidget(self.loss_plot, 0, 0)


    def eventConnect(self):
        """优化信号连接，集中管理"""
        # 启动信号
        self.start_w.ui.Start_Signal.connect(self.openProject)
        self.start_w.ui.Close_Signal.connect(self.parent().close)
        
        # 配置变化信号
        self.cfgs_widget.Task_Change_Signal.connect(self.changeTaskSlot)

        # 混淆矩阵信号
        self.confusion_label.Select_signal.connect(self.ConfusionImagesSlot)

        #种类变化信号
        self.classes_view.classesChanged.connect(self.updateClassCbbSlot)
        self.Classes_lv.selectionModel().currentChanged.connect(self.classesChangedSlot)

        #训练信号
        self.run.Update_Loss_Signal.connect(self.loss_plot.plot)

        # 菜单栏信号
        self.menu_tool.New_Project_Signal.connect(self.start_w.ui.newProject)
        self.menu_tool.Open_Project_Signal.connect(self.start_w.ui.openProject)
        self.menu_tool.Open_Exp_Signal.connect(self.openExperiment)
        self.menu_tool.Save_Signal.connect(self.saveExperiment)
        self.menu_tool.Save_As_Signal.connect(self.saveAsExperiment)
        self.menu_tool.Add_No_Labels_Signal.connect(lambda files, train_val="no_label": self.dataset.addData(files, train_val))
        self.menu_tool.Load_Dataset_Signal.connect(self.dataset.load_dataset)
        
        # 筛选工具信号
        self.connect_sift_tool_signals()

        #训练信号
        self.Train_pb.clicked.connect(self.try_train)
    
    def try_train(self):
        argm = ArgsConfig(self.parent(), ["train"], "", "detect")
        argm.exec()
        
    def connect_sift_tool_signals(self):
        """集中管理筛选工具信号连接"""
        self.sift_tool.Update_Classes_Signal.connect(self.updateClassCbbSlot)
        self.sift_tool.Update_Tags_Signal.connect(self.updateTagsSlot)
        self.sift_tool.Update_Confusion_Signal.connect(self.updateConfusionCbbSlot)
        self.dataset.Update_Tags_Signal.connect(self.updateTagsSlot)

        self.sift_tool.lv_model.Update_Imglabel_Signal.connect(self.updateImageInfoSlot)
        self.sift_tool.lv_model.Reselect_Image_Signal.connect(self.selectImageSlot)
        self.sift_tool.lv_model.Update_Totalcount_Signal.connect(self.updateTotalCountSlot)

        self.Sift_images_lv.selectionModel().currentChanged.connect(self.selectImageSlot)

        self.Image_num_cbb.lineEdit().returnPressed.connect(self.imageNumPressedSlot)
        self.Image_num_cbb.currentIndexChanged.connect(self.imageNumPressedSlot)

        self.Image_num_cbb.installEventFilter(self)
        self.Select_class_cbb.installEventFilter(self)
        self.Select_dataset_cbb.installEventFilter(self)
        self.Select_date_cbb.installEventFilter(self)
        self.Select_ops_cbb.installEventFilter(self)

        
    def eventFilter(self, obj, event):
        sift_cbb = [self.Image_num_cbb, self.Select_class_cbb, self.Select_dataset_cbb, self.Select_date_cbb, self.Select_ops_cbb]
        if obj in sift_cbb and event.type() == QEvent.Type.Wheel:
            return True
        return super().eventFilter(obj, event)
        

    #region 训练
    def getModel(self, weight, task):
        if task == "rt-detr":
            model = Rtdetr(weight)
        else:
            model = Yolo(weight, task)
        
        return model
    
    def checkPtModel(self, weight):
        """检查模型是否pt模型"""
        if not Path(weight).suffix in (".pt", ".pth"):
            QMessageBox.information(self.parent(), "提示", "模型错误，请检查模型是否为pt模型")
            return False
        return True

    def startTrain(self):
        if self.Train_pb.text() == "训练":
            if Path(getExperimentPath()).parent.name == "expcache":
                QMessageBox.information(self.parent(), "提示", "检测到实验位于缓存区，请将实验保存至实验区再进行训练")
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
            self.Train_pb.setText("停止")
            self.Train_pb.setEnabled(False)
        else:
            LOGGER.stop = True
            self.Train_pb.setText("训练")
            self.Train_pb.setEnabled(False)


    def startVal(self):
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

    #endregion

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
        self.painter_tool.updateImgLabel(self.img_label)



    def ConfusionImagesSlot(self, key):
        """往scoll加载图像集"""
        self.Select_dataset_cbb.setCurrentText(key)

    def showStatusMessage(self, str):
        self.parent().statusBar().showMessage(str)

    def openProject(self, project):
        project = str(Path(project))
        APP_SETTINGS.updateProject(project)
        PROJ_SETTINGS.load(project)
        experiment = PROJ_SETTINGS["current_experiment"]   #实验名称
        exp_cache_p = f"{project}\\experiments\\expcache"
        experiments = [Path(f).name for f in glob.glob(f"{project}\\experiments\\**", recursive=False)]
        if "expcache" in experiments:
            experiments.remove("expcache")
        cache_experiments= ["expcache\\" + Path(f).name for f in glob.glob(f"{project}\\experiments\\expcache\\**")]
        if experiment not in experiments and experiment not in cache_experiments:  # current实验不存在， 新建默认实验
            if not experiments:  #不存在已保存实验
                experiment_path = increment_path(f"{exp_cache_p}\\untitled", mkdir=True)
                experiment = "expcache\\" +  Path(experiment_path).name
                EXPERIMENT_SETTINGS.load(experiment)
            else:  #存在其他实验
                experiment = experiments[0]
        
        no_label_path = Path(project) / "data" / "no_label"
        if not no_label_path.exists():
            no_label_path.mkdir(parents=True, exist_ok=True)
        
        self.sift_tool.init_project()
        self.classes_view.init_project()
        self.openExperiment(experiment)
        self.start_w.close()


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
                QMessageBox.information(self.parent(), "提示", f"实验任务{cfg['task']}与数据集{cfg["data"]}不兼容，已自动更改实验任务为{models[0]}")
                cfg["task"] = models[0]
                yaml_save(cfg_path, cfg)
        
        EXPERIMENT_SETTINGS.load(experiment)
        self.cfg_path = cfg_path
        self.cfgs_widget.updateTrees(self.cfg_path)
        self.changeTaskSlot(self.cfgs_widget.args["task"])
        self.parent().setTitle(str(experiment_path))
        self.run.updateConfusion()
        self.run.updateLoss()

    def updateClassCbbSlot(self, classes):
        try:
            self.Select_class_cbb.currentTextChanged.disconnect(self.sift_tool.siftImageSlot)
        except RuntimeError:
            # 如果信号未连接或已断开，忽略错误
            pass
        clsed = self.Select_class_cbb.currentText()
        classes = ["all"] + classes + ["ok"]
        self.Select_class_cbb.clear()
        self.Select_class_cbb.addItems(classes)
        self.Select_class_cbb.setCurrentText(clsed)
        # 修复：应该重新连接信号而不是再次尝试断开
        self.Select_class_cbb.currentTextChanged.connect(self.sift_tool.siftImageSlot)
    
    def updateConfusionCbbSlot(self, cls_names):
        try:
            self.Select_confusion_cbb.currentTextChanged.disconnect(self.sift_tool.siftImageSlot)
        except RuntimeError:
            # 如果信号未连接或已断开，忽略错误
            pass
        confusioned = self.Select_confusion_cbb.currentText()
        self.Select_confusion_cbb.clear()
        confusions = ["all"]
        cls_names = cls_names if self.dataset.use_classify else cls_names + ["null"]
        for c1 in cls_names:
            for c2 in cls_names:
                confusions.append(f"T:{c1}-P:{c2}")
        self.Select_confusion_cbb.addItems(confusions)
        self.Select_confusion_cbb.setCurrentText(confusioned)
        self.Select_confusion_cbb.currentTextChanged.connect(self.sift_tool.siftImageSlot)

    def updateTagsSlot(self, tags):
        try:
            self.Select_tags_cbb.currentTextChanged.disconnect(self.sift_tool.siftImageSlot)
        except RuntimeError:
            # 如果信号未连接或已断开，忽略错误
            pass
        taged = self.Select_tags_cbb.currentText()
        self.Select_tags_cbb.clear()
        self.Select_tags_cbb.addItems(tags)
        self.Select_tags_cbb.setCurrentText(taged)
        self.Select_tags_cbb.currentTextChanged.connect(self.sift_tool.siftImageSlot)


    def updateImageInfoSlot(self, img_info):
        self.img_label.update_img_info(img_info)
        self.painter_tool.setTrainVal(img_info["train_val"])


        

    def selectImageSlot(self):
        index = self.Sift_images_lv.currentIndex()
        if not index.isValid():
            if self.Sift_images_lv.model().rowCount() == 0:
                self.img_label.init()
                return
            index = self.Sift_images_lv.model().index(0,0)
            self.Sift_images_lv.scrollTo(index)
            self.Sift_images_lv.setCurrentIndex(index)
        if not index.isValid():
            self.img_label.init()
            return
        
        img_info  = index.data(Qt.ItemDataRole.UserRole)
        if not img_info:
            self.img_label.init()
            return
        self.img_label.clearTips()
        true_label, pred_label = self.dataset.getLabel(img_info["image_path"],
                                                                img_info["pred_label"],
                                                                img_info["width"], 
                                                                img_info["height"],
                                                                img_info["categories"])
        img_info["true_label_"] = true_label
        img_info["pred_label_"] = pred_label
        self.img_label.load_image(img_info["image_path"], img_info)
        self.Image_num_cbb.setCurrentText(str(index.row() + 1))
        self.painter_tool.setTrainVal(img_info["train_val"])
        if isinstance(self.img_label, SegmentTransformerLabel):
            self.painter_tool.pencil_set.ui.setMaxSize()

    def nextImageSlot(self):
        """
        处理下一张图像的逻辑
        """
        current_index = self.Sift_images_lv.currentIndex()
        model = self.Sift_images_lv.model()
        
        # 如果没有当前选中项且模型中有数据，则选择第一项
        if not current_index.isValid():
            if model.rowCount() > 0:
                current_index = model.index(0, 0)
                self.Sift_images_lv.setCurrentIndex(current_index)
                self.selectImageSlot()
            return
        
        # 计算下一个索引
        next_row = current_index.row() + 1
        if next_row < model.rowCount():
            next_index = model.index(next_row, 0)
            self.Sift_images_lv.setCurrentIndex(next_index)
            self.Sift_images_lv.scrollTo(next_index)
            self.selectImageSlot()

    def lastImageSlot(self):
        """
        处理上一张图像的逻辑
        """
        current_index = self.Sift_images_lv.currentIndex()
        model = self.Sift_images_lv.model()
        
        # 如果没有当前选中项且模型中有数据，则选择第一项
        if not current_index.isValid():
            if model.rowCount() > 0:
                current_index = model.index(0, 0)
                self.Sift_images_lv.setCurrentIndex(current_index)
                self.selectImageSlot()
            return
        
        # 计算上一个索引
        previous_row = current_index.row() - 1
        if previous_row >= 0:
            previous_index = model.index(previous_row, 0)
            self.Sift_images_lv.setCurrentIndex(previous_index)
            self.Sift_images_lv.scrollTo(previous_index)
            self.selectImageSlot()
    
    def classesChangedSlot(self, index:QModelIndex, indexed:QModelIndex):
        cls = index.row()
        self.img_label.setCls(cls)
    
    def imageNumPressedSlot(self):
        try:
            ind = int(self.Image_num_cbb.currentText())
            if ind > int(self.Image_total_l.text()):
                return
            index = self.Sift_images_lv.model().index(ind-1, 0)
            self.Sift_images_lv.scrollTo(index, QListView.ScrollHint.PositionAtCenter)
            QTimer.singleShot(100, lambda: self.Sift_images_lv.setCurrentIndex(index))
            if str(ind) not in [self.Image_num_cbb.itemText(i) for i in range(self.Image_num_cbb.count())]:
                self.Image_num_cbb.addItem(str(ind))
        except:
            pass
        
        
    
    def updateTotalCountSlot(self, total_count):
        self.Image_total_l.setText(str(total_count))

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
                QMessageBox.information(self.parent(), "提示", "实验已存在，请重新命名")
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
            QMessageBox.information(self.parent(), "提示", "保存失败，实验名称不能为空")
        return False

    def close(self):
        if self.Train_pb.text() == "停止":
            ans = QMessageBox.information(self.parent(), "提示", "实验正训练中，请确认是否退出", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if ans == QMessageBox.Yes:
                return True
            else:
                return False
        if getattr(self.cfgs_widget, "opt"):
            self.saveExperiment()
        if Path(getExperimentPath()).parent.name == "expcache":
            ans = QMessageBox.information(self.parent(), "提示", "实验未保存，请问是否保存实验", QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
            if ans == QMessageBox.Yes:
                if not self.saveAsExperiment(False, True):
                    return False
            elif ans == QMessageBox.Cancel:
                return False
            else:
                shutil.rmtree(getExperimentPath())
                return True

        




