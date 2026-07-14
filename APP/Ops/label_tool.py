import copy
import shutil
import time


from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *


import os
from pathlib import Path
import numpy as np

from ultralytics_old.data.utils import img2label_paths
from ultralytics_old.utils import threaded



from APP  import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Data.utils import readLabelFile
from APP.Data import format_im_files, getNoLabelPath
from APP.Data.datasets import Dataset
from APP.Label.base import QInstances
from APP.Utils import get_widget, debounce
from APP.Make.levelsaugmentM import LevelsAugment
from APP.Make.fastselectM import FastSelect
from APP.Make.pencilsetM import PencilSet
from APP.Make.message_dialogM import MessageDialog




class PainterTool(QObject):
    """绘制工具的设置"""
    def __init__(self, 
                 parent,
                 tool_show_pred_pb,
                 tool_show_true_pb,
                 tool_pred_to_true_pb,
                 tool_levels_augment_pb,
                 tool_train_rb,
                 tool_val_rb,
                 tool_no_label_rb,
                 tool_pen_pb,
                 tool_pencil_pb,
                 tool_fast_select_pb,
                 tool_paint_pb,
                 img_label,
                 dataset):
        """parent: LabelOps"""
        super().__init__(parent)
        self.show_pred_pb = tool_show_pred_pb
        self.show_ture_pb = tool_show_true_pb
        self.pred_to_true_pb = tool_pred_to_true_pb
        self.levels_augment_pb = tool_levels_augment_pb
        self.train_rb = tool_train_rb
        self.val_rb = tool_val_rb
        self.no_label_rb = tool_no_label_rb
        self.pen_pb = tool_pen_pb
        self.pencil_pb = tool_pencil_pb
        self.fast_select_pb = tool_fast_select_pb
        self.paint_pb = tool_paint_pb
        self.img_label = img_label
        self.dataset = dataset
        self.release_color = u"background-color: transparent;"
        self.press_color = u"background-color: rgba(128, 128, 128, 200);"
        self.levels_augment = LevelsAugment(parent)
        self.fast_select = FastSelect(parent)
        self.pencil_set = PencilSet(parent)
        self.pen_pb.setStyleSheet(self.press_color)
        self.eventConnect()
    def updateImgLabel(self, img_label):
        """更新Img Label绘图widget"""
        self.img_label = img_label
        self.img_label.Change_Label_Signal.connect(self.save)
        self.img_label.Show_Pred_Signal.connect(self.showPredClicked)
        self.img_label.Init_Signal.connect(self.initTool)
        self.setInitColor()
        self.initTool()
    def setInitColor(self):
        if self.img_label:
            self.show_pred_pb.setStyleSheet(self.press_color if self.img_label.show_pred else self.release_color)
            self.show_ture_pb.setStyleSheet(self.press_color if self.img_label.show_true else self.release_color)

    def eventConnect(self):
        self.show_pred_pb.clicked.connect(self.showPredClicked)
        self.show_ture_pb.clicked.connect(self.showTrueClicked)
        self.pred_to_true_pb.clicked.connect(self.predToTrueClicked)
        self.levels_augment_pb.clicked.connect(self.levelsAugmentClicked)
        self.fast_select_pb.clicked.connect(self.fastSelectClicked)
        self.pen_pb.clicked.connect(self.penClicked)
        self.pencil_pb.clicked.connect(self.pencilClicked)
        self.paint_pb.clicked.connect(self.paintClicked)

    def initTool(self):
        """初始化标注工具"""
        #取消标注
        self.img_label.paint = False
        self.paint_pb.setStyleSheet(self.release_color)
        #取消快速选择
        self.img_label.fast_select = False
        try:
            self.fast_select.close()
        except:
            pass

        #取消色阶增强显示
        self.img_label.levels_img = None
        try:
            self.levels_augment.close()
        except:
            pass

        #取消预测值显示
        self.img_label.show_pred = False
        self.show_pred_pb.setStyleSheet(self.release_color)
        

    @debounce(50)
    @threaded
    def save(self,img_info, label):
        """保存标签"""
        im_file = img_info["image_path"]
        cls = label.get("cls")
        if cls == -1:
            return

        if label:
            cls_name = label["names"][cls] if self.img_label.task == "classify" else ""
            if img_info["train_val"] == "no_label":  #未标注图像 默认添加到训练集
                im_file = self.dataset.changeData([img_info], "train", cls_name, False)[0]
            if self.img_label.task != "classify":
                instance = copy.deepcopy(label.get("instances"))
                if label.get("instances") and len(label["instances"]):
                    good = label["instances"].remove_zero_area_boxes()
                    try:
                        clss = np.array(label["cls"], dtype=np.int32)
                        label["cls"] = clss[good].tolist() if good.size > 0 else []
                    except (TypeError, ValueError) as e:
                        self.img_label.addTip(f"Error processing cls array: {e}")
                        label["cls"] = []
                cls = label.get("cls")
                label_file = img2label_paths([im_file])[0]
                try:
                    instance.save(label_file, cls, img_info["width"], img_info["height"])
                except IOError as e:
                    self.img_label.addTip(f"Error saving label file: {e}")
            else:
                img_info["categories"] = cls_name
                im_file = self.dataset.changeData([img_info], img_info["train_val"], cls_name, False)[0]

    

    def paintClicked(self):
        if not self.img_label or not self.img_label.label:
            return
        if not len(self.img_label.label["names"]):
            MessageDialog.information(self.parent(), "提示", "当前种类数量为0，请添加任意种类后再进行标注")
            return
        if EXPERIMENT_SETTINGS["task"] != PROJ_SETTINGS["init_task"]:
            MessageDialog.information(self.parent(), "提示", f"当前实验任务{EXPERIMENT_SETTINGS["task"]}与项目任务{PROJ_SETTINGS["init_task"]}不符，无法进行标注")
            return
        if not self.img_label.paint:
            self.img_label.paint = True
            self.paint_pb.setStyleSheet(self.press_color)
        else:
            self.img_label.paint = False
            self.paint_pb.setStyleSheet(self.release_color)


    def showPredClicked(self):
        if self.img_label:
            if self.img_label.show_pred:
                self.img_label.show_pred = False
            else:
                self.img_label.show_pred = True
            self.show_pred_pb.setStyleSheet(self.press_color if self.img_label.show_pred else self.release_color)
            self.img_label.update()

    def showTrueClicked(self):
        if self.img_label:
            if self.img_label.show_true:
                self.img_label.show_true = False
            else:
                self.img_label.show_true = True
            self.show_ture_pb.setStyleSheet(self.press_color if self.img_label.show_true else self.release_color)
            self.img_label.update()
    
    def predToTrueClicked(self):
        pred = self.img_label.pred_label
        if pred:
            ori_shape = self.img_label.img.shape[:2]
            pred["ori_shape"] = ori_shape
            self.img_label.load_image(self.img_label.im_file, copy.deepcopy(pred))
            self.img_label.pred_label = None
            self.img_label.update()
            self.img_label.Change_Label_Signal.emit()

    def levelsAugmentClicked(self):
        if self.img_label.im_file:
            self.levels_augment.ui.setImgLabel(self.img_label)
            self.levels_augment.show()

    def fastSelectClicked(self):
        if not self.img_label:    #没有打开图像
            MessageDialog.information(self.parent(), "提示", "不存在图像")
            return
        if self.img_label.task not in ("segment", "detect"):
            MessageDialog.information(self.parent(), "提示", f"{self.img_label.task}不支持快速选择")
            return
        if self.img_label.im_file:
            if self.img_label.painting:
                self.img_label.cancelPaint()
            self.fast_select.ui.setImgLabel(self.img_label)
            self.fast_select.show()

    def pencilClicked(self):
        if not self.img_label:    #没有打开图像
            return
        if self.img_label.task != "segment":
            return
        if not  self.img_label.use_pencil:
            self.img_label.use_pencil = True
            self.img_label.use_pen = False
            self.img_label.openPencil()
            self.pencil_pb.setStyleSheet(self.press_color)
            self.pen_pb.setStyleSheet(self.release_color)
        self.pencil_set.ui.setImageLabel(self.img_label)
        self.pencil_set.show()

    def penClicked(self):
        if not  self.img_label.use_pen:
            self.img_label.use_pencil = False
            self.img_label.use_pen = True
            self.img_label.openPen()
            self.pencil_pb.setStyleSheet(self.release_color)
            self.pen_pb.setStyleSheet(self.press_color)
        self.pencil_set.close()

    def setTrainVal(self, dataset=""):
        if dataset == "":
            if self.img_label.label is None:
                dataset = "no_label"
            else:
                dataset = self.img_label.img_info["train_val"]
        train = dataset == "train"
        val = dataset == "val"
        no_label = dataset == "no_label"
        self.train_rb.setChecked(train)
        self.val_rb.setChecked(val)
        self.no_label_rb.setChecked(no_label)