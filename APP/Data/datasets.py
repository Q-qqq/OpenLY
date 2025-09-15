from copy import deepcopy
import copy
import glob
from itertools import repeat
import math
import os
from pathlib import Path
from multiprocessing.pool import ThreadPool
import shutil
import time
from PIL import Image, ImageOps
import cv2
import numpy as np
import threading
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *


from APP.Utils.logger import APPLogger
from ultralytics.data.utils import FORMATS_HELP_MSG, cv2_readimg, exif_size,  img2label_paths,IMG_FORMATS,verify_image_label, check_det_dataset, check_cls_dataset
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import PROGRESS_BAR,  yaml_save, yaml_load,NUM_THREADS


from APP import APP_ROOT, PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Label.base import QInstances
from APP.Data import format_im_files
from APP.Data.utils import get_im_files, readLabelFile, writeLabelFile, get_label_txt, split_label_txt,verify_pred_label, check_dataset
from APP.Data.data_db import ImageDataDB
from APP.Make.message_dialogM import MessageDialog
from APP.Make.input_dialogM import InputDialog


DEFAULT_IMAGE = APP_ROOT / "resources" / "images" / "default.png"



class Dataset(QObject):
    Add_Images_Signal = Signal(list)   #图像添加信号 list(img_info)
    Update_Images_Signal = Signal(list, list, bool)   #图像信息更新信号 old_im_files, new_img_infos , reselecrt
    Delete_Images_Signal = Signal(list)  #数据集图像删除信号  old_im_file
    Tip_Signal = Signal(str)  #显示提示信息信号
    Update_Tags_Signal = Signal(list)  #更新标签信号 list(str)


    

    def __init__(self):
        super().__init__()
        self.image_data_db = ImageDataDB()
        self.task = ""
        self.use_classify = False
        self.use_detect = False
        self.use_segments = False
        self.use_keypoints = False
        self.use_obb = False
        self.root = ""
        self.lock = threading.Lock()  # 修正：实例化Lock
    
    def init_project(self,project_path, dataset, proj_task):
        check_dataset(dataset, proj_task)
        self.root = dataset
        self.image_data_db.set_db_path(Path(project_path) / "data" / "data.db")
        
        
    
    def changeTask(self, task):
        self.task = task
        self.use_detect = task in ["detect", "v5detect"]
        self.use_segments = task in ["segment", "v5segment"] 
        self.use_keypoints = task == "pose"
        self.use_obb = task == "obb"
        self.use_classify = task == "classify"
        check_dataset(self.root, task)


    def img_infos(self):
        """获取图像信息列表"""
        img_infos = self.image_data_db.queryImages()
        if len(img_infos) == 0:
            return []
        return img_infos


    def verify_image(self, im_file):
        """Verify one image."""
        try:
            im = Image.open(im_file)
            im.verify()  # PIL verify
            shape = exif_size(im)  # image size
            shape = (shape[1], shape[0])  # hw
            assert (shape[0] > 9) & (shape[1] > 9), f"image size {shape} <10 pixels"
            assert im.format.lower() in IMG_FORMATS, f"Invalid image format {im.format}. {FORMATS_HELP_MSG}"
            if im.format.lower() in {"jpg", "jpeg"}:
                with open(im_file, "rb") as f:
                    f.seek(-2, 2)
                    if f.read() != b"\xff\xd9":  # corrupt JPEG
                        ImageOps.exif_transpose(Image.open(im_file)).save(im_file, "JPEG", subsampling=0, quality=100)
                        self.Tip_Signal.emit(f"WARNING ⚠️ {im_file}: corrupt JPEG restored and saved")
        except Exception as e:
            self.Tip_Signal.emit(f"WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}")
            return False
        return True
    
    def load_image(self, im_file):
        img = cv2_readimg(im_file)
        h,w  = img.shape[:2]
        return img, (h, w)
    
    def get_thumbnail_path(self, im_file):
        thumbnail_path = Path(PROJ_SETTINGS["name"]) / "data" / "thumbnails"
        thumbnail_path.mkdir(parents=True, exist_ok=True)  # 确保缩略图目录存在
        thumbnail_path = thumbnail_path / ("thumb_" +Path(im_file).stem + ".png")
        return thumbnail_path
        
    def get_categories(self, label):
        """
        获取标签文件中的类别信息。

        参数:
            label (str or list): 标签数据或标签文件路径。

        返回:
            str: 以逗号分隔的类别名称字符串，如果没有类别则返回空字符串。
        """
        # 处理非分类模式下的标签数据
        if not self.use_classify:
            if isinstance(label, str):
                label_file = img2label_paths([label])[0]
                if not Path(label_file).exists():
                    return ""
                lb = readLabelFile(label_file)
            else:
                lb = label
            # 提取类别索引并转换为类别名称
            cls = [l[0] for l in lb]
            names = self.classes
            return ",".join([names[int(c)] for c in np.unique(cls).reshape(-1).tolist()]) + "," if len(cls) else ""
        else:  # 分类模式下的处理
            cls_name = Path(label).parent.name
            return cls_name +"," if cls_name != "no_label" else ""  # 修正变量名
    
    def get_img_info(self, im_file):
        filename = Path(im_file).name
        old_info = self.image_data_db.queryImages(conditions=f"WHERE filename='{filename}'")
        old_info = old_info[0] if len(old_info) else None
        if old_info:
            old_info.update({"image_path": im_file})
            return old_info
        else:
            thumbnail_path, h, w = self.save_thumbnail(im_file)
            img_info = {
                        "image_path": str(Path(im_file)),
                        "thumbnail_path": str(thumbnail_path),
                        "filename": Path(im_file).name,
                        "width": w,
                        "height": h,
                        "last_modified": os.path.getmtime(im_file),
                        "categories": self.get_categories(im_file),
                        "train_val": "no_label",  # train or val
                        "added_date": time.time(),
                        "tags": "",
                        "pred_label": "",
                        # 移除单个 confusion_matrix 字段，因为现在使用多个实验对应的混淆矩阵列
                    }
            return img_info
    
    @property
    def data(self):
        with self.lock:
            if not self.use_classify:
                data = yaml_load(self.root)
                data["path"] = Path(data["path"])
                if not data["path"].is_absolute():
                    data["path"] = (Path(self.root).parent / data["path"]).resolve()  # make path absolute
                return data
            else:
                names =[x.name for x in (Path(self.root) / "train").iterdir() if x.is_dir()]  #种类名称 训练集目录下文件夹名称
                names = sorted(names)
                return {
                    "path": Path(self.root),
                    "names": names,
                    "nc": len(names),
                }
    @property
    def classes(self):
        return self.data["names"]

    def save_data(self, data):
        """保存数据集信息到yaml文件"""
        if not self.use_classify:
            data["path"] = "./"
            yaml_save(self.root, data)

    def save_thumbnail(self, im_file):
        thumbnail_path = self.get_thumbnail_path(im_file)
        img, (h, w) = self.load_image(im_file)
        if not thumbnail_path.exists():
            s = min(200 / h, 200 / w)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(thumbnail_path, img)
        return thumbnail_path, h, w

    @property
    def train_path(self):
        if self.use_classify:
            train_path = self.data["path"] / "train"
        else:
            train_path = self.data["path"] / "train" / "images"
        if not train_path.exists():
            train_path.mkdir(parents=True, exist_ok=True)
        return train_path

    @property
    def val_path(self):
        dataset = self.data["path"]
        val_set = (
        dataset / "val" if (dataset / "val").exists() else
        dataset / "validation" if (dataset / "validation").exists() else
            None
        )  # 验证集路径
        test_set = dataset / "test" if (dataset / "test").exists() else None  # 测试集路径
        val_set= val_set or test_set

        if not val_set:
            val_set = dataset / "val"
            val_set.mkdir(parents=True, exist_ok=True)
        if self.use_classify:
            val_path = val_set
        else:
            val_path = val_set / "images"
        if not val_path.exists():
            val_path.mkdir(parents=True, exist_ok=True)
        return val_path
    
    @property
    def no_label_path(self):
        p = Path(PROJ_SETTINGS["name"]) / "data" / "no_label"
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
        return p
    
    @property
    def imgs_path(self, train_val="train"):
            return self.data["path"] / self.data[train_val]
    def read_label(self, im_file):
        label_file = img2label_paths([im_file])[0]
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        im_file_, lb, shape, segments, keypoint, nm, nf, ne, nc, msg = verify_image_label((im_file, label_file, "", self.use_keypoints, len(self.classes), nkpt, ndim))

        label = {
                    "im_file": im_file,
                    "ori_shape": shape,
                    "cls": lb[:, 0:1] if lb is not None else np.array([], np.float32),  # n, 1
                    "bboxes": lb[:, 1:] if lb is not None else None,  # n, 4
                    "segments": segments,
                    "keypoints": keypoint,
                    "normalized": True,
                    "bbox_format": "xywh",
                    }
        if msg:
            self.Tip_Signal.emit(msg)
        label["msg"] = msg  # warnings
        return label
    
    def parse_pred_label(self, im_file, pred_label):
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        lb, segments, keypoint, msg = verify_pred_label(im_file, pred_label,len(self.classes), self.use_keypoints, nkpt, ndim, "pred_label:")
        pred_label = {
            "im_file": im_file,
            "conf": lb[:,0:1] if lb is not None else None,
            "cls": lb[:, 1:2] if lb is not None else np.array([], np.float32),  # n, 1
            "bboxes": lb[:, 2:] if lb is not None else None,  # n, 4
            "segments":segments,
            "keypoint": keypoint,
            "normalized": True,
            "bbox_format": "xywh",
            "msg": msg
        }
        if msg:
            self.Tip_Signal.emit(msg)
        return pred_label
    
    def create_instances(self, label):
        bboxes = label.pop("bboxes")
        segments = label.pop("segments", None)
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format")
        normalized = label.pop("normalized")
        if segments is not None and len(segments) == 0:
            segments = None
        if bboxes is None and segments is None and keypoints is None:
            normalized = False
            if self.use_detect:
                bboxes=np.array([], dtype=np.float32)
                bbox_format = "xywh"
            elif self.use_segments or self.use_obb:
                segments=[]
            elif self.use_keypoints:
                keypoints=np.array([], dtype=np.float32),
            else:
                return None
        return QInstances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)

    def getLabel(self, im_file, pred_lb, width, height, category):
        """获取图像对应的标签"""
        true_label = {}
        if not self.use_classify:
            true_label = self.read_label(im_file)
            #assert true_label["ori_shape"][0] == height and true_label["ori_shape"][1] == width, f"图像{im_file}的尺寸与数据库存储尺寸不符"
            true_label["instances"] = self.create_instances(true_label)
        true_label["names"] = check_class_names(self.classes)
        true_label["cls"] = true_label["cls"].reshape(-1).tolist() if not self.use_classify else self.classes.index(category)
        true_label["ori_shape"] = (height, width)
        
        pred_label = None
        if pred_lb:
            if not self.use_classify:
                pred_label = self.parse_pred_label(im_file, pred_lb)
                pred_label["instances"] = self.create_instances(pred_label)
            else:
                pred_label = copy.deepcopy(true_label)
                conf, cls = pred_lb.split(",")
                pred_label["cls"] = cls
                pred_label["conf"] = conf

        return true_label, pred_label
    
    def update_imgs_path_txt(self, train_val):
        parent_p = Path(self.root).parent
        txt_p = parent_p / f"{train_val}.txt"
        if train_val == "train":
            imgs_p = self.train_path
        elif train_val == "val":
            imgs_p = self.val_path
        im_files = glob.glob(str(imgs_p / "**"), recursive=True)

        im_files = ["." + f.replace(str(parent_p), "").replace("\\", "/") for f in im_files if Path(f).suffix.replace(".", "") in IMG_FORMATS]
        with open(txt_p, "w") as f:
            f.writelines(im_file + "\n" for im_file in im_files)

    def split_dataset(self, dataset):
        try:
            if not self.use_classify:
                dataset = glob.glob(str(Path(dataset) / "**" / "*.yaml"), recursive=True)
                if len(dataset) > 1:
                    QMessageBox.information(None, "提示", "数据集无效, yaml参数文件超过1个")
                    return None, None
                elif len(dataset) == 0:
                    QMessageBox.information(None, "提示", "数据集无效, 不存在yaml参数文件")
                    return None, None
                dataset = dataset[0]
                data = check_det_dataset(dataset)
            else:
                data = check_cls_dataset(dataset)
            current_names = self.classes
            load_names = data["names"]
            assert len(load_names) <= len(current_names), f"加载数据集种类数量{len(load_names)}需小于或等于现有数据集种类数量{len(current_names)}"
            assert np.array([current_names[c]== load_names[c] for c in load_names]).all(), "加载数据集种类名称需与现有数据集种类名称一一对应"
            train_files = get_im_files(data["train"])
            val_files = get_im_files(data["val"])
            return train_files, val_files
        except Exception as e:
            QMessageBox.information(None, "提示", str(e))
            return None, None

    def get_img_files(self, img_path):
        """
        Read image files from the specified path.

        Args:
            img_path (str | List[str]): Path or list of paths to image directories or files.

        Returns:
            (List[str]): List of image file paths.

        Raises:
            FileNotFoundError: If no images are found or the path doesn't exist.
        """
        try:
            f = []  # image files
            for p in img_path if isinstance(img_path, list) else [img_path]:
                p = Path(p)  # os-agnostic
                if p.is_dir():  # dir
                    f += glob.glob(str(p / "**" / "*.*"), recursive=True)
                    # F = list(p.rglob('*.*'))  # pathlib
                elif p.is_file():  # file
                    with open(p, encoding="utf-8") as t:
                        t = t.read().strip().splitlines()
                        parent = str(p.parent) + os.sep
                        f += [x.replace("./", parent) if x.startswith("./") else x for x in t]  # local to global path
                        # F += [p.parent / x.lstrip(os.sep) for x in t]  # local to global path (pathlib)
                else:
                    raise FileNotFoundError(f"{p} does not exist")
            im_files = sorted(x.replace("/", os.sep) for x in f if x.split(".")[-1].lower() in IMG_FORMATS)
            # self.img_files = sorted([x for x in f if x.suffix[1:].lower() in IMG_FORMATS])  # pathlib
        except Exception as e:
            raise FileNotFoundError(f"Error loading data from {img_path}\n") from e
        return im_files
        
    def get_data_path(self, train_val):
        if train_val == "train":
            data_path = self.train_path
        elif train_val == "val":
            data_path = self.val_path
        elif train_val == "no_label":
            data_path = self.no_label_path
        else:
            QMessageBox.information(None, "提示", f"参数错误，不存在{train_val}， 应为train\val\no_label")
            return ""
        if not Path(data_path).exists():
            Path(data_path).mkdir(parents=True, exist_ok=True)
        return data_path
    
    def load_dataset(self, data):
        """加载已标注yolo数据集"""
        train, val = self.split_dataset(data)
        if train:
            self.addData(train, "train")
        if val:
            self.addData(val, "val")
    
    def _add_data(self, args):
        im_file, data_path, train_val = args
        #image
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.copy(im_file, data_path)

        #label
        if not self.use_classify and train_val != "no_label":
            label_file = img2label_paths([im_file])[0]  #获取标签文件路径
            new_label_file = img2label_paths([new_im_file])[0]
            if Path(label_file).exists():
                if not Path(new_label_file).parent.exists(): 
                    Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(label_file, Path(new_label_file).parent)  #复制标签至数据集路径
            else:
                if not Path(new_label_file).parent.exists():
                    Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
                with open(new_label_file, "w") as f:  #新建空白txt
                    pass
        img_info = self.get_img_info(new_im_file)
        img_info["train_val"] = train_val
        return img_info
    
    def addData(self, im_files, train_val="no_label"):
        """添加数据"""
        data_path = self.get_data_path(train_val)
        
        im_files = format_im_files(im_files)
        PROGRESS_BAR.start(f"检查文件: {train_val}", "Start...", [0, 0], True)
        
        exist_files = []
        error_files = []
        new_im_files = []
        data_paths = []
        for i, im_file in enumerate(im_files):
            if Path(im_file).exists():
                filename = Path(im_file).name
                img_infos = self.image_data_db.queryImages(f"WHERE filename='{filename}'")
                if len(img_infos) == 0:
                    new_im_files.append(im_file)
                    if self.use_classify and train_val != "no_label":
                        cls_name = Path(im_file).parent.name
                        data_paths.append(data_path / cls_name)
                    else:
                        data_paths.append(data_path)
                else:
                    exist_files.append(im_file)
            else:
                error_files.append(im_file)
        log = APPLogger("add_data.log")
        if exist_files:
            log.log_error("数据集内已存在样本：\n" + "\n".join(exist_files))
        if error_files:
            log.log_error("路径不存在样本：\n" + "\n".join(error_files))
        button = MessageDialog.information(self.parent(), 
                                f"新增{train_val}数据集", 
                                f"可添加{train_val}文件数量：{len(new_im_files)}\n" + \
                                f"识别到同名文件数量：{len(exist_files)}\n" * (len(exist_files) != 0) + \
                                f"识别到不存在的文件数量：{len(error_files)}\n" * (len(error_files) != 0) + \
                                f"是否确认添加？" * (len(new_im_files) != 0),
                                QDialogButtonBox.StandardButton.Yes, QDialogButtonBox.StandardButton.No)
        if button == QDialogButtonBox.StandardButton.No or not new_im_files:
            PROGRESS_BAR.close()
            return
        
        PROGRESS_BAR.start(f"加载图像：{train_val}", "Start...", [0, len(new_im_files)], True)
        img_infos = []
        
            
        if not Path(data_path).exists():
            Path(data_path).mkdir(parents=True, exist_ok=True)

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.imap(
                func = self._add_data,
                iterable=zip(
                    new_im_files,
                    data_paths,
                    repeat(train_val)
                )
            )
            for i, (img_info, im_file) in enumerate(zip(result, new_im_files)):
                img_infos.append(img_info)
                self.image_data_db.addImage(**img_info)
                PROGRESS_BAR.setValue(i+1, f"{im_file} \n-> {img_info["image_path"]}")
                if PROGRESS_BAR.isStop():
                    break
        if train_val != "no_label" and not self.use_classify:
            self.update_imgs_path_txt(train_val)

        self.Add_Images_Signal.emit(img_infos)
        PROGRESS_BAR.close()

    def _change_data(self, args):
        img_info, data_path, train_val = args
        if img_info["train_val"] == train_val:
                return img_info
        im_file = img_info["image_path"]
        #image
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.move(im_file, data_path)
        img_info["image_path"] = new_im_file

        #真实label
        if not self.use_classify:
            label_file = img2label_paths([im_file])[0]  #获取标签文件路径
            if train_val != "no_label":
                new_label_file = img2label_paths([new_im_file])[0]
                if Path(label_file).exists():
                    if not Path(new_label_file).parent.exists():
                        Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(label_file, Path(new_label_file).parent)  #已存在，移动标签至数据集路径
                else:
                    if not Path(new_label_file).parent.exists():
                        Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
                    with open(new_label_file, "w") as f:  #新建空白txt
                        pass
            else:
                if Path(label_file).exists():
                    os.remove(label_file)
        
        img_info["categories"] = self.get_categories(new_im_file)
        img_info["train_val"] = train_val
        img_info.pop("id")
        return img_info

    def changeData(self, img_infos, train_val, cls_name="", reselect=True):
        """修改数据，比如将训练集数据转移到验证集、未标注集等"""
        if not self.use_classify or train_val == "no_label":
            assert cls_name == "", "changeData错误输入参数，种类名称只能在种类任务且标注样本输入"
        PROGRESS_BAR.start(f"To {train_val}", "Start...", [0, len(img_infos)], True)
        data_path = self.get_data_path(train_val) / cls_name
        
        old_im_files = []
        new_img_infos = []
        new_im_files = []

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.imap(
                func = self._change_data,
                iterable=zip(
                    copy.deepcopy(img_infos),
                    repeat(data_path),
                    repeat(train_val),
                )
            )
            for i, (img_info, old_img_info) in enumerate(zip(result, img_infos)):
                old_im_file = old_img_info["image_path"]
                self.image_data_db.changeImage(det_image_path=old_im_file, **img_info)
                old_im_files.append(old_im_file)
                new_img_infos.append(img_info)
                new_im_files.append(img_info["image_path"])
                PROGRESS_BAR.setValue(i+1, f"{old_im_file} \n-> {img_info["image_path"]}")
                if PROGRESS_BAR.isStop():
                    break
        PROGRESS_BAR.close()
        self.update_imgs_path_txt("train")
        self.update_imgs_path_txt("val")
        self.Update_Images_Signal.emit(old_im_files, new_img_infos, reselect)
        return new_im_files

    def deleteData(self,im_files):
        """删除指定图像文件的数据集信息
        Args:
            im_files(str| list)： 图像文件路径
            no_label_path(str|Path): 未标注图像的存储路径.如果为空，将彻底删除数据集"""
        req = MessageDialog.warning(
            self.parent(), 
            "警告",
            f"总计{len(im_files)}个样本将被删除，无法恢复，请确认", 
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        if req != QDialogButtonBox.StandardButton.Ok:
            return
        im_files = format_im_files(im_files)
        self.Delete_Images_Signal.emit(im_files)  #发出删除信号

    def _delete_data(self, im_files):
        im_files = format_im_files(im_files)
        for i, im_file in enumerate(im_files):
            #image
            if Path(im_file).exists():
                os.remove(im_file)  # 彻底删除
            
            # label
            if not self.use_classify:
                label_file = img2label_paths([im_file])[0]
                if Path(label_file).exists():
                    os.remove(label_file)  # 标签删除

            #缩略图删除
            thumbail_path = self.get_thumbnail_path(im_file)
            if thumbail_path.exists():
                os.remove(thumbail_path)

            #数据库删除
            self.image_data_db.deleteImage(im_file)



    def deleteClass(self, cls):
        """删除某个种类
        Args:
            cls(int):将删除的种类的索引
            no_label_path(str):被删除的种类图像将移动至未标注路径内"""
        old_data = self.data
        cls_name = self.classes[cls]
        PROGRESS_BAR.start("删除种类", "开始", [0, 2], False)
        PROGRESS_BAR.setValue(0, f"正在删除种类{cls_name}...")
        data = self.data
        
        if not self.use_classify:                 #修改真实标签
            img_infos = self.image_data_db.queryImages("WHERE train_val='train' OR train_val='val'")
            im_files = [img_info["image_path"] for img_info in img_infos]
            label_files = img2label_paths(im_files)
            with ThreadPool(NUM_THREADS) as pool:
                results = pool.imap(
                    func=readLabelFile,
                    iterable=label_files
                )
                for im_file, label_file, lb in zip(im_files, label_files, results):
                    new_lb = []
                    change = False
                    for b in lb:
                        if b[0] != cls:
                            if b[0] > cls:
                                b[0] -= 1
                                change = True
                            new_lb.append(b)
                    if len(new_lb) != len(lb) or change:
                        writeLabelFile(label_file, new_lb)
            data["names"].pop(cls)
            data["nc"] = len(data["names"])
            self.save_data(data)
            
        PROGRESS_BAR.setValue(1, f"正在修改数据库种类{cls_name}...")
        img_infos = self.image_data_db.queryImages(f"WHERE categories LIKE '%{cls_name},%'")
        old_im_files = [str(Path(img_info["image_path"])) for img_info in img_infos]
        for img_info in img_infos:
            img_info["categories"] = img_info["categories"].replace(cls_name+",", "")
            self.image_data_db.changeImage(det_image_path=img_info["image_path"], **img_info)
            if self.use_classify:   #分类
                shutil.move(img_info["image_path"], self.no_label_path)  #将图像移动到未标注路径
                img_info["train_val"] = "no_label"
        
        if self.use_classify:
            os.rmdir(Path(self.train_path) / cls_name)
            os.rmdir(Path(self.val_path) / cls_name)
        else:   #修改预测标签
            for c in range(cls, len(old_data["names"])):
                if c >= cls:
                    img_infos_det = self.image_data_db.queryImages(f"WHERE pred_label LIKE '%{c},%'")
                    for img_info in img_infos_det:
                        lb = split_label_txt(img_info["pred_label"])
                        new_lb = []
                        for l in lb:
                            cls = l[0].astype(np.int32)
                            if cls == c:
                                continue
                            elif cls > c:
                                l[0] -= 1
                            new_lb.append(l)
                        if len(new_lb) == len(lb):
                            continue

                        img_info["pred_label"] = get_label_txt(new_lb)
                        if img_info["image_path"] not in old_im_files:
                            img_infos.append(img_info)
                            old_im_files.append(img_info["image_path"])
                        self.image_data_db.changeImage(det_image_path=img_info["image_path"], **img_info)
        self.Update_Images_Signal.emit(old_im_files, img_infos, True)
        PROGRESS_BAR.setValue(2, f"删除种类{cls_name}完成")
        PROGRESS_BAR.close()

    def addClass(self, cls_name):
        """添加种类
        Args:
            cls_name(str):新添加的种类名称"""
        data = self.data
        data["names"].append(cls_name)
        self.data["nc"] = len(data["names"])
        self.save_data(data)
        if self.use_classify:
            (self.train_path / cls_name).mkdir(parents=True, exist_ok=True)
        self.Update_Images_Signal.emit([], [], True)

    def renameClass(self, cls, cls_name):
        """重命名种类名称，将重命名数据集对应种类文件夹名称
        Args:
            cls(int):种类索引
            cls_name(str):重命名的种类名称"""
        if not self.use_classify:
            data = self.data
            old_name = data["names"][cls]
            data["names"][cls] = cls_name
            self.save_data(data)
        else:
            os.rename(self.train_path / old_name, self.train_path / cls_name)
            os.rename(self.val_path / old_name, self.val_path / cls_name)

        # 更新图像的categories字段
        img_infos = self.image_data_db.queryImages(f"WHERE categories LIKE '%{old_name},%'")
        old_im_files = []
        for img_info in img_infos:
            old_im_files.append(img_info["image_path"])
            img_info["categories"] = img_info["categories"].replace(old_name, cls_name)
            self.image_data_db.changeImage(det_image_path=img_info["image_path"], **img_info)
        self.Update_Images_Signal.emit(old_im_files, img_infos, True)

        #更新图像的混淆矩阵字段
        experiments = [Path(f).name for f in glob.glob(os.path.join(PROJ_SETTINGS["name"], "experiments", "**"), recursive=False)]
        if "expcache" in experiments:
            experiments.remove("expcache")
        for experiment in experiments:
            img_infos = self.image_data_db.queryImages(f"WHERE confusion_matrix_{experiment} LIKE '%:{old_name}%'")
            for img_info in img_infos:
                img_info[f"confusion_matrix_{experiment}"] = img_info[f"confusion_matrix_{experiment}"].replace(f":{old_name}", f":{cls_name}")
                self.image_data_db.changeImage(det_image_path=img_info["image_path"], **img_info)

    def changeClass(self, cls, clsed):
        """修改图像的类别索引
        Args:
            cls(int): 原始类别索引
            clsed(int): 目标类别索引
        """
        if not self.use_classify:
            data = self.data
            names = data["names"]
            cls_name = names.pop(cls)
            names.insert(clsed, cls_name)
            data["names"] = names
            self.save_data(data)

            img_infos = self.image_data_db.queryImages("WHERE train_val='train' OR train_val='val'")
            im_files = [str(Path(img_info["image_path"])) for img_info in img_infos]
            label_files = img2label_paths(im_files)
            change_im_files = []
            with ThreadPool(NUM_THREADS) as pool:
                results = pool.imap(
                    func=readLabelFile,
                    iterable=label_files
                )
                for im_file, label_file, lb in zip(im_files, label_files, results):
                    new_lb = []
                    change = False
                    for b in lb:
                        if b[0] == cls:
                            b[0] = clsed
                            change = True
                        elif cls < clsed and b[0] >= cls and b[0] <= clsed:
                            b[0] -= 1
                            change = True
                        elif cls > clsed and b[0] >= clsed and b[0] <= cls:
                            b[0] += 1
                            change = True
                        new_lb.append(b)
                    if change:
                        writeLabelFile(label_file, new_lb)
                        change_im_files.append(im_file)
                
                    

            
            # 更新预测标签
            names = self.classes
            for c in range(min(cls, clsed), max(cls, clsed)+1):
                img_infos = self.image_data_db.queryImages(f"WHERE pred_categories LIKE '%{names[c]},%'")
                im_files = [img_info["image_path"] for img_info in img_infos]
                for img_info in img_infos:
                    lb = split_label_txt(img_info["pred_label"])
                    new_lb = []
                    for l in lb:
                        classes = l[0].astype(np.int32)
                        if classes == cls:
                            classes = clsed
                        elif cls < clsed and classes >= cls and classes <= clsed:
                            classes -= 1
                        elif cls > clsed and classes >= clsed and classes <= cls:
                            classes += 1
                        l[0] = classes
                        new_lb.append(l)
                    img_info["pred_label"] = get_label_txt(new_lb)
                    img_info.pop("id")
                    self.image_data_db.changeImage(det_image_path=img_info["image_path"], **img_info)
            # 发出更新信号
            self.Update_Images_Signal.emit(im_files, img_infos, True)
        

    def insertClass(self, index, cls_name):
        if not self.use_classify:
            PROGRESS_BAR.start("插入种类", "开始", [0, 2], False)
            PROGRESS_BAR.setValue(0, f"正在插入种类{index}：{cls_name}...")
            data = self.data
            data["names"].insert(index, cls_name)
            data["nc"] = len(data["names"])
            self.save_data(data)
 
            img_infos = self.image_data_db.queryImages("WHERE train_val='train' OR train_val='val'")
            im_files = [str(Path(img_info["image_path"])) for img_info in img_infos]
            label_files = img2label_paths(im_files)
            with ThreadPool(NUM_THREADS) as pool:
                results = pool.imap(
                    func=readLabelFile,
                    iterable=label_files
                )
                for im_file, label_file, lb in zip(im_files, label_files, results):
                    new_lb = []
                    change = False
                    for b in lb:
                        if b[0] >= index:
                            b[0] += 1
                            change = True
                        new_lb.append(b)
                    if change:
                        writeLabelFile(label_file, new_lb)
            PROGRESS_BAR.setValue(1, f"正在修改数据库种类...")

            img_infos = []
            im_files = []
            for c in range(index, data["nc"]-1):
                img_infos_cls = self.image_data_db.queryImages(f"WHERE pred_label LIKE '%{c},%'")
                img_infos.extend(img_infos_cls)
                im_files.extend([img_info["image_path"] for img_info in img_infos])
                for img_info in img_infos_cls:
                    lb = split_label_txt(img_info["pred_label"])
                    new_lb = []
                    for l in lb:
                        classes = l[0].astype(np.int32)
                        if classes >= c:
                            l[0] += 1
                        new_lb.append(l)
                    img_info["pred_label"] = get_label_txt(new_lb)
                    self.image_data_db.changeImage(det_image_path=img_info["image_path"], **img_info)
            self.Update_Images_Signal.emit(im_files, img_infos, True)
            PROGRESS_BAR.setValue(2, f"插入种类{cls_name}完成")
            PROGRESS_BAR.close()

    def setTags(self, img_infos):
        data = self.data
        current_tags = data.get("tags", [])
        tag, ok = InputDialog.get_item(None, "Tags", "tag:" , current_tags, 0, True)
        if not ok:
            return
        if tag not in current_tags:
            current_tags.append(tag)
        modified_tags = []  #将被修改的tags
        if ok:
            im_files = []
            for img_info in img_infos:
                if img_info["tags"] not in modified_tags:
                    modified_tags.append(img_info["tags"])
                img_info.update({"tags": tag})
                im_files.append(img_info["image_path"])
                self.image_data_db.updateTag(img_info["image_path"], tag)
            self.Update_Images_Signal.emit(im_files, img_infos, False)
            for modified_tag in modified_tags:
                images = self.image_data_db.queryImages(f"WHERE tags = '{modified_tag}'")
                if len(images) == 0:
                    if modified_tag in current_tags:
                        current_tags.remove(modified_tag)
            if len(current_tags) != len(self.data.get("tags", [])):
                data["tags"] = current_tags
                self.save_data(data)
                self.Update_Tags_Signal.emit(current_tags)

    def saveConfusion(self, experiment_name, confusion_matrix):
        """
        保存实验的混淆矩阵数据
        
        该函数处理混淆矩阵数据，将其保存到数据库和YAML文件中，并返回数值型混淆矩阵
        
        Args:
            experiment_name (str): 实验名称
            confusion_matrix (list): 混淆矩阵数据，二维列表，表示真实标签和预测标签的对应关系
            
        Returns:
            numpy.ndarray: 数值型混淆矩阵，表示每个类别对的计数
        """
        if not experiment_name or not confusion_matrix:
            return
        files_confusion = {}
        classes_name = self.classes if self.use_classify else self.classes + ["null"]
        classes_num = len(self.classes) if self.use_classify else len(self.classes) + 1
        numeric_confusion_data = np.zeros((classes_num, classes_num))
        confusion_matrix_imfiles = {}
        
        # 遍历混淆矩阵，构建按文件分类的混淆数据和数值型混淆矩阵
        for pi in range(len(confusion_matrix)):
            confusion_matrix_imfiles[classes_name[pi]] = {}
            for ti in range(len(confusion_matrix[pi])):
                confusion_matrix_imfiles[classes_name[pi]][classes_name[ti]] = confusion_matrix[pi][ti]
                numeric_confusion_data[pi, ti] = len(confusion_matrix[pi][ti])
                confusion = f"T:{classes_name[ti]}-P:{classes_name[pi]},"
                for im_file in confusion_matrix[pi][ti]:
                    if EXPERIMENT_SETTINGS["slice"]:
                        im_file = str(Path(im_file).with_stem(Path(im_file).stem.rsplit("_", -1)[0]))
                    if im_file in files_confusion and confusion in files_confusion[im_file]:  
                        continue
                    if im_file not in files_confusion:
                        files_confusion[im_file] = ""
                    files_confusion[im_file] += confusion
        
        # 将混淆矩阵数据更新到图像数据库中
        for im_file, confusion_data in files_confusion.items():
            self.image_data_db.updateConfusionMatrix(im_file, experiment_name, confusion_data)
            
        EXPERIMENT_SETTINGS.update({"confusion": numeric_confusion_data.tolist()})
        yaml_save(EXPERIMENT_SETTINGS.confusion_path, confusion_matrix_imfiles)
        return numeric_confusion_data

    




