import copy
import glob
import os
from pathlib import Path
import traceback

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms

from APP.Data.sahi import get_sahi_slices
from APP.Label.base import QInstances
from APP.Utils import getExperimentPath
from ultralytics_old import YOLO,RTDETR
from ultralytics_old.data.utils import cv2_readimg
from ultralytics_old.nn.tasks import guess_model_scale, torch_safe_load
from ultralytics_old.utils import LOGGER, PROGRESS_BAR, threaded, yaml_load, yaml_save
from APP.DeepLearning.base import Model
from APP.Make.message_dialogM import MessageDialog

from APP import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from ultralytics_old.utils.checks import check_yaml
from ultralytics_old.utils.metrics import bbox_iou, box_iou
from ultralytics_old.utils.ops import segments2boxes, xywh2xyxy

class SliceResults:
    def __init__(self, bboxes=None, segments=None, conf=None, cls=None, slice_box=None):
        """
        bboxes(torch.Tensor | np.ndarray): 预测结果框 xywh
        segments(torch.Tensor |np.adarray): 预测结果分割 xyxyxy
        conf(torch.Tensor | np.ndarray): 置信度
        cls(torch.Tensor | np.ndarray): 种类
        slice_box(torch.Tensor | np.ndarray): 切片框 x1, y1, x2, y2
        """
        self._bboxes = bboxes
        self._segments = segments
        self.conf = conf
        self.cls = cls
        self.slice_box = slice_box

    
    @property
    def bboxes(self):
        boxes = copy.deepcopy(self._bboxes)
        if self.slice_box is not None:
            boxes[:, 0] = boxes[:, 0] + self.slice_box[0]
            boxes[:, 1] = boxes[:, 1] + self.slice_box[1]
        return boxes
    
    @property
    def segments(self):
        segs = copy.deepcopy(self._segments)
        if self.slice_box is not None and self._segments is not None:
            for seg in segs:
                seg[..., 0] = seg[..., 0] + self.slice_box[0]
                seg[..., 1] = seg[..., 1] + self.slice_box[1]
        return segs
    
    def nbboxes(self, w, h):
        boxes = self.bboxes
        if boxes is not None:
            boxes[:, 0] = boxes[:, 0] / w
            boxes[:, 1] = boxes[:, 1] / h
            boxes[:, 2] = boxes[: ,2] / w
            boxes[:, 3] = boxes[:, 3] / h
        return boxes

    def nsegments(self, w, h):
        segs = self.segments
        if segs is not None:
            for seg in segs:
                seg[..., 0] = seg[..., 0] / w
                seg[..., 1] = seg[..., 1] / h
        return segs
    
    @staticmethod
    def concate(slice_results, w, h):
        bboxes, segs, conf, cls = [], [], [], []
        new_segs, new_bboxes, new_conf, new_cls = None, None,[], []
        for result in slice_results:
            if result.bboxes is not None:
                bboxes.append(result.bboxes)
            if result.segments is not None:
                segs.append(result.segments)
            if result.conf is not None:
                conf.append(result.conf)
            if result.cls is not None:
                cls.append(result.cls)
        bboxes = torch.cat(bboxes, 0) if len(bboxes) > 0 else None
        segs = [s for seg in segs for s in seg]  if segs else None
        conf = torch.cat(conf, 0) if len(conf) > 0 else None
        cls = torch.cat(cls, 0) if len(cls) > 0 else None
        if segs:
            #segments to mask
            mask = np.zeros((h,w), dtype=np.uint8)
            for seg, c in zip(segs, cls):
                cv2.fillPoly(mask, [seg.astype(np.int32)], int(c)+1)
            #mask to segments
            new_segs = []
            for c in np.unique(mask):
                if c == 0:
                    continue
                conts, _ = cv2.findContours((mask==c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cont in conts:
                    if len(cont) >= 3:
                        new_segs.append(cont.reshape(-1,2).astype(np.float32))
                        new_cls.append(c-1)
            #segments to bboxes
            new_bboxes = segments2boxes(new_segs)
            #get conf
            for nb, c in zip(new_bboxes, new_cls):
                if isinstance(nb, np.ndarray):
                    nb = torch.from_numpy(nb)
                bboxes = bboxes[cls == c]
                ious = bbox_iou(nb, bboxes,CIoU=True) if len(bboxes) else []
                new_conf.append(ious.max().item() if len(ious) else 0)
        elif len(bboxes):
            # 对于每个类别分别处理
            unique_classes = torch.unique(cls)
            filtered_bboxes = []
            filtered_conf = []
            filtered_cls = []
            
            for c in unique_classes:
                # 获取当前类别的所有边界框
                class_mask = cls == c
                class_bboxes = bboxes[class_mask]
                class_conf = conf[class_mask]
                class_cls = cls[class_mask]
                len_class_bboxes = len(class_bboxes)
                
                # 如果只有一个框，直接保留
                if len_class_bboxes <= 1:
                    filtered_bboxes.append(class_bboxes)
                    filtered_conf.append(class_conf)
                    filtered_cls.append(class_cls)
                    continue
                

                # 合并IoU超过0.1的框
                visited = [False] * len_class_bboxes
                for i in range(len_class_bboxes):
                    if visited[i]:
                        continue
                    
                    # 找到与当前框IoU超过0.1的所有框
                    similar_indices = [i]  # 包括当前框本身
                    
                    for j in range(i+1, len(class_bboxes)):
                        if j < len_class_bboxes and visited[j]:
                            continue
                        
                        # 计算两个边界框的IoU
                        iou = bbox_iou(class_bboxes[i], class_bboxes[j], CIoU=True)
                        if iou > 0.01:
                            similar_indices.append(j)
                            if j < len_class_bboxes:
                                visited[j] = True
                    
                    
                    # 在这些相似的框中选择置信度最高的
                    max_conf_idx = similar_indices[0]
                    for idx in similar_indices:
                        if class_conf[idx] > class_conf[max_conf_idx]:
                            max_conf_idx = idx
                    
                    # 如果只有一个框，直接保留
                    if len(similar_indices) == 1:
                        filtered_bboxes.append(class_bboxes[max_conf_idx:max_conf_idx+1])
                        filtered_conf.append(class_conf[max_conf_idx:max_conf_idx+1])
                        filtered_cls.append(class_cls[max_conf_idx:max_conf_idx+1])
                    else:
                        # 合并这些框为外接矩形
                        # 获取所有相似框的坐标
                        similar_bboxes = class_bboxes[similar_indices]
                        
                        # 计算外接矩形 (min x, min y, max x, max y)
                        x1 = torch.min(similar_bboxes[:, 0] - similar_bboxes[:, 2] / 2)  # min x
                        y1 = torch.min(similar_bboxes[:, 1] - similar_bboxes[:, 3] / 2)  # min y
                        x2 = torch.max(similar_bboxes[:, 0] + similar_bboxes[:, 2] / 2)  # max x
                        y2 = torch.max(similar_bboxes[:, 1] + similar_bboxes[:, 3] / 2)  # max y
                        
                        # 转换为 (center x, center y, width, height) 格式
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        w = x2 - x1
                        h = y2 - y1
                        
                        # 创建合并后的边界框
                        merged_bbox = torch.tensor([[cx, cy, w, h]], dtype=class_bboxes.dtype, device=class_bboxes.device)
                        max_conf = class_conf[max_conf_idx:max_conf_idx+1]  # 取最高置信度
                        merged_cls = class_cls[max_conf_idx:max_conf_idx+1]  # 取类别
                        
                        filtered_bboxes.append(merged_bbox)
                        filtered_conf.append(max_conf)
                        filtered_cls.append(merged_cls)
                        class_bboxes = torch.cat((class_bboxes, merged_bbox), 0)
                        class_conf = torch.cat((class_conf, max_conf), 0)
                        class_cls = torch.cat((class_cls, merged_cls), 0)
                        bias = 0
                        for si in similar_indices:
                            if si >= len_class_bboxes:  #合并的是之前合并的box
                                si = si +bias
                                filtered_bboxes.pop(si - len_class_bboxes)
                                class_bboxes = torch.cat((class_bboxes[:si], class_bboxes[si+1:]), 0)
                                bias -= 1
             
            # 合并所有类别的结果
            if filtered_bboxes:
                new_bboxes = torch.cat(filtered_bboxes, 0)
                new_conf = torch.cat(filtered_conf, 0)
                new_cls = torch.cat(filtered_cls, 0)
        return SliceResults(new_bboxes, new_segs, new_conf, new_cls)


    @staticmethod
    def box_concate(slice_results):
        bboxes = []
        conf = []
        cls = []
        for result in slice_results:
            if result.bboxes is not None:
                bboxes.append(result.bboxes)
            if result.conf is not None:
                conf.append(result.conf)
            if result.cls is not None:
                cls.append(result.cls)
        bboxes = torch.cat(bboxes, 0) if len(bboxes) > 0 else None
        conf = torch.cat(conf, 0) if len(conf) > 0 else None
        cls = torch.cat(cls, 0) if len(cls) > 0 else None
        if len(bboxes):
            _bboxes = xywh2xyxy(bboxes) + cls[:,None] * 7680
            i = nms(_bboxes, conf, 0.6)
            bboxes = bboxes[i]
            conf = conf[i]
            cls = cls[i]
        return SliceResults(bboxes, None, conf, cls)
    
    
        


class Yolo(Model):
    def __init__(self, configs, dataset):
        super().__init__(configs, dataset)
        self.configs["exist_ok"] = True
        self.pred_labels = {}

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
        try:
            LOGGER.training = True
            train_configs = self.configs.copy()
            task = train_configs.get("task", "detect")
            data_parent = Path(PROJ_SETTINGS["name"]) / "data" / "dataset"
            train_configs["data"] = str(data_parent / "dataset.yaml") if task != "classify" else str(data_parent)
            #恢复训练
            if train_configs["resume"]:
                if train_configs["model"] in ("last.pt", "best.pt"):
                    train_configs["model"] = str(EXPERIMENT_SETTINGS.path / "weights" / train_configs["model"])
                assert Path(train_configs["model"]).exists(), f"模型{train_configs["model"]}不存在"
                assert Path(train_configs["model"]).suffix in (".pt", ".pth"), "恢复训练时必须选择一个恢复训练的pt模型"
                ckpt = torch_safe_load(train_configs["model"])[0]
                if "save_dir" in ckpt["train_args"]:
                    save_dir = str(Path(train_configs["project"]) / train_configs["name"])
                    assert save_dir == str(Path(ckpt["train_args"]["save_dir"])), f"需要恢复训练的模型{train_configs["model"]}与当前实验路径不符，请选择当前实验训练的模型"
            
            # check val
            val_path = Path(train_configs["data"]).parent / "val" if task !="classify" else Path(train_configs["data"]) / "val"
            
            
            if task == "classify":
                # 分类任务：检查验证集图像文件
                image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
                vals = []
                for ext in image_extensions:
                    vals.extend(glob.glob(str(val_path / "**" / ext), recursive=True))
                assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"
            else:
                # 检测、分割等任务：检查验证集标注文件（txt）
                vals = glob.glob(str(val_path / "**" / "**.txt"), recursive=True)
                assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"
            
            # 设置模型尺寸
            scale = train_configs.pop("model_scale", "n")
            model = train_configs["model"]
            train_configs["model"] = self.get_model_path(model, scale)

            #加载模型
            model = self.load_model(train_configs.pop("model", ""), task)

            #预训练模型
            if isinstance(train_configs["pretrained"], str) and Path(train_configs["pretrained"]).exists():
                model.load(train_configs["pretrained"])

            #切分
            slice = train_configs.pop("slice", False)
            slice_w = train_configs.pop("slice_w", max(256, train_configs["imgsz"]))
            slice_h = train_configs.pop("slice_h", max(256, train_configs["imgsz"]))
            slice_overlap_w_r = train_configs.pop("slice_overlap_w_r", 0.25)
            slice_overlap_h_r = train_configs.pop("slice_overlap_h_r", 0.25)
            bg_scale = train_configs.pop("bg_scale", 0.5)
            if slice: # 切分
                if train_configs["resume"]:
                    slice_data = yaml_load(self.slice_dataset)
                    slice_sz = max(slice_data.get("slice_w", 256), slice_data.get("slice_h", 256))
                    train_configs["imgsz"] = slice_sz
                    train_configs["data"] = self.slice_dataset
                else:
                    #切分数据集
                    if self.sliceDataset(slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, bg_scale):
                        train_configs["imgsz"] = max(slice_w, slice_h)
                        train_configs["data"] = self.slice_dataset
                    else:
                        LOGGER.warning(self.parent(), "提示", "切分数据集失败，将默认不使用切分数据集")
                        train_configs["slice"] = False
            model.overrides["data"] = train_configs["data"]
            model.train(**train_configs)
            LOGGER.training = False
        except ProcessLookupError:
            pass
        except Exception as ex:
            # 获取详细的异常信息，包括堆栈跟踪
            detailed_error = f"错误类型: {type(ex).__name__}\n错误信息: {str(ex)}\n\n堆栈跟踪:\n{traceback.format_exc()}"
            self.Interrupt_Signal.emit(detailed_error)
            LOGGER.training = False

    @threaded
    def val(self):
        """
        执行模型验证
        """
        try:
            LOGGER.valing = True
            if not EXPERIMENT_SETTINGS.train_cfg_path.exists():
                MessageDialog.information(None, "提示", "实验未进行过训练，无法获得必要参数" )
                return
            train_configs = yaml_load(EXPERIMENT_SETTINGS.train_cfg_path)
            val_configs = self.configs.copy()
            # 检查模型文件
            model_path = val_configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(EXPERIMENT_SETTINGS.path / "weights" / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            
            if Path(model_path).suffix not in (".pt", ".pth"):
                raise ValueError("验证时必须选择一个有效的pt模型文件")
            
            # 加载模型
            model = self.load_model(model_path, train_configs.pop("task", "detect"))
            
            # 设置数据集路径
            val_configs["data"] = str(Path(PROJ_SETTINGS["name"]) / "data" / "dataset" / "dataset.yaml")
            
            # 切分处理
            if train_configs.get("slice", False):
                slice_sz = max(train_configs.get("slice_w", 256), train_configs.get("slice_h", 256))
                val_configs["imgsz"] = slice_sz
                val_configs["data"] = PROJ_SETTINGS.slice_dataset_path
            
            # 执行验证
            model.val(**val_configs)
            LOGGER.valing = False
        except Exception as ex:
            # 获取详细的异常信息，包括堆栈跟踪
            detailed_error = f"错误类型: {type(ex).__name__}\n错误信息: {str(ex)}\n\n堆栈跟踪:\n{traceback.format_exc()}"
            self.Interrupt_Signal.emit(detailed_error)
            LOGGER.valing = False

    @threaded
    def predict(self, source=None):
        """
        执行模型预测
        """
        try:
            LOGGER.predicting = True
            if not EXPERIMENT_SETTINGS.train_cfg_path.exists():
                MessageDialog.information(None, "提示", "实验未进行过训练，无法获得必要参数" )
                return
            train_configs = yaml_load(EXPERIMENT_SETTINGS.train_cfg_path)
            predict_configs = self.configs.copy()
            # 检查模型文件
            model_path = predict_configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(EXPERIMENT_SETTINGS.path / "weights" / model_path)
            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            
            if Path(model_path).suffix not in (".pt", ".pth"):
                raise ValueError("预测时必须选择一个有效的pt模型文件")
            
            # 加载模型
            model = self.load_model(model_path, train_configs.get("task", "detect"))
            
            # 处理源数据
            source = source if predict_configs.get("source", None) == "选中图像" else predict_configs.get("source", None)
            predict_configs.pop("source")

            #保存置信度
            predict_configs["save_txt"] = False
            # 执行预测
            if train_configs.get("slice", False):
                slice_w = train_configs.get("slice_w", 256)
                slice_h = train_configs.get("slice_h", 256)
                slice_overlap_w_r = train_configs.get("slice_overlap_w_r", 0.25)
                slice_overlap_h_r = train_configs.get("slice_overlap_h_r", 0.25)
                slice_sz = max(slice_w, slice_h)
                predict_configs["imgsz"] = slice_sz
                
                labels = self.sahiPredict(model, source, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, **predict_configs)
            else:
                results = model.predict(source=source, stream=True, **predict_configs)
                labels = self.results2labels(results, source)
            LOGGER.predicting = False
            self.Predict_Finish_Signal.emit(labels)
        except Exception as ex:
            # 获取详细的异常信息，包括堆栈跟踪
            detailed_error = f"错误类型: {type(ex).__name__}\n错误信息: {str(ex)}\n\n堆栈跟踪:\n{traceback.format_exc()}"
            self.Interrupt_Signal.emit(detailed_error)
            LOGGER.predicting = False

    @threaded
    def export(self):
        """
        导出模型
        """
        try:
            if not EXPERIMENT_SETTINGS.train_cfg_path.exists():
                MessageDialog.information(None, "提示", "实验未进行过训练，无法获得必要参数" )
                return
            train_configs = yaml_load(EXPERIMENT_SETTINGS.train_cfg_path)
            export_configs = self.configs.copy()
            # 检查模型文件
            model_path = export_configs.pop("model", "")
            if model_path in ("last.pt", "best.pt"):
                model_path = str(EXPERIMENT_SETTINGS.path / "weights" / model_path)

            if not Path(model_path).exists():
                raise FileNotFoundError(f"模型文件 {model_path} 不存在")
            
            # 加载模型
            model = self.load_model(model_path, train_configs.get("task", "detect"))
            
            
            # 设置设备
            device = "cpu" if export_configs.get("device", "").lower() == "cpu" else "cuda"
            export_configs["device"] = device

            # 设置图像大小
            if train_configs.get("slice", False):
                export_configs["imgsz"] = max(train_configs.get("slice_w", 256), train_configs.get("slice_h", 256))
            
            # 执行导出
            model.export(**export_configs)
        except Exception as ex:
            # 获取详细的异常信息，包括堆栈跟踪
            detailed_error = f"错误类型: {type(ex).__name__}\n错误信息: {str(ex)}\n\n堆栈跟踪:\n{traceback.format_exc()}"
            self.Interrupt_Signal.emit(detailed_error)

    def results2labels(self, results, source):
        """将预测的结果转换为可显示的label"""
        predict_ims = []
        
        for i, result in enumerate(results):
            if i==0:
                PROGRESS_BAR.start("Infrence", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
            boxes = result.boxes.xywhn if result.boxes is not None else None
            segments = result.masks.xyn if result.masks is not None else None
            keypoints = result.keypoints.xyn if result.keypoints is not None else None
            obbs = result.obb.xyxyxyxyn if result.obb is not None else None
            prob = result.probs.top1 if result.probs is not None else None
            if boxes is not None:
                conf = result.boxes.conf
                cls = result.boxes.cls
            elif obbs is not None:
                conf = result.obb.conf
                cls = result.obb.cls
            elif prob is not None:
                conf = result.probs.top1conf
                cls = prob
            else:
                raise SyntaxError("置信度缺失")

            nkpt = 0
            ndim = 0
            if keypoints:
                nkpt, ndim = keypoints.shape[1:]
                visiable = result.keypoints.conf  # 可见性
                if result.keypoints.has_visible:
                    keypoints = torch.cat([keypoints, visiable], -1) if isinstance(keypoints, torch.Tensor) else np.concatenate(
                        [keypoints, visiable], -1)

            
            
            self.save_pred_label(EXPERIMENT_SETTINGS.get_pred_path(result.path),
                                conf,
                                cls,
                                boxes,
                                segments or obbs,
                                keypoints)
            predict_ims.append(str(Path(result.path)))
            PROGRESS_BAR.setValue(i+1, f"{result.path}: {result.speed['inference']:.1f}ms")
            if PROGRESS_BAR.isStop():
                break
        PROGRESS_BAR.close()
        return predict_ims
    
    def sahiPredict(self, model, source, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, **kwargs):
        PROGRESS_BAR.start("Inference", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
        predict_ims = []
        for i,img_p in enumerate(source):
            img = cv2_readimg(img_p)
            ori_h, ori_w = img.shape[:2]
            slices = get_sahi_slices(ori_w, ori_h, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r)
            slice_results = []
            speed = 0
            for slice in slices:
                slice_img = img[slice[1]:slice[3], slice[0]:slice[2]]
                result = model.predict(slice_img, stream=False, predictor=None, **kwargs)[0]
                boxes = result.boxes.xywh if result.boxes is not None else None
                segments = result.masks.xy if result.masks is not None else None
                conf = result.boxes.conf
                cls = result.boxes.cls
                slice_results.append(SliceResults(boxes, segments, conf, cls, slice))
                speed += result.speed["inference"]
            results = SliceResults.concate(slice_results, ori_w, ori_h)

            self.save_pred_label(EXPERIMENT_SETTINGS.get_pred_path(img_p),
                                     results.conf,
                                     results.cls,
                                     results.nbboxes(ori_w, ori_h),
                                     results.nsegments(ori_w, ori_h),)
            predict_ims.append(str(Path(result.path)))
            PROGRESS_BAR.setValue(i+1, f"{img_p}: {speed:.1f}ms")
            if PROGRESS_BAR.isStop():
                break
        PROGRESS_BAR.close()
        return predict_ims