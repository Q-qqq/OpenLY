import copy
from typing import Any
import numpy as np
import torch
from torchvision.ops import nms
from pathlib import Path
from ultralytics_old import YOLO, RTDETR
from ultralytics_old.utils import ThreadingLocked, threaded, LOGGER, TryExcept, PROGRESS_BAR, yaml_load
from ultralytics_old.data.dataset import YOLODataset
from ultralytics_old.utils.ops import xywh2xyxy
from ultralytics_old.data.utils import cv2_readimg

from APP import EXPERIMENT_SETTINGS, PROJ_SETTINGS, APP_SETTINGS
from APP.Label.base import QInstances
from APP.Data.sahi import get_sahi_slices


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
    
    @staticmethod
    def concate(slice_results, iou_thres):
        bboxes = []
        segs = []
        conf = []
        cls = []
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
        if len(bboxes):
            _bboxes = xywh2xyxy(bboxes) + cls[:,None] * 7680
            i = nms(_bboxes, conf, iou_thres)
            bboxes = bboxes[i]
            segs = [segs[ind] for ind in i] if segs else None
            conf = conf[i]
            cls = cls[i]
        return SliceResults(bboxes, segs, conf, cls)
        
        


def results2labels(results, source):
    """将预测的结果转换为可显示的label"""
    labels = {}
    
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

        instances = QInstances(boxes, segments or obbs, keypoints, "xywh", normalized=True)
        label = {"names": result.names,
                    "cls": cls,
                    "conf": conf,
                    "nkpt": nkpt,
                    "ndim": ndim,
                    "instances": instances}
        labels[str(Path(result.path))] = label
        PROGRESS_BAR.setValue(i+1, f"{result.path}: {result.speed['inference']:.1f}ms")
        if PROGRESS_BAR.isStop():
            break
    PROGRESS_BAR.close()
    return labels

def sahiPredict(model, source, slice_w, slice_h, overlap_w_r, overlap_h_r, **kwargs):
    PROGRESS_BAR.start("Inference", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
    labels = {}
    for i,img_p in enumerate(source):
        img = cv2_readimg(img_p)
        ori_h, ori_w = img.shape[:2]
        slices = get_sahi_slices(ori_w, ori_h, slice_w, slice_h, overlap_w_r, overlap_h_r)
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
        results = SliceResults.concate(slice_results, kwargs["iou"])
        instance = QInstances(results.bboxes, results.segments, None, "xywh", False)
        label = {
            "names": result.names,
            "cls": results.cls,
            "conf": results.conf,
            "instances": instance,
        }
        labels[img_p] = label
        PROGRESS_BAR.setValue(i+1, f"{img_p}: {speed:.1f}ms")
        if PROGRESS_BAR.isStop():
            break
    PROGRESS_BAR.close()
    return labels




class Yolo(YOLO):
    @threaded
    @TryExcept(msg="YOLO Train error", verbose=True)
    def lyTrain(self, trainer=None,  **kwargs):
        self.train(trainer, **kwargs)

    def _val(
        self,
        validator=None,
        **kwargs: Any,
    ):
        """修复函数退出时销毁数据集时_RepeatSampler.__iter__报错"""
        custom = {"rect": True}  # method defaults
        args = {**self.overrides, **custom, **kwargs, "mode": "val"}  # highest priority args on the right

        self.validator = (validator or self._smart_load("validator"))(args=args, _callbacks=self.callbacks)
        self.validator(model=self.model)
        self.metrics = self.validator.metrics
        return self.validator.metrics
    
    @threaded
    @TryExcept(msg="YOLO Val error", verbose=True)
    def lyVal(self, validator=None, **kwargs):
        LOGGER.info("开始验证")
        self._val(validator, **kwargs)
    
    @TryExcept(msg="YOLO Predict Error", verbose=True)
    def lyPredict(self, source=None, stream=True, predictor=None, **kwargs):
        try:
            PROGRESS_BAR.start("Wait inference", "Wait...", [0, 0], False)
            if EXPERIMENT_SETTINGS["slice"]:
                slice_w, slice_h = (int(s) for s in EXPERIMENT_SETTINGS["slice_size"].split("*"))
                overlap_w_r, overlap_h_r = (float(s) for s in EXPERIMENT_SETTINGS["slice_overlap"].split("*"))
                labels = sahiPredict(self, source, slice_w,slice_h, overlap_w_r, overlap_h_r, **kwargs)
            else:
                results = self.predict(source, stream, predictor, **kwargs)
                labels = results2labels(results, source)
        except Exception as e:
            LOGGER.error("Predict error:" + str(e))
            PROGRESS_BAR.stop()
            PROGRESS_BAR.close()
        return labels

    @threaded
    @TryExcept(msg="YOLO Export error", verbose=True)
    def lyExport(self, **kwargs):
        self.export( **kwargs)


class Rtdetr(RTDETR):
    @threaded
    @TryExcept(msg="RTDETR Train error", verbose=True)
    def lyTrain(self, trainer=None,  **kwargs):
        self.train(trainer, **kwargs)

    def _val(
        self,
        validator=None,
        **kwargs: Any,
    ):
        """修复函数退出时销毁数据集时_RepeatSampler.__iter__报错"""
        custom = {"rect": True}  # method defaults
        args = {**self.overrides, **custom, **kwargs, "mode": "val"}  # highest priority args on the right

        self.validator = (validator or self._smart_load("validator"))(args=args, _callbacks=self.callbacks)
        self.validator(model=self.model)
        self.metrics = self.validator.metrics
        return self.validator.metrics
    
    @threaded
    @TryExcept(msg="RTDETR Val error", verbose=True)
    def lyVal(self, validator=None, **kwargs):
        LOGGER.info("开始验证")
        self._val(validator, **kwargs)

    @TryExcept(msg="RTDETR Predict Error", verbose=True)
    def lyPredict(self, source=None, stream=True, predictor=None, **kwargs):
        try:
            PROGRESS_BAR.start("Wait infrence", "Wait...", [0, 0], False)
            results = self.predict(source, stream, predictor, **kwargs)
            labels = results2labels(results, source)
        except Exception as e:
            LOGGER.error("Predict error:" + str(e))
            PROGRESS_BAR.stop()
            PROGRESS_BAR.close()
        return labels

    @threaded
    @TryExcept(msg="RTDETR Export error", verbose=True)
    def lyExport(self, **kwargs):
        self.export( **kwargs)
