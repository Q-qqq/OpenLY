from typing import Any
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO, RTDETR
from ultralytics.utils import ThreadingLocked, threaded, LOGGER, TryExcept, PROGRESS_BAR
from ultralytics.data.dataset import YOLODataset

from APP.Label.base import QInstances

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
                keypoints = torch.cat([keypoints, visiable], -1) if isinstance(keypoints,
                                                                                torch.Tensor) else np.concatenate(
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
            PROGRESS_BAR.close()
            return labels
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
            PROGRESS_BAR.start("Wait infrence", "Wait...", [0, 0], False)
            
            results = self.predict(source, stream, predictor, **kwargs)
            labels = results2labels(results, source)
        except Exception as e:
            LOGGER.error("Predict error:" + str(e))
            PROGRESS_BAR.stop()
            PROGRESS_BAR.close()
        return labels

    @threaded
    @TryExcept(msg="YOLO Export error", verbose=True)
    def lyExport(self):
        self.export()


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
    def lyExport(self):
        self.export()
