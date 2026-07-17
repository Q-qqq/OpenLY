"""训练模块 —— 模型训练、验证、预测和导出。

遵循 MVVM 架构：
- ``contracts/``: ``ParamSchema`` / ``YOLOParamSchema`` 参数定义
- ``models/``: ``YoloModel`` / ``YoloDetect`` / ``YoloClassify`` 等 (ultralytics 薄包装)
- ``views/``: ``TrainView`` / ``ParamSchemaDialog`` 训练配置界面
- ``viewmodels/``: ``TrainingViewModel`` (桥接 LOGGER/ProgressBarDialog 到 Qt)
"""

from openly.modules.training.models import (
    TrainModel, YoloModel, SliceResults,
    YoloDetect, YoloClassify, YoloSegment,
    YoloKeypoints, YoloOBB,
    YOLO_TRAINER_MAP, create_yolo_trainer,
)
from openly.modules.training.viewmodels import TrainingViewModel
from openly.modules.training.views import ParamSchemaDialog, TrainView

# 向后兼容别名
ArgsConfigDialog = ParamSchemaDialog
ArgsConfigViewModel = ParamSchemaDialog
ArgsConfigView = ParamSchemaDialog

__all__ = [
    "TrainModel",
    "YoloModel", "SliceResults",
    "YoloDetect", "YoloClassify", "YoloSegment",
    "YoloKeypoints", "YoloOBB",
    "YOLO_TRAINER_MAP", "create_yolo_trainer",
    "TrainingViewModel",
    "ParamSchemaDialog", "TrainView",
    "ArgsConfigDialog", "ArgsConfigViewModel", "ArgsConfigView",
]
