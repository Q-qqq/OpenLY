"""训练模块 —— 模型训练、验证、预测和导出。

遵循 MVVM 架构：
- ``models/``: ``YoloModel`` / ``YoloDetect`` / ``YoloClassify`` 等 (ultralytics 薄包装)
- ``views/``: 训练配置、进度、运行日志界面
- ``viewmodels/``: ``TrainingViewModel`` (桥接 LOGGER/PROGRESS_BAR 到 Qt)
"""

from openly.modules.training.models import (
    TrainModel, YoloModel, SliceResults,
    YoloDetect, YoloClassify, YoloSegment,
    YoloKeypoints, YoloOBB, YoloRTDETR,
    YOLO_TRAINER_MAP, create_yolo_trainer,
)
from openly.modules.training.viewmodels import (
    TrainingViewModel, RunViewModel,
    ExtraArgsViewModel, ProgressViewModel,
)
from openly.modules.training.views import (
    ArgsConfigDialog, ProgressView, ExtraArgsView, RunView, TrainView,
)

# 向后兼容别名
ArgsConfigViewModel = ArgsConfigDialog
ArgsConfigView = ArgsConfigDialog
from openly.modules.training.training_service import TrainingService

__all__ = [
    "TrainModel",
    "YoloModel", "SliceResults",
    "YoloDetect", "YoloClassify", "YoloSegment",
    "YoloKeypoints", "YoloOBB", "YoloRTDETR",
    "YOLO_TRAINER_MAP", "create_yolo_trainer",
    "TrainingViewModel", "RunViewModel",
    "ExtraArgsViewModel", "ProgressViewModel",
    "ArgsConfigDialog", "ArgsConfigViewModel", "ArgsConfigView",
    "ProgressView", "ExtraArgsView", "RunView", "TrainView",
    "TrainingService",
]
