"""训练模块 —— 模型训练、验证、预测和导出。

遵循 MVVM 架构：
- ``models/``: ``YoloModel`` (ultralytics 薄包装，使用原生 callbacks)
- ``views/``: 待补充
- ``viewmodels/``: ``TrainingViewModel`` (桥接 LOGGER/PROGRESS_BAR 到 Qt)
"""

from openly.modules.training.models import YoloModel, SliceResults
from openly.modules.training.viewmodels import (
    TrainingViewModel, RunViewModel, ArgsConfigViewModel,
    ExtraArgsViewModel, ProgressViewModel,
)
from openly.modules.training.views import (
    ArgsConfigView, ProgressView, ExtraArgsView, RunView,
)
from openly.modules.training.training_service import TrainingService

__all__ = [
    "YoloModel", "SliceResults",
    "TrainingViewModel", "RunViewModel",
    "ArgsConfigViewModel", "ExtraArgsViewModel", "ProgressViewModel",
    "ArgsConfigView", "ProgressView", "ExtraArgsView", "RunView",
    "TrainingService",
]
