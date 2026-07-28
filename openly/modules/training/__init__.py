"""训练模块 —— 模型训练、验证、预测和导出。

遵循 MVVM 架构：
- ``contracts/``: ``ParamSchema`` / ``YOLOParamSchema`` 参数定义（含 Level 枚举）
- ``models/``: ``YoloModel`` / ``YoloDetect`` / ``YoloClassify`` 等 (ultralytics 薄包装)
- ``views/``: ``TrainView`` / ``ParamSchemaDialog`` / ``ParamWidgetFactory`` 训练配置界面
- ``viewmodels/``: ``TrainingViewModel`` / ``ParamSchemaViewModel`` 业务逻辑和信号桥接
"""

from openly.modules.training.contracts import (
    Level,
    ParamDef,
    ParamSchema,
    ParamUpdates,
    YOLOParamSchema,
)
from openly.modules.training.models import (
    TrainModel, YoloModel, SliceResults,
    YoloDetect, YoloClassify, YoloSegment,
    YoloKeypoints, YoloOBB,
    YOLO_TRAINER_MAP, create_yolo_trainer,
)
from openly.modules.training.views import (
    ParamSchemaDialog,
    ParamWidgetFactory,
    TrainView,
    WidgetType,
)
from openly.modules.training.viewmodels import (
    ParamSchemaViewModel,
    TrainingViewModel,
)

# 向后兼容别名（已弃用，请使用 ParamSchemaViewModel + ParamSchemaDialog 组合）
import warnings


def _deprecated_alias_warning(old_name: str, new_name: str) -> None:
    warnings.warn(
        f"{old_name} is deprecated, use {new_name} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


ArgsConfigDialog = ParamSchemaDialog
ArgsConfigViewModel = ParamSchemaViewModel
ArgsConfigView = ParamSchemaDialog

__all__ = [
    # contracts
    "Level", "ParamDef", "ParamSchema", "ParamUpdates", "YOLOParamSchema",
    # models
    "TrainModel", "YoloModel", "SliceResults",
    "YoloDetect", "YoloClassify", "YoloSegment",
    "YoloKeypoints", "YoloOBB",
    "YOLO_TRAINER_MAP", "create_yolo_trainer",
    # views
    "ParamSchemaDialog", "ParamWidgetFactory", "TrainView", "WidgetType",
    # viewmodels
    "ParamSchemaViewModel", "TrainingViewModel",
    # backward compat
    "ArgsConfigDialog", "ArgsConfigViewModel", "ArgsConfigView",
]
