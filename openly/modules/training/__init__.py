"""训练模块 —— 模型训练、验证、预测和导出。

遵循 MVVM 架构：
- ``contracts/``: ``ParamSchema`` 参数定义（含 Level 枚举）
- ``models/``: 训练器走 ``create_yolo_trainer``；运行态 ``TrainingRunSession``
- ``views/``: ``TrainView`` / ``ParamSchemaDialog`` / ``ParamWidgetFactory``
- ``viewmodels/``: ``TrainingViewModel`` / ``ParamSchemaViewModel``

包根不导出 ``YoloModel`` / ``YOLO_TRAINER_MAP`` / 各任务训练器。
View 按需懒加载，避免 ``import TrainingViewModel`` 顺手拉起图表 / ultralytics。
"""

from __future__ import annotations

from openly.modules.training.contracts.param_preset import (
    ParamPreset,
    available_presets,
    load_presets,
)
from openly.modules.training.contracts.param_schema import (
    Level,
    ParamDef,
    ParamSchema,
    ParamUpdates,
    ParamValidationResult,
)
from openly.modules.training.models.training_session import TrainingRunSession
from openly.modules.training.viewmodels import (
    ParamSchemaViewModel,
    TrainingViewModel,
)

__all__ = [
    # contracts
    "Level", "ParamDef", "ParamPreset", "ParamSchema", "ParamUpdates",
    "ParamValidationResult", "available_presets", "load_presets",
    # models（运行态；训练器请走 models.create_yolo_trainer）
    "TrainingRunSession",
    # views（懒加载）
    "ParamSchemaDialog", "ParamWidgetFactory", "TrainView", "WidgetType",
    # viewmodels
    "ParamSchemaViewModel", "TrainingViewModel",
]

_VIEWS = frozenset({
    "ParamSchemaDialog",
    "ParamWidgetFactory",
    "TrainView",
    "WidgetType",
})


def __getattr__(name: str):
    """View 类按需从 ``views`` 子包加载。"""
    if name in _VIEWS:
        from openly.modules.training import views as _views
        return getattr(_views, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
