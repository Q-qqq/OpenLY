"""训练参数配置 schema 模块。

提供可扩展的参数定义基类和 YOLO/Ultralytics 框架实现。
"""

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
from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema

__all__ = [
    "Level",
    "ParamDef",
    "ParamPreset",
    "ParamSchema",
    "ParamUpdates",
    "ParamValidationResult",
    "YOLOParamSchema",
    "available_presets",
    "load_presets",
]
