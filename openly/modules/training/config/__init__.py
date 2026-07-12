"""训练参数配置 schema 模块。

提供可扩展的参数定义基类和 YOLO/Ultralytics 框架实现。
"""

from openly.modules.training.config.param_schema import (
    ParamDef,
    ParamSchema,
    ParamUpdates,
)
from openly.modules.training.config.yolo_param_schema import YOLOParamSchema

__all__ = [
    "ParamDef",
    "ParamSchema",
    "ParamUpdates",
    "YOLOParamSchema",
]
