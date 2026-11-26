"""OpenLY 枚举类型模块。

包含应用中使用的各种枚举定义。
"""

from openly.share.enums.tasks import (
    TASK_ALIASES,
    TASK_DISPLAY_NAMES,
    TaskType,
    canonical_task,
    parse_task_type,
    task_display_name,
)
from openly.share.enums.models import ModelType

__all__ = [
    "TaskType",
    "TASK_ALIASES",
    "TASK_DISPLAY_NAMES",
    "canonical_task",
    "parse_task_type",
    "task_display_name",
    "ModelType",
]
