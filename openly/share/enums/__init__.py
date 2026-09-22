"""OpenLY 枚举类型模块。

包含应用中使用的各种枚举定义。
"""

from openly.share.enums.tasks import TaskType, TASK_ALIASES, canonical_task, parse_task_type
from openly.share.enums.models import ModelType

__all__ = ["TaskType", "TASK_ALIASES", "canonical_task", "parse_task_type", "ModelType"]
