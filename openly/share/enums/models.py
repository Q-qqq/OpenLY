"""模型类型枚举定义。"""

from enum import Enum


class ModelType(Enum):
    """模型类型枚举。"""

    YOLO = "yolo"  # ultralytics YOLO 系列

    def __str__(self) -> str:
        """返回模型类型的字符串表示。"""
        return self.value
