"""模型任务类型枚举定义。

提供 YOLOv8 系列模型支持的任务类型。
"""

from enum import Enum


class TaskType(Enum):
    """模型任务类型枚举。"""

    DETECT = "detect"  # 目标检测
    SEGMENT = "segment"  # 实例分割
    SEMANTIC = "semantic"  # 语义分割
    CLASSIFY = "classify"  # 图像分类
    OBB = "obb"  # 有向边界框检测
    KEYPOINTS = "keypoints"  # 关键点检测

    def __str__(self) -> str:
        """返回任务类型的字符串表示。"""
        return self.value
