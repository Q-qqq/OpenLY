"""模型任务类型枚举定义。

提供 YOLOv8 系列模型支持的任务类型。
"""

from enum import Enum


class TaskType(Enum):
    """模型任务类型枚举。"""

    DETECT = "detect"  # 目标检测
    SEGMENT = "segment"  # 实例分割
    YOLOE = "yoloe"  # YOLOE 开放词汇分割（标注/标签与 segment 相同）
    SEMANTIC = "semantic"  # 语义分割
    CLASSIFY = "classify"  # 图像分类
    OBB = "obb"  # 有向边界框检测
    POSE = "pose"  # 姿态 / 关键点检测
    KEYPOINTS = "pose"  # 旧成员名，值与 ``POSE`` 相同（Enum 别名）

    def __str__(self) -> str:
        """返回任务类型的字符串表示。"""
        return self.value


# 项目设置 / 历史别名 → 注册表使用的规范名。
# ``pose`` 保持为 ``pose``，不映射到其它名；旧枚举值 ``keypoints`` → ``pose``。
TASK_ALIASES: dict[str, str] = {
    "v5detect": "detect",
    "v5segment": "segment",
    "keypoints": "pose",
    "keypoint": "pose",  # 历史单数写法 → 规范名 pose
}


def canonical_task(task: str) -> str:
    """将任务别名规范为注册表使用的规范名。

    Args:
        task: 任务类型字符串或历史别名。

    Returns:
        规范任务名；未知别名原样返回。
    """
    return TASK_ALIASES.get(task, task)


# 任务规范名 → 界面显示名
TASK_DISPLAY_NAMES: dict[str, str] = {
    "detect": "目标检测",
    "segment": "实例分割",
    "yoloe": "YOLOE 开放词汇分割",
    "semantic": "语义分割",
    "obb": "旋转框检测",
    "pose": "关键点检测",
    "classify": "图像分类",
}


def task_display_name(task: str) -> str:
    """任务标识 → 界面显示名。

    Args:
        task: 任务类型字符串（支持历史别名）。

    Returns:
        中文显示名；未知任务原样返回。
    """
    if not task:
        return "未知任务"
    name = canonical_task(task)
    return TASK_DISPLAY_NAMES.get(name, task)


def parse_task_type(task: str) -> TaskType:
    """将任务字符串规范为 ``TaskType``。

    先走 ``canonical_task``，再构造枚举；无法识别时回退 ``DETECT``。

    Args:
        task: 任务类型字符串或历史别名。

    Returns:
        对应的 ``TaskType``；未知值回退 ``TaskType.DETECT``。
    """
    name = canonical_task(task)
    try:
        return TaskType(name)
    except ValueError:
        from openly.share import LOGGER
        LOGGER.warning(
            f"无法识别任务类型 task={task} canonical={name}，回退 detect"
        )
        return TaskType.DETECT
