"""外部数据集导入的中间数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ClassAction(str, Enum):
    """源种类在导入时的处理方式。"""

    MERGE = "merge"  # 合并到当前数据集已有种类
    ADD = "add"  # 作为新种类添加到当前数据集
    SKIP = "skip"  # 不导入该种类


class DatasetFormat(str, Enum):
    """支持的外部数据集格式。"""

    YOLO = "yolo"
    COCO = "coco"
    VOC = "voc"
    PNG = "png"
    HK = "hk"


class SplitMode(str, Enum):
    """导入目标划分。"""

    KEEP = "keep"  # 保持源划分；无划分时回退到 train
    TRAIN = "train"
    VAL = "val"
    NOT_TRAIN = "not_train"


@dataclass
class ParsedLabel:
    """单条标注（源种类索引 + YOLO 风格几何）。

    ``coords`` 为归一化坐标：
    - detect: ``[xc, yc, w, h]``
    - segment: ``[x1, y1, x2, y2, ...]``
    - classify: 空列表（种类由 ``cls_idx`` 表示）
    """

    cls_idx: int
    coords: list[float] = field(default_factory=list)


@dataclass
class ParsedItem:
    """解析后的单张图像及其标注。"""

    path: str
    split: str  # "train" | "val" | "not_train"
    labels: list[ParsedLabel] = field(default_factory=list)
    # 分类任务：源种类索引（整图一类）；检测等任务为 -1
    class_idx: int = -1


@dataclass
class ParsedDataset:
    """外部数据集解析结果。

    ``task`` 为从标注内容推断出的数据集实际任务（detect / segment / obb /
    pose / classify），用于导入前与当前项目任务比对；空串表示无法判断
    （如标注全为空）。
    """

    classes: list[str]
    items: list[ParsedItem] = field(default_factory=list)
    format: str = ""
    path: str = ""
    task: str = ""


@dataclass
class ClassMappingEntry:
    """单个源种类的映射决策。"""

    src_name: str
    action: ClassAction
    target_name: str | None = None  # MERGE 时为目标种类名；ADD 时可选自定义名


# 源种类名 → 映射条目
ClassMapping = dict[str, ClassMappingEntry]
