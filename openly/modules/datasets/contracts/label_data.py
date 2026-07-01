"""标签数据类。

定义从标签文件或预测结果中解析出的单张图像标注数据结构，
替代 YOLO 和 Classify 任务中各处返回的裸 dict。

同时支持属性访问（``label.cls``）和字典式访问（``label["cls"]``），
以兼容尚未重构的旧代码。
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, field
from typing import Any

import numpy as np


@dataclass
class LabelData:
    """图像标签数据类。

    YOLO 和 Classify 任务通用，存储从标签文件或预测结果中
    解析出的单张图像标注数据。

    Attributes:
        im_file: 图像文件路径。
        ori_shape: 原始图像尺寸 (height, width)。
        cls: 类别索引。YOLO 真实标签为 [N,1] ndarray，预测标签为 int 列表，Classify 为 int。
        bboxes: 边界框 [N,4] xywh 归一化（YOLO 专属）。
        segments: 分割多边形列表（YOLO segment 专属）。
        keypoints: 关键点数组（YOLO keypoint 专属）。
        conf: 置信度，仅预测标签有效。
        normalized: 坐标是否归一化，YOLO 为 True。
        bbox_format: 边界框格式，YOLO 为 "xywh"。
    """

    im_file: str = ""
    ori_shape: tuple = ()
    cls: np.ndarray | list | int = field(default_factory=list)
    bboxes: np.ndarray | None = None
    segments: list[np.ndarray] | None = None
    keypoints: np.ndarray | None = None
    conf: list[float] | float | None = None
    normalized: bool = True
    bbox_format: str = "xywh"

    # ── 字典式访问（兼容旧代码）────────────────────────────

    def __getitem__(self, key: str) -> Any:
        """支持 ``label["cls"]`` 等字典式读取。"""
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        """支持 ``label["cls"] = ...`` 等字典式写入。"""
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        """兼容 ``label.get("instances")`` 调用。"""
        return getattr(self, key, default)

    def pop(self, key: str, default: Any = None) -> Any:
        """兼容 ``label.pop("bboxes", None)`` 调用。

        读取并移除指定字段（重置为 dataclass 默认值）。
        """
        value = getattr(self, key, default)
        if hasattr(self, key):
            for f in self.__dataclass_fields__.values():
                if f.name == key:
                    if f.default_factory is not MISSING:
                        setattr(self, key, f.default_factory())
                    elif f.default is not MISSING:
                        setattr(self, key, f.default)
                    else:
                        setattr(self, key, default)
                    break
            else:
                setattr(self, key, default)
        return value
