"""Qt 控件工具函数模块。"""

from __future__ import annotations

import numpy as np
import torch
from PySide6.QtWidgets import QFrame, QWidget


def get_widget(parent: QFrame, name: str) -> QWidget | None:
    """递归查找父控件中指定 objectName 的子控件。

    Args:
        parent: 父控件。
        name: 目标控件的 objectName。

    Returns:
        找到的控件，如果未找到则返回 None。
    """
    for widget in parent.children():
        if widget is not None:
            if widget.objectName() == name:
                return widget
            else:
                w = get_widget(widget, name)
                if w is not None:
                    return w
    return None


def getcat(value):
    """获取张量拼接函数。

    根据输入类型返回 ``torch.cat`` 或 ``numpy.concatenate``。

    Args:
        value: torch.Tensor 或 numpy 数组。

    Returns:
        对应的拼接函数。
    """
    return torch.cat if isinstance(value, torch.Tensor) else np.concatenate
