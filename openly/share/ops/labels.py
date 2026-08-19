"""标签文件操作工具模块。

提供 YOLO 格式标签的路径映射（``/images/`` → ``/{label_dir}/``）与
标签文件读取，供各模块（datasets / training / data）共享，避免跨模块调用。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def img2label_paths(
    img_paths: list[str],
    label_dir: str = "labels",
    suffix: str = ".txt",
) -> list[str]:
    """将图像路径列表转换为对应的标签文件路径列表。

    将路径中的 ``/images/`` 替换为 ``/{label_dir}/``，
    并将扩展名替换为 ``{suffix}``。

    Args:
        img_paths: 图像文件路径列表。
        label_dir: 标签子目录名，默认 "labels"。
        suffix: 标签文件扩展名，默认 ".txt"。

    Returns:
        标签文件路径列表。
    """
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}{label_dir}{os.sep}"
    return [sb.join(x.rsplit(sa, 1)).rsplit(".", 1)[0] + suffix for x in img_paths]


def read_label_file(label_file: str | Path) -> list[np.ndarray]:
    """读取 YOLO 格式的标签文件。

    Args:
        label_file: 标签文件路径（.txt）。

    Returns:
        numpy 数组列表，每个数组代表一个标签行。
        文件不存在时返回空列表。
    """
    if not Path(label_file).exists():
        return []
    with open(label_file) as f:
        lb = [x.split() for x in f.read().strip().splitlines() if len(x)]
        lb = [np.array(b, dtype=np.float32) for b in lb]
    return lb
