"""标签文件操作工具模块。

提供 YOLO 格式标签的路径映射（``/images/`` → ``/{label_dir}/``）、
标签文件读取，以及图像清单 txt 的路径解析。供数据集和训练模块共享。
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


def parse_label_lines(lines: list[str]) -> list[np.ndarray]:
    """将 YOLO 标签文本行解析为 numpy 数组列表。

    Args:
        lines: 每行为一条 YOLO 标签（空格分隔）。

    Returns:
        numpy 数组列表，每个数组代表一个标签行。
    """
    lb = [x.split() for x in lines if x and len(x.strip())]
    return [np.array(b, dtype=np.float32) for b in lb]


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
        return parse_label_lines(f.read().strip().splitlines())


def format_yolo_lines(rows: list[list | tuple]) -> list[str]:
    """将 ``get_yolo_data()`` 行格式化为 YOLO txt 文本行。

    Args:
        rows: 标签数据列表，每项为 list 或 tuple。

    Returns:
        文本行列表（首列 cls 为整数，其余 ``%g``）。
    """
    lines: list[str] = []
    for line in rows:
        parts = list(line)
        if not parts:
            continue
        parts[0] = int(parts[0])
        text = ("%g " * len(parts)).rstrip() % tuple(parts)
        lines.append(text)
    return lines


def get_im_files(img_paths: str | Path) -> list[str]:
    """从图像清单 TXT 中读取路径，并把 ``./`` 相对路径解析到清单所在目录。

    Args:
        img_paths: TXT 文件路径，常见于 data.yaml 的 train / val。

    Returns:
        图像文件路径列表。
    """
    with open(img_paths) as handle:
        lines = handle.read().strip().splitlines()
    parent = str(Path(img_paths).parent) + os.sep
    resolved = [
        line.replace("./", parent) if line.startswith("./") else line
        for line in lines
    ]
    return [str(Path(file)) for file in resolved]
