"""标签文件读写工具模块。

纯 Python 实现，无 Qt 依赖。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def read_label_file(label_file: str | Path) -> list[np.ndarray]:
    """读取 YOLO 格式的标签文件。

    Args:
        label_file: 标签文件路径（.txt）。

    Returns:
        numpy 数组列表，每个数组代表一个标签行。
    """
    with open(label_file) as f:
        lb = [x.split() for x in f.read().strip().splitlines() if len(x)]
        lb = [np.array(b, dtype=np.float32) for b in lb]
    return lb


def write_label_file(
    label_file: str | Path, lb: list, *, ensure_dir: bool = True,
) -> None:
    """将标签数据写入 YOLO 格式的标签文件。

    支持 ``list[np.ndarray]`` 或 ``(n, k, m)`` 形状的数据。

    Args:
        label_file: 输出标签文件路径。
        lb: 标签数据列表。
        ensure_dir: 是否检查并创建父目录。批量写入时调用方通常已建好目录，
            逐张调用 ``Path.exists()`` 会多付一次文件系统开销，可传 False。
    """
    if ensure_dir:
        parent = Path(label_file).parent
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
    with open(label_file, "w") as f:
        f.write(get_label_txt(lb))


def get_label_txt(lb: list) -> str:
    """将标签数据列表转换为 YOLO 文本格式。

    Args:
        lb: 标签数据列表，每个元素可以是 ``torch.Tensor`` 或 numpy 数组。

    Returns:
        格式化后的标签文本，每行一个标签。
    """
    texts = []
    for line in lb:
        line = (line.view(-1) if isinstance(line, torch.Tensor) else line.reshape(-1)).tolist()
        line[0] = int(line[0])
        texts.append(("%g " * len(line)).rstrip() % tuple(line))
    label = ""
    for text in texts:
        label += text + "\n"
    return label


def split_label_txt(label: str) -> list[np.ndarray]:
    """将 YOLO 标签文本解析为 numpy 数组列表。

    Args:
        label: 包含标签数据的字符串。

    Returns:
        numpy 数组列表，dtype=float32。
    """
    lb = [x.split() for x in label.strip().splitlines() if len(x)]
    lb = [np.array(b, dtype=np.float32) for b in lb]
    return lb


def write_im_files(img_paths: str | Path, im_files: list[str]) -> None:
    """将图像文件路径列表写入 TXT 文件（使用相对路径）。

    Args:
        img_paths: 输出 TXT 文件路径。
        im_files: 图像文件的绝对路径列表。
    """
    parent = str(Path(img_paths).parent)
    im_files = ["." + f.replace(parent, "").replace("\\", "/") for f in im_files]
    with open(img_paths, "w") as f:
        f.writelines(im_file + "\n" for im_file in im_files)


def get_im_files(img_paths: str | Path) -> list[str]:
    """从 TXT 文件中读取所有图像文件路径（解析为绝对路径）。

    Args:
        img_paths: TXT 文件路径。

    Returns:
        图像文件的绝对路径列表。
    """
    import os

    f: list[str] = []
    with open(img_paths) as t:
        t = t.read().strip().splitlines()
        parent = str(Path(img_paths).parent) + os.sep
        f += [x.replace("./", parent) if x.startswith("./") else x for x in t]
    return [str(Path(file)) for file in f]
