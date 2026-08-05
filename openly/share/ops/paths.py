"""路径操作工具模块。

提供 ``increment_path`` 等路径相关的工具函数。
"""

from __future__ import annotations

import os
from pathlib import Path


def increment_path(
    path: str | Path,
    exist_ok: bool = False,
    sep: str = "",
    mkdir: bool = False,
) -> Path:
    """递增文件或目录路径，避免覆盖已有路径。

    如果路径已存在且 ``exist_ok`` 不为 True，则在路径末尾追加数字：
    ``runs/exp`` → ``runs/exp2`` → ``runs/exp3`` ...
    文件路径会保留扩展名：``runs/exp/results.txt`` → ``runs/exp/results2.txt``。

    Args:
        path: 要递增的路径。
        exist_ok: True 时不递增，直接返回原路径。
        sep: 路径与递增数字之间的分隔符。
        mkdir: True 时创建目录（若不存在）。

    Returns:
        递增后的 Path 对象。

    Example:
        >>> increment_path(Path("runs/exp"))
        runs/exp2
    """
    path = Path(path)
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(""), path.suffix) if path.is_file() else (path, "")

        for n in range(2, 9999):
            p = f"{path}{sep}{n}{suffix}"
            if not os.path.exists(p):
                break
        path = Path(p)

    if mkdir:
        path.mkdir(parents=True, exist_ok=True)

    return path
