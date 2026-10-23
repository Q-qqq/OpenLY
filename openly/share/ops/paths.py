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

    - 路径不存在（或 ``exist_ok=True``）：直接返回原路径。
    - 路径已存在：在末尾追加 ``{sep}{n}``，n 从 1 递增，直到找到空闲路径。

    例如 ``sep="___"`` 时：
    ``copy_exp`` → ``copy_exp``（首次）；
    已存在则 → ``copy_exp___1`` → ``copy_exp___2`` ...

    文件路径会保留扩展名：``results.txt`` → ``results___1.txt``。

    Args:
        path: 要递增的路径。
        exist_ok: True 时不递增，直接返回原路径。
        sep: 路径与递增数字之间的分隔符。
        mkdir: True 时创建目录（若不存在）。

    Returns:
        可用的 Path 对象。

    Example:
        >>> increment_path(Path("runs/exp"), sep="_")
        runs/exp          # 若不存在
        >>> increment_path(Path("runs/exp"), sep="_")
        runs/exp_1        # 若 runs/exp 已存在
    """
    path = Path(path)
    if path.exists() and not exist_ok:
        path, suffix = (path.with_suffix(""), path.suffix) if path.is_file() else (path, "")

        for n in range(1, 9999):
            p = f"{path}{sep}{n}{suffix}"
            if not os.path.exists(p):
                path = Path(p)
                break

    if mkdir:
        path.mkdir(parents=True, exist_ok=True)

    return path
