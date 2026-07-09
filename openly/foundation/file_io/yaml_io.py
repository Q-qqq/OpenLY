"""线程安全的 YAML 文件读写。

替换 ultralytics 的 ``yaml_load`` / ``yaml_save``，
所有磁盘操作受全局可重入锁保护。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import yaml

_yaml_lock = threading.RLock()


def read_yaml(path: str | Path) -> dict[str, Any]:
    """线程安全地读取 YAML 文件。

    Args:
        path: YAML 文件路径。

    Returns:
        解析后的字典。文件不存在时返回空字典。
    """
    path = Path(path)
    if not path.exists():
        return {}
    with _yaml_lock:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            return data if data is not None else {}


def write_yaml(path: str | Path, data: dict[str, Any]) -> None:
    """线程安全地写入 YAML 文件。

    Args:
        path: 目标文件路径（自动创建父目录）。
        data: 待序列化的字典。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _yaml_lock:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
