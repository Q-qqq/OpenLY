"""线程安全的 YAML 文件读写。

替换 ultralytics 的 ``yaml_load`` / ``yaml_save``，
每个文件使用独立的线程锁（字典锁），不同文件的读写可并发进行，
同一文件的读写互斥。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import yaml

# ── 字典锁：每个文件路径一个独立的 Lock ──────────────────

_file_locks: dict[str, threading.Lock] = {}
_locks_lock = threading.Lock()  # 保护 _file_locks 字典本身


def _get_lock(path: str | Path) -> threading.Lock:
    """获取文件对应的线程锁（线程安全）。

    Args:
        path: 文件路径。

    Returns:
        该文件对应的 ``threading.Lock`` 实例。
    """
    key = str(Path(path).resolve())
    with _locks_lock:
        if key not in _file_locks:
            _file_locks[key] = threading.Lock()
        return _file_locks[key]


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
    lock = _get_lock(path)
    with lock:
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
    lock = _get_lock(path)
    with lock:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
