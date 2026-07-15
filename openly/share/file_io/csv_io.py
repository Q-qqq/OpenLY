"""线程安全的 CSV 文件读写。

每个文件使用独立的线程锁（字典锁），不同文件的读写可并发进行，
同一文件的读写互斥。
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Any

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


# ── 公开 API ─────────────────────────────────────────────


def write_csv(path: str | Path, row: dict[str, Any]) -> None:
    """线程安全地将一行数据追加到 CSV 文件。

    以 row 的 key 作为列名，value 作为值。
    文件不存在时自动创建目录并写入表头。

    Args:
        path: 目标文件路径（自动创建父目录）。
        row: 列名 → 值的字典。
    """
    path = Path(path)
    write_header = not path.exists()

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _get_lock(path)
    with lock:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def read_csv(path: str | Path) -> dict[str, list[str]]:
    """线程安全地读取 CSV 文件。

    Args:
        path: CSV 文件路径。

    Returns:
        列名 → 值列表的字典（值保持为原始字符串）。
        文件不存在时返回空字典。
    """
    path = Path(path)
    if not path.exists():
        return {}

    lock = _get_lock(path)
    with lock:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

    if not rows:
        return {}

    result: dict[str, list[str]] = {}
    for field in rows[0].keys():
        result[field] = [row[field] for row in rows]
    return result
