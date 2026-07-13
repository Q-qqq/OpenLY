"""线程安全的 TXT 标签文件读写。

每个文件使用独立的线程锁（字典锁），不同文件的写入可并发进行，
同一文件的写入互斥。

替换 ``YoloDetectTaskModel.write_label_file`` 和 ``_write_empty_label``。
"""

from __future__ import annotations

import threading
from pathlib import Path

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


def write_txt(path: str | Path, lines: list[list | tuple]) -> None:
    """线程安全地写入 YOLO 格式标签文件。

    每行第一个元素为类别索引（写入为整数），
    后续元素为浮点数（以 ``%g`` 格式化）。

    Args:
        path: 目标文件路径（自动创建父目录）。
        lines: 标签数据列表，每项为 list 或 tuple。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _get_lock(path)
    with lock:
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                parts = list(line)
                parts[0] = int(parts[0])  # cls 写为整数
                text = ("%g " * len(parts)).rstrip() % tuple(parts)
                f.write(text + "\n")


def write_empty_txt(path: str | Path) -> None:
    """线程安全地写入空标签文件。

    Args:
        path: 目标文件路径（自动创建父目录）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _get_lock(path)
    with lock:
        with open(path, "w") as f:
            f.write("")
