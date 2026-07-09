"""线程安全的 JSON 文件读写。

提供与 ``yaml_io`` 一致的 API，方便 dataclass / 设置对象持久化。
所有磁盘操作受全局可重入锁保护。
"""

from __future__ import annotations

import json
import threading
from enum import Enum
from pathlib import Path
from typing import Any


_json_lock = threading.RLock()


class _EnumEncoder(json.JSONEncoder):
    """自定义 JSON 编码器：将 Enum 成员转换为其 value 值。"""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, Enum):
            return obj.value
        return super().default(obj)


def read_json(path: str | Path) -> dict[str, Any]:
    """线程安全地读取 JSON 文件。

    Args:
        path: JSON 文件路径。

    Returns:
        解析后的字典。文件不存在时返回空字典。
    """
    path = Path(path)
    if not path.exists():
        return {}
    with _json_lock:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}


def write_json(path: str | Path, data: dict[str, Any], indent: int = 2) -> None:
    """线程安全地写入 JSON 文件。

    Args:
        path: 目标文件路径（自动创建父目录）。
        data: 待序列化的字典。
        indent: JSON 缩进空格数。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _json_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, cls=_EnumEncoder, ensure_ascii=False, indent=indent)
