"""LRU 缓存 —— 基于 OrderedDict 的纯 Python 实现。

从 ``openly.modules.datasets.models.image_list_model`` 提取，
供 ViewModel 和 Delegate 共用。
"""

from __future__ import annotations

from collections import OrderedDict


class LRUCache:
    """基于 OrderedDict 的 LRU 缓存（纯 Python，无 Qt 依赖）。

    当缓存达到容量上限时，自动淘汰最久未使用的条目。

    Attributes:
        cache: OrderedDict 存储缓存条目。
        max_size: 缓存最大条目数。
    """

    def __init__(self, max_size: int = 500) -> None:
        """初始化 LRU 缓存。

        Args:
            max_size: 缓存最大容量，超过时淘汰最久未使用的条目。
        """
        self.cache: OrderedDict = OrderedDict()
        self.max_size = max_size

    def get(self, key: str):
        """获取缓存条目，命中时将条目移至末尾（标记为最近使用）。

        Args:
            key: 缓存键。

        Returns:
            缓存的值，未命中时返回 None。
        """
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def put(self, key: str, value) -> None:
        """存入缓存条目，容量满时淘汰最久未使用的条目。

        Args:
            key: 缓存键。
            value: 缓存值。
        """
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)
        self.cache[key] = value

    def clear(self) -> None:
        """清空所有缓存条目。"""
        self.cache.clear()
