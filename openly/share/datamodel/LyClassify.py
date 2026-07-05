from __future__ import annotations


class LyClassify:
    """分类结果，存储类别索引和置信度。"""

    def __init__(self, cls: int = -1, conf: float = 0.0) -> None:
        """初始化分类结果。

        Args:
            cls: 类别索引，默认 -1 表示未分类。
            conf: 置信度，默认 0.0。
        """
        self.cls: int = cls
        self.conf: float = conf

    def setItemData(self, cls: int = -1) -> None:
        """设置分类标签（仅更新 cls，保留 conf 不变）。

        与其他合约类的 setItemData 保持一致的语义：更新标签数据，不动 conf。

        Args:
            cls: 类别索引。
        """
        self.cls = cls

    def __repr__(self) -> str:
        return f"LyClassify(cls={self.cls}, conf={self.conf:.4f})"
