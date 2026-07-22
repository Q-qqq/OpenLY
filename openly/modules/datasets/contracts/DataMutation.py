"""数据集变更描述 —— ViewModel 间通信的数据载体。

由 ``DatasetViewModel`` 在增/删/改后 emit，
``ImageListModel`` 收到后执行精准更新，避免全量刷新。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openly.modules.datasets.contracts.ImageInfo import ImageInfo


@dataclass
class DataMutation:
    """描述一次数据集变更。

    根据 ``action`` 的不同，各字段的语义如下：

    ========== ================== ==================
    action     filenames          new_infos
    ========== ================== ==================
    deleted    被删文件名列表      (空)
    modified   (空)               ImageInfo 列表（完整更新）
    added      (空)               ImageInfo 列表
    ========== ================== ==================
    """

    action: str
    filenames: list[str] = field(default_factory=list)
    new_infos: list[ImageInfo] = field(default_factory=list)
