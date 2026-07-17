"""数据集变更描述 —— ViewModel 间通信的数据载体。

由 ``DatasetViewModel`` 在增/删/改后 emit，
``ImageListModel`` 收到后执行精准更新，避免全量刷新。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataMutation:
    """描述一次数据集变更。

    根据 ``action`` 的不同，各字段的语义如下：

    ========== ========== ================= ================== ===================== ==================
    action     filenames  field             value              tags_map              new_infos
    ========== ========== ================= ================== ===================== ==================
    deleted    被删文件名  (空)              (空)               (空)                  (空)
    modified   被改文件名  ``"train_val"``   目标值 (train/val)  (空)                  (空)
    modified   被改文件名  ``"tags"``        (空)               ``{filename: tag}``   (空)
    added      (空)       (空)              (空)               (空)                  ImageInfo 字典列表
    ========== ========== ================= ================== ===================== ==================
    """

    action: str
    filenames: list[str] = field(default_factory=list)
    field_name: str = ""
    value: str = ""
    tags_map: dict[str, str] = field(default_factory=dict)
    new_infos: list[dict] = field(default_factory=list)
