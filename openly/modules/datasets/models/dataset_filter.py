"""数据集筛选会话 —— 纯数据，无 Qt 依赖。

筛选条件的唯一数据源。ViewModel 负责写入，Model 据此构建参数化 SQL。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DatasetFilterSession:
    """图像列表筛选条件。

    ``selected_class`` / ``selected_pred_cls`` 在 VM 写入前会把种类名称
    映射为索引字符串，与数据库 ``classes`` / ``pred_cls`` 字段格式一致。
    """

    DATE_MIN = "2000-01-01"
    DATE_MAX = "2099-12-31"

    selected_class: str = ""
    date_start: str = DATE_MIN
    date_end: str = DATE_MAX
    selected_tags: str = ""
    selected_metric: str = ""
    selected_dataset: str = "all"
    search_text: str = ""
    selected_id: str = ""
    selected_pred_cls: str = ""

    def reset(self) -> None:
        """恢复全部筛选条件为默认值。"""
        self.selected_class = ""
        self.date_start = self.DATE_MIN
        self.date_end = self.DATE_MAX
        self.selected_tags = ""
        self.selected_metric = ""
        self.selected_dataset = "all"
        self.search_text = ""
        self.selected_id = ""
        self.selected_pred_cls = ""
