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
    ``selected_annotated`` 为 ``annotated`` / ``unannotated`` / 空字符串，
    按 ``classes`` 是否含有种类区分已标注与未标注。
    """

    selected_class: str = ""
    # 导入日期 yyyy-MM-dd；空字符串表示不筛选
    selected_date: str = ""
    selected_tags: str = ""
    selected_metric: str = ""
    selected_dataset: str = "all"
    search_text: str = ""
    selected_id: str = ""
    selected_pred_cls: str = ""
    # "" 不筛选；"annotated" 已标注；"unannotated" 未标注
    selected_annotated: str = ""

    def reset(self) -> None:
        """恢复全部筛选条件为默认值。"""
        self.selected_class = ""
        self.selected_date = ""
        self.selected_tags = ""
        self.selected_metric = ""
        self.selected_dataset = "all"
        self.search_text = ""
        self.selected_id = ""
        self.selected_pred_cls = ""
        self.selected_annotated = ""
