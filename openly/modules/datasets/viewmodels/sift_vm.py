"""图像筛选 ViewModel —— 筛选/搜索/排序/过滤图像。

从 ``APP.Ops.sift.SiftTool(QObject)`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable


class SiftViewModel(Observable):
    """图像筛选的 ViewModel —— 按类别/日期/标签/混淆矩阵筛选图像。"""

    filter_changed = Signal(list)  # 筛选后的图像信息列表
    selection_changed = Signal(dict)  # 选中的图像信息

    SORT_OPTIONS = ["最近添加", "最近修改", "名称升序", "名称降序", "随机"]

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dataset = None

        # 筛选状态
        self._selected_class: str = ""
        self._selected_date: str = ""
        self._selected_tags: str = ""
        self._selected_confusion: str = ""
        self._selected_dataset: str = "all"  # all / train / val / no_label
        self._sort_option: str = "最近添加"
        self._search_text: str = ""
        self._batch_ops_mode: str = ""

    def bind_dataset(self, dataset) -> None:
        self._dataset = dataset

    # ── 筛选参数 ──

    def set_class_filter(self, cls: str) -> None:
        self.set_prop("selected_class", cls)
        self._apply_filters()

    def set_date_filter(self, date: str) -> None:
        self.set_prop("selected_date", date)
        self._apply_filters()

    def set_tag_filter(self, tag: str) -> None:
        self.set_prop("selected_tags", tag)
        self._apply_filters()

    def set_dataset_filter(self, ds: str) -> None:
        self.set_prop("selected_dataset", ds)
        self._apply_filters()

    def set_sort(self, option: str) -> None:
        self.set_prop("sort_option", option)
        self._apply_filters()

    def set_search(self, text: str) -> None:
        self.set_prop("search_text", text)
        self._apply_filters()

    # ── 筛选逻辑 ──

    def _apply_filters(self) -> None:
        """构建 SQL 条件并查询数据库。"""
        if not self._dataset:
            return

        conditions = []
        if self._selected_dataset and self._selected_dataset != "all":
            conditions.append(f"train_val = '{self._selected_dataset}'")
        if self._selected_class:
            conditions.append(f"categories LIKE '%{self._selected_class}%'")
        if self._selected_tags:
            conditions.append(f"tags LIKE '%{self._selected_tags}%'")
        if self._search_text:
            conditions.append(f"filename LIKE '%{self._search_text}%'")

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        results = self._dataset.db.query_images(where)
        self.filter_changed.emit(results)

    def select_image(self, img_info: dict) -> None:
        self.selection_changed.emit(img_info)

    def select_all(self) -> list:
        self._apply_filters()
        return self._dataset.db.query_images()

    # ── 批量操作 ──

    def batch_set_train_val(self, img_infos: list[dict], train_val: str) -> None:
        """批量设置图像的 train/val 状态。"""
        if self._dataset:
            for info in img_infos:
                self._dataset.db.changeImage(
                    info["image_path"], info["image_path"],
                    info["thumbnail_path"], info["filename"],
                    info["width"], info["height"], info["last_modified"],
                    info["categories"], train_val, info.get("tags", ""),
                    info["added_date"],
                )
            self._apply_filters()
