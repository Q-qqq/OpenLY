"""数据集 ViewModel —— Qt 感知的外观层。

包装 ``DatasetModel``，提供 Qt 信号接口。
合并了原 ``SiftViewModel`` 的筛选/搜索/批量操作逻辑。
从 ``APP.Data.datasets.Dataset(QObject)`` 迁移。
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from ultralytics.utils import PROGRESS_BAR

from openly.core.observable import Observable
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.dataset_model import DatasetModel

if TYPE_CHECKING:
    from openly.modules.datasets.contracts.label_data import LabelData
from openly.foundation.paths import get_path_for_project


class DatasetViewModel(Observable):
    """数据集 ViewModel —— 将纯 Python 模型连接到 Qt 信号/槽。

    包含筛选/搜索/批量操作逻辑（原 SiftViewModel）。
    """

    # ── 数据变更信号（已有） ──
    Add_Images_Signal = Signal(list)
    Update_Images_Signal = Signal(list, list, bool)
    Delete_Images_Signal = Signal(list)
    Tip_Signal = Signal(str)
    Update_Tags_Signal = Signal(list)

    # ── 筛选相关信号（新增） ──
    filter_changed = Signal(list)
    total_count_changed = Signal(int)
    class_options_changed = Signal(list)
    tag_options_changed = Signal(list)
    confusion_options_changed = Signal(list)
    ops_options_changed = Signal(list)
    selection_changed = Signal(dict)

    def __init__(self, model: DatasetModel, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self._wire_callbacks()

        # ── 筛选状态 ──
        self._selected_class: str = ""
        self._selected_date: str = ""
        self._selected_tags: str = ""
        self._selected_confusion: str = ""
        self._selected_dataset: str = "all"
        self._search_text: str = ""
        self._selected_id: str = ""

    @property
    def model(self) -> DatasetModel:
        return self._model

    def _wire_callbacks(self) -> None:
        """将模型回调桥接到 Qt 信号。"""
        self._model.on("images_added", lambda *args: self.Add_Images_Signal.emit(list(args)))
        self._model.on("images_updated", lambda *args: self.Update_Images_Signal.emit(*args))
        self._model.on("images_deleted", lambda *args: self.Delete_Images_Signal.emit(list(args)))
        self._model.on("tip", lambda msg: self.Tip_Signal.emit(str(msg)))
        self._model.on("tags_updated", lambda *args: self.Update_Tags_Signal.emit(list(args)))

    # ═══════════════════════════════════════════════════════
    # 委托方法（已有）
    # ═══════════════════════════════════════════════════════

    @property
    def task(self) -> str:
        return self._model.task

    @property
    def class_names(self) -> dict:
        return self._model.class_names

    def img_infos(self) -> list[ImageInfo]:
        return self._model.img_infos()

    def read_label(self, im_file, width: int, height: int) -> LabelData:
        return self._model.read_label(im_file, width, height)

    def save_label(self, im_file, instances, cls, width: int, height: int) -> None:
        self._model.save_label(im_file, instances, cls, width, height)

    def get_confusion_im_files(self) -> list[str]:
        return self._model.get_confusion_im_files()

    # ═══════════════════════════════════════════════════════
    # 筛选参数 setter
    # ═══════════════════════════════════════════════════════

    def set_class_filter(self, cls: str) -> None:
        self._selected_class = cls.strip()
        self._apply_filters()

    def set_date_filter(self, date: str) -> None:
        self._selected_date = date
        self._apply_filters()

    def set_dataset_filter(self, ds: str) -> None:
        self._selected_dataset = ds
        # 数据集切换时更新操作选项
        self._update_ops_options(ds)
        self._apply_filters()

    def set_tag_filter(self, tag: str) -> None:
        self._selected_tags = tag.strip()
        self._apply_filters()

    def set_confusion_filter(self, c: str) -> None:
        self._selected_confusion = c.strip()
        self._apply_filters()

    def set_search(self, text: str) -> None:
        self._search_text = text.strip()
        self._apply_filters()

    def set_id_filter(self, id_text: str) -> None:
        self._selected_id = id_text.strip()
        self._apply_filters()

    # ═══════════════════════════════════════════════════════
    # 筛选逻辑
    # ═══════════════════════════════════════════════════════

    def reset_filters(self) -> None:
        """重置所有筛选条件。"""
        self._selected_class = ""
        self._selected_date = ""
        self._selected_tags = ""
        self._selected_confusion = ""
        self._selected_dataset = "all"
        self._search_text = ""
        self._selected_id = ""
        self._apply_filters()

    def refresh(self) -> None:
        """强制刷新筛选结果。"""
        self._apply_filters()

    def _apply_filters(self) -> None:
        """构建 SQL WHERE 条件并查询数据库。"""
        if self._model is None or self._model.db is None:
            return

        conditions = []

        # id 过滤
        id_text = self._selected_id
        if id_text and id_text.isnumeric():
            conditions.append(f"id = {int(id_text)}")

        # 日期过滤
        date = self._selected_date
        if date and date != "所有日期":
            if date == "今日":
                conditions.append("date(datetime(added_date, 'unixepoch')) = date('now')")
            elif date == "本周":
                conditions.append("strftime('%Y-%W', datetime(added_date, 'unixepoch')) = strftime('%Y-%W', 'now')")
            elif date == "本月":
                conditions.append("strftime('%Y-%m', datetime(added_date, 'unixepoch')) = strftime('%Y-%m', 'now')")
            elif date == "今年":
                conditions.append("strftime('%Y', datetime(added_date, 'unixepoch')) = strftime('%Y', 'now')")
            else:
                conditions.append(f"date(datetime(added_date, 'unixepoch')) = date('{date}')")

        # 数据集过滤
        ds = self._selected_dataset
        if ds and ds != "all" and ds != "总样本集":
            if ds == "训练集":
                conditions.append("train_val = 'train'")
            elif ds == "验证集":
                conditions.append("train_val = 'val'")
            elif ds in ("未标注集", "no_label"):
                conditions.append("train_val = 'no_label'")
            else:
                conditions.append(f"train_val = '{ds}'")

        # 类别过滤
        cls = self._selected_class
        if cls and cls != "all":
            if "," in cls:
                sub_conditions = [f"categories LIKE '%{c.strip()},%'" for c in cls.split(",") if c.strip()]
                if sub_conditions:
                    conditions.append("(" + " OR ".join(sub_conditions) + ")")
            else:
                conditions.append(f"categories LIKE '%{cls},%'")

        # 混淆矩阵过滤
        confusion = self._selected_confusion
        if confusion and confusion != "all":
            exp_name = self._model.exp_settings.name if self._model.exp_settings else ""
            conditions.append(f"confusion_matrix_{exp_name} LIKE '%{confusion},%'")

        # 标签过滤
        tag = self._selected_tags
        if tag:
            conditions.append(f"tags LIKE '%{tag}%'")

        # 搜索过滤
        search = self._search_text
        if search:
            conditions.append(f"filename LIKE '%{search}%'")

        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        results = self._model.db.query_images(where)
        total = self._model.db.queryCount(where)
        self.filter_changed.emit(results)
        self.total_count_changed.emit(total)

    # ═══════════════════════════════════════════════════════
    # 批量操作
    # ═══════════════════════════════════════════════════════

    def _update_ops_options(self, dataset: str) -> None:
        """根据当前数据集生成可用操作列表。"""
        if dataset == "训练集":
            ops = ["删除", "转验证集", "转未标注集", "设置标签"]
        elif dataset == "验证集":
            ops = ["删除", "转训练集", "转未标注集", "设置标签"]
        elif dataset in ("未标注集", "no_label"):
            ops = ["删除", "转训练集", "转验证集", "设置标签"]
        else:
            ops = ["删除", "转训练集", "转验证集", "转未标注集", "设置标签"]
        self.ops_options_changed.emit(ops)

    def batch_operation(self, ops: str, img_infos: list[ImageInfo]) -> None:
        """执行批量操作。

        Args:
            ops: 操作名称（"删除" / "转训练集" / "转验证集" / "转未标注集" / "设置标签"）。
            img_infos: 选中的图像信息列表。
        """
        if not img_infos:
            return

        if ops == "删除":
            image_paths = [info.image_path for info in img_infos]
            self._model.deleteData(image_paths)
            self.Tip_Signal.emit(f"已删除 {len(image_paths)} 张图像")

        elif ops == "转训练集":
            self._change_data(img_infos, "train")

        elif ops == "转验证集":
            self._change_data(img_infos, "val")

        elif ops == "转未标注集":
            self._change_data(img_infos, "no_label")

        elif ops == "设置标签":
            self._model.setTags(img_infos)

    def _change_data(self, img_infos: list[ImageInfo], target: str) -> None:
        """修改图像 train_val 状态。

        Args:
            img_infos: 图像信息列表。
            target: 目标状态（"train" / "val" / "no_label"）。
        """
        cls = ""
        if self._model.use_classify and target in ("train", "val"):
            # 收集类别 —— 多类别时留空由调用方决定
            unique_categories = set()
            for info in img_infos:
                c = info.categories
                if c:
                    unique_categories.add(c)
            if len(unique_categories) == 1:
                cls = unique_categories.pop()

        self._model.changeData(img_infos, target, cls)
        self._apply_filters()

    def select_all(self) -> list:
        """返回当前筛选条件下的全部图像信息。"""
        self._apply_filters()
        return self._model.db.query_images()

    def export_images(self, image_paths: list[str]) -> None:
        """导出选中的图像到指定目录。

        Args:
            image_paths: 要导出的图像文件路径列表。
        """
        if not image_paths:
            return

        parent_widget = self.parent()
        export_dir = QFileDialog.getExistingDirectory(
            parent_widget,
            "选择导出目录",
            str(Path.home()),
        )
        if not export_dir:
            return

        export_path = Path(export_dir)
        success_count = 0
        fail_count = 0

        PROGRESS_BAR.start("导出图像", "开始导出...", [0, len(image_paths)], True)
        try:
            for i, image_path in enumerate(image_paths):
                if PROGRESS_BAR.isStop():
                    break
                try:
                    src = Path(get_path_for_project(image_path))
                    dst = export_path / src.name
                    counter = 1
                    while dst.exists():
                        dst = export_path / f"{src.stem}_{counter}{src.suffix}"
                        counter += 1
                    shutil.copy2(src, dst)
                    success_count += 1
                    PROGRESS_BAR.setValue(i + 1, f"已导出: {src.name}")
                except Exception:
                    fail_count += 1
        finally:
            PROGRESS_BAR.close()

        self.Tip_Signal.emit(f"导出完成 — 成功: {success_count}, 失败: {fail_count}")
