"""数据集 ViewModel —— Qt 感知的外观层。

包装 ``DatasetModel``，提供 Qt 信号接口。
合并了原 ``SiftViewModel`` 的筛选/搜索/批量操作逻辑。
从 ``APP.Data.datasets.Dataset(QObject)`` 迁移。
"""

from __future__ import annotations

from pathlib import Path
import shutil

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from ultralytics_old.utils import PROGRESS_BAR

from openly.core.observable import Observable
from openly.modules.datasets.contracts.ConfusionMatrix import ConfusionMatrix
from openly.modules.datasets.contracts.DataMutation import DataMutation
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class DatasetViewModel(Observable):
    """数据集 ViewModel —— 将纯 Python 模型连接到 Qt 信号/槽。

    包含筛选/搜索/批量操作逻辑（原 SiftViewModel）。
    """

    # ── 数据变更信号 ──
    data_mutated = Signal(DataMutation)   # 增/删/改后 emit，ImageListModel 精准更新
    classes_changed = Signal(list)        # 种类变更后 emit，View 刷新下拉框

    # ── 生命周期信号 ──
    project_loaded = Signal()              # on_project_loaded 完成后 emit，View 做一次性 UI 设置
    experiment_loaded = Signal()           # on_experiment_loaded 完成后 emit，View 刷新混淆矩阵选项

    # ── 选中图像信号 ──
    selection_changed = Signal(AnnotationInstances, AnnotationInstances)
    # true_instances, pred_instances

    # ── 筛选相关信号 ──
    total_count_changed = Signal(int)       # 筛选总数变更
    filter_conditions_changed = Signal(str) # 筛选条件变更，View 连接以刷新图像列表
    # ── 日期哨兵值（等于该值时不筛选） ──
    DATE_MIN = "2000-01-01"
    DATE_MAX = "2099-12-31"

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = DatasetModel()

        # ── 筛选状态 ──
        self._selected_class: str = ""
        self._date_start: str = self.DATE_MIN
        self._date_end: str = self.DATE_MAX
        self._selected_tags: str = ""
        self._selected_confusion: str = ""
        self._selected_dataset: str = "all"
        self._search_text: str = ""
        self._selected_id: str = ""

    # ═══════════════════════════════════════════════════════
    # 数据库查询委托（供 View 使用）
    # ═══════════════════════════════════════════════════════

    def query_count(self, conditions: str = "") -> int:
        """查询符合条件的图像记录总数。委托给 Model。"""
        return self._model.query_count(conditions)

    def query_images(
        self, conditions: str = "", start_row: int = 0, load_count: int = 1_000_000_000
    ) -> list[dict]:
        """查询图像记录。委托给 Model。"""
        return self._model.query_images(conditions, start_row, load_count)

    # ═══════════════════════════════════════════════════════
    # 初始化（级联委托给 Model）
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, init_task: str) -> None:
        """初始化项目数据集。委托给 Model，完成后通知 View。

        Args:
            init_task: 任务类型。
        """
        self._model.on_project_loaded(init_task)
        self.classes_changed.emit(list(self._model.classes))
        self.project_loaded.emit()

    def on_experiment_loaded(self) -> None:
        """初始化实验混淆矩阵。委托给 Model，完成后通知 View。

        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        """
        self._model.on_experiment_loaded()
        self.experiment_loaded.emit()

    # ═══════════════════════════════════════════════════════
    # 项目 & 实验状态（从 Model 读取，供 View 使用）
    # ═══════════════════════════════════════════════════════

    def get_confusion_options(self) -> list[str]:
        """从 Model 读取混淆矩阵并转换为下拉选项。

        View 通过此方法获取数据，而非直接访问 ``vm.model.confusion_matrix``。
        """
        cm = self._model.confusion_matrix
        if cm is None:
            return []
        return [
            ConfusionMatrix.make_key(gt, pred)
            for gt in cm.classes
            for pred in cm.classes
        ]

    # ═══════════════════════════════════════════════════════
    # 委托方法（已有）
    # ═══════════════════════════════════════════════════════

    @property
    def task(self) -> str:
        return self._model.task

    @property
    def class_names(self) -> list[str]:
        return self._model.classes

    def add_class(self, name: str) -> None:
        """添加新种类。"""
        self._model.addClass(name)

    def delete_class(self, idx: int) -> None:
        """删除指定索引的种类。"""
        self._model.deleteClass(idx)

    def rename_class(self, idx: int, new_name: str) -> None:
        """重命名指定索引的种类。"""
        self._model.renameClass(idx, new_name)

    def reorder_class(self, from_idx: int, to_idx: int) -> None:
        """调整种类排序。"""
        self._model.changeClass(from_idx, to_idx)

    def img_infos(self) -> list[ImageInfo]:
        return self._model.img_infos()

    def read_label(self, im_file, width: int, height: int) -> AnnotationInstances:
        info = ImageInfo(filename=Path(im_file).name, width=width, height=height)
        return self._model.getLabel(info)[0]

    def get_image_full_path(self, info: ImageInfo) -> Path:
        """从 ImageInfo 推导图像全路径。"""
        return self._model.get_image_full_path(info)

    def on_image_selected(self, info: ImageInfo) -> None:
        """图像列表选中项变更 → 加载标注数据并 emit selection_changed。

        View 在 ``_on_selection_changed`` 中调用此方法，
        VM 负责加载标签和预测数据，完成后通知 AnnotationPanel。

        Args:
            info: 选中的 ImageInfo 实例。
        """
        true_inst, pred_inst = self._model.getLabel(info)
        self.selection_changed.emit(true_inst, pred_inst)

    def save_label(self, instances: AnnotationInstances) -> None:
        """保存标注标签。委托给 Model。"""
        self._model.Save_label(instances)

    # ═══════════════════════════════════════════════════════
    # 筛选参数 setter
    # ═══════════════════════════════════════════════════════

    def set_class_filter(self, cls: str) -> None:
        self._selected_class = cls.strip()
        self._apply_filters()

    def set_date_range(self, start: str, end: str) -> None:
        """设置日期筛选范围。

        Args:
            start: 起始日期 "yyyy-MM-dd"，等于 DATE_MIN 时不限制。
            end: 结束日期 "yyyy-MM-dd"，等于 DATE_MAX 时不限制。
        """
        self._date_start = start
        self._date_end = end
        self._apply_filters()

    def set_dataset_filter(self, ds: str) -> None:
        self._selected_dataset = ds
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
        self._date_start = self.DATE_MIN
        self._date_end = self.DATE_MAX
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
        if self._model is None:
            return

        conditions = []

        # id 过滤
        id_text = self._selected_id
        if id_text and id_text.isnumeric():
            conditions.append(f"id = {int(id_text)}")

        # 日期范围过滤
        if self._date_start and self._date_start != self.DATE_MIN:
            conditions.append(f"date(datetime(added_date, 'unixepoch')) >= date('{self._date_start}')")
        if self._date_end and self._date_end != self.DATE_MAX:
            conditions.append(f"date(datetime(added_date, 'unixepoch')) <= date('{self._date_end}')")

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
            cm = self._model.confusion_matrix
            if cm is not None:
                filenames = cm.key_filenames(confusion)
                if filenames:
                    placeholders = "', '".join(filenames)
                    conditions.append(f"filename IN ('{placeholders}')")
                else:
                    conditions.append("1=0")  # 该 cell 无图像，强制空结果

        # 标签过滤
        tag = self._selected_tags
        if tag:
            conditions.append(f"tags LIKE '%{tag}%'")

        # 搜索过滤
        search = self._search_text
        if search:
            conditions.append(f"filename LIKE '%{search}%'")

        cond_str = " AND ".join(conditions)
        where = f"WHERE {cond_str}" if cond_str else ""
        total = self._model.query_count(where)
        self.total_count_changed.emit(total)
        self.filter_conditions_changed.emit(cond_str)

    # ═══════════════════════════════════════════════════════
    # 批量操作
    # ═══════════════════════════════════════════════════════

    def batch_operation(self, ops: str, img_infos: list[ImageInfo]) -> None:
        """执行批量操作。

        Args:
            ops: 操作名称（"删除" / "转训练集" / "转验证集" / "转未标注集" / "设置标签"）。
            img_infos: 选中的图像信息列表。
        """
        if not img_infos:
            return

        filenames = [info.filename for info in img_infos]

        if ops == "删除":
            self._model.deleteImage(filenames)
            mutation = DataMutation(action="deleted", filenames=filenames)

        elif ops in ("转训练集", "转验证集", "转未标注集"):
            target_map = {"转训练集": "train", "转验证集": "val", "转未标注集": "no_label"}
            target = target_map[ops]
            self._model.changeImage(img_infos, target)
            mutation = DataMutation(
                action="modified", filenames=filenames, field="train_val", value=target
            )

        elif ops == "设置标签":
            self._model.setTags(img_infos)
            tags_map = {info.filename: info.tags for info in img_infos}
            mutation = DataMutation(
                action="modified", filenames=filenames, field="tags", tags_map=tags_map
            )

        else:
            return

        self.data_mutated.emit(mutation)
        self._apply_filters()

    def add_images(self, im_files: list[str], train_val: str = "no_label") -> None:
        """批量添加图像到数据集。

        Args:
            im_files: 待添加的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "no_label"）。
        """
        self._model.addImage(im_files, train_val)
        # 查询新增记录以构建精准插入的 ImageInfo
        new_filenames = [Path(f).name for f in im_files]
        placeholders = ", ".join([f"'{fn}'" for fn in new_filenames])
        rows = self._model.db.query_images(f"WHERE filename IN ({placeholders})")
        new_infos = [ImageInfo.from_dict(r).to_dict() for r in rows]
        mutation = DataMutation(action="added", new_infos=new_infos)
        self.data_mutated.emit(mutation)
        self._apply_filters()

    def select_all(self) -> list:
        """返回当前筛选条件下的全部图像信息。"""
        self._apply_filters()
        return self._model.query_images()

    def export_images(self, img_infos: list[ImageInfo]) -> None:
        """导出选中的图像到指定目录。

        Args:
            img_infos: 要导出的图像信息列表。
        """
        if not img_infos:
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

        PROGRESS_BAR.start("导出图像", "开始导出...", [0, len(img_infos)], True)
        try:
            for i, info in enumerate(img_infos):
                if PROGRESS_BAR.isStop():
                    break
                try:
                    src = self._model.get_image_full_path(info)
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


