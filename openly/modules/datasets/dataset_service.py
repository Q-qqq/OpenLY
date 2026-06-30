"""数据集模块服务 —— 封装数据集所有内部组件。

对外唯一接口。外部代码只与 ``DatasetService`` 交互，不感知内部
``ImageDatabase`` / ``DatasetModel`` / ``DatasetViewModel`` 等细节。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from PySide6.QtGui import QColor

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.data.image_db import ImageDatabase
from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views.dataset_view import DatasetView
from openly.ui.widgets.geometry import generate_distinct_colors


class DatasetService(QObject):
    """数据集模块对外接口。"""

    data_loaded = Signal(dict, list)
    images_added = Signal(list)
    tip_ready = Signal(str)
    categories_changed = Signal(list, object)  # names: list[str], colors: dict[str, QColor]

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._proj_settings = proj_settings
        self._exp_settings = exp_settings
        self._db: ImageDatabase | None = None
        self._model: DatasetModel | None = None
        self._vm: DatasetViewModel | None = None
        self._dataset_view: DatasetView | None = None

    def init_project(self, project_path: str) -> None:
        project_path = str(Path(project_path))
        dataset_root = str(Path(project_path) / "data" / "dataset")
        self._db = ImageDatabase()
        self._db.set_db_path(str(Path(project_path) / "data" / "data.db"))
        self._model = DatasetModel(self._proj_settings, self._exp_settings, self._db)
        self._model.init_project(project_path, dataset_root, self._proj_settings.init_task)
        self._vm = DatasetViewModel(self._model)
        self._model.on("images_added", lambda *args: self.images_added.emit(list(args)))
        self._model.on("tip", lambda msg: self.tip_ready.emit(str(msg)))
        class_names = self._model.classes if self._model else []
        data = self._model.data if self._model else {}
        self.data_loaded.emit(data, class_names)
        self._emit_categories_changed()

    # ── 类别 CRUD ──

    def add_category(self, name: str, color=None) -> bool:
        if self._model is None:
            return False
        try:
            self._model.addClass(name)
            self._emit_categories_changed()
            return True
        except Exception:
            return False

    def remove_category(self, name_or_index) -> bool:
        if self._model is None:
            return False
        try:
            if isinstance(name_or_index, str) and name_or_index in self._model.classes:
                self._model.deleteClass(self._model.classes.index(name_or_index))
                self._emit_categories_changed()
                return True
            elif isinstance(name_or_index, int):
                self._model.deleteClass(name_or_index)
                self._emit_categories_changed()
                return True
            return False
        except Exception:
            return False

    def rename_category(self, old, new: str) -> bool:
        if self._model is None:
            return False
        try:
            if isinstance(old, str) and old in self._model.classes:
                self._model.renameClass(self._model.classes.index(old), new)
                self._emit_categories_changed()
                return True
            elif isinstance(old, int):
                self._model.renameClass(old, new)
                self._emit_categories_changed()
                return True
            return False
        except Exception:
            return False

    def reorder_category(self, from_idx: int, to_idx: int) -> bool:
        if self._model is None:
            return False
        try:
            self._model.changeClass(from_idx, to_idx)
            self._emit_categories_changed()
            return True
        except Exception:
            return False

    def insert_category(self, idx: int, name: str) -> bool:
        if self._model is None:
            return False
        try:
            self._model.insertClass(idx, name)
            self._emit_categories_changed()
            return True
        except Exception:
            return False

    def get_class_names(self) -> list[str]:
        if self._model:
            return self._model.classes
        return []

    def _emit_categories_changed(self) -> None:
        """发射全量类别状态变更信号。"""
        if self._model is None:
            return
        names = list(self._model.classes)
        n = max(len(names), 1)
        rgb_list = generate_distinct_colors(n)
        colors: dict[str, QColor] = {}
        for i, name in enumerate(names):
            r, g, b = rgb_list[i]
            colors[name] = QColor(r, g, b)
        self.categories_changed.emit(names, colors)

    # ── 视图 ──

    def get_dataset_view(self, parent=None) -> QWidget:
        """懒创建 DatasetView 并返回其根 widget。"""
        if self._dataset_view is None and self._vm is not None:
            self._dataset_view = DatasetView(self._vm, parent)
            self._dataset_view.bind_image_model(self._vm)
        if self._dataset_view is not None:
            return self._dataset_view.widget
        return QWidget()

    def refresh_dataset(self) -> None:
        """刷新数据集视图的筛选结果。"""
        if self._vm:
            self._vm._apply_filters()

    # ── 向后兼容别名 ──

    def get_sift_view(self, parent=None) -> QWidget:
        """向后兼容别名，委托给 get_dataset_view。"""
        return self.get_dataset_view(parent)

    def refresh_sift(self) -> None:
        """向后兼容别名，委托给 refresh_dataset。"""
        self.refresh_dataset()

    # ── 标注保存 ──

    def save_label(self, data: dict) -> None:
        """接收标注变更数据并委托 DatasetModel 保存标签。

        Args:
            data: 由 AnnotationTool.emit_change 通过 PainterVM.label_changed
                  发射的保存数据字典，直接传递给 DatasetModel.Save_label。
        """
        if self._model is not None:
            self._model.Save_label(
                im_file=data.get("im_file", ""),
                bboxes=data.get("bboxes"),
                segments=data.get("segments"),
                keypoints=data.get("keypoints"),
                obbs=data.get("obbs"),
                classify=data.get("classify"),
                cls=data.get("cls", []),
                cls_names=data.get("cls_names", []),
                train_val=data.get("train_val", "no_label"),
            )

    def emit_tip(self, message: str) -> None:
        self.tip_ready.emit(message)

    @property
    def db(self) -> ImageDatabase | None:
        return self._db

    @property
    def model(self) -> DatasetModel | None:
        return self._model
