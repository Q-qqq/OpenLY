"""数据集模块服务 —— 封装数据集所有内部组件。

对外唯一接口。外部代码只与 ``DatasetService`` 交互，不感知内部
``ImageDatabase`` / ``DatasetModel`` / ``DatasetViewModel`` 等细节。

DatasetModel 保持现有结构不变，Service 在其上提供统一对外 API。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.data.image_db import ImageDatabase
from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.viewmodels.sift_vm import SiftViewModel
from openly.modules.datasets.views.sift_view import SiftView


class DatasetService(QObject):
    """数据集模块对外接口。"""

    data_loaded = Signal(dict, list)
    images_added = Signal(list)
    tip_ready = Signal(str)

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
        self._sift_vm: SiftViewModel | None = None
        self._sift_view: SiftView | None = None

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

    # ── 类别 CRUD ──

    def add_category(self, name: str, color=None) -> bool:
        if self._model is None:
            return False
        try:
            self._model.addClass(name)
            return True
        except Exception:
            return False

    def remove_category(self, name_or_index) -> bool:
        if self._model is None:
            return False
        try:
            if isinstance(name_or_index, str) and name_or_index in self._model.classes:
                self._model.deleteClass(self._model.classes.index(name_or_index))
                return True
            elif isinstance(name_or_index, int):
                self._model.deleteClass(name_or_index)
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
                return True
            elif isinstance(old, int):
                self._model.renameClass(old, new)
                return True
            return False
        except Exception:
            return False

    def reorder_category(self, from_idx: int, to_idx: int) -> bool:
        if self._model is None:
            return False
        try:
            self._model.changeClass(from_idx, to_idx)
            return True
        except Exception:
            return False

    def insert_category(self, idx: int, name: str) -> bool:
        if self._model is None:
            return False
        try:
            self._model.insertClass(idx, name)
            return True
        except Exception:
            return False

    def get_class_names(self) -> list[str]:
        if self._model:
            return self._model.classes
        return []

    def get_sift_view(self, parent=None) -> QWidget:
        self._sift_vm = SiftViewModel(parent)
        self._sift_view = SiftView(self._sift_vm, parent)
        if self._vm:
            self._sift_vm.bind_dataset(self._vm)
        return self._sift_view.widget if hasattr(self._sift_view, 'widget') else self._sift_view

    def refresh_sift(self) -> None:
        if self._sift_vm:
            self._sift_vm._apply_filters()

    def emit_tip(self, message: str) -> None:
        self.tip_ready.emit(message)

    @property
    def db(self) -> ImageDatabase | None:
        return self._db

    @property
    def model(self) -> DatasetModel | None:
        return self._model
