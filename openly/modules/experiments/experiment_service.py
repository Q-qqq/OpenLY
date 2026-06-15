"""实验模块服务 —— 封装实验 CRUD 和实验列表面板。

对外唯一接口。外部代码只与 ``ExperimentService`` 交互，不感知内部
``ExperimentViewModel`` / ``ExperimentView`` 等细节。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from ultralytics.utils import yaml_load, yaml_save

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.core.repository import SettingsRepository
from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
from openly.modules.experiments.views.experiment_view import ExperimentView


class ExperimentService(QObject):
    """实验模块对外接口。"""

    experiment_changed = Signal(str)
    experiment_list_changed = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        settings_repo: SettingsRepository,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings
        self._settings_repo = settings_repo
        self._on_db_column_change: Callable[[str, str, str], None] | None = None
        self._vm: ExperimentViewModel | None = None
        self._view: ExperimentView | None = None

    def set_db_callback(self, callback: Callable[[str, str, str], None]) -> None:
        self._on_db_column_change = callback

    def create_experiment(self, name: str, task: str = "detect") -> bool:
        if not name:
            self.error_occurred.emit("实验名称不能为空")
            return False
        exp_path = Path(self.proj_settings.name) / "experiments" / name
        if exp_path.exists():
            self.error_occurred.emit("实验已存在，请重新命名")
            return False
        exp_path.mkdir(parents=True, exist_ok=True)
        self.proj_settings.add_experiment(name)
        self.proj_settings.current_experiment = name
        self._settings_repo.save_project_settings(self.proj_settings)
        self.exp_settings.name = name
        self.exp_settings.task = task
        self._settings_repo.save_experiment_settings(self.exp_settings)
        if self._on_db_column_change:
            self._on_db_column_change("add", name, "")
        self.experiment_list_changed.emit()
        if self._vm:
            self._vm.experiment_added.emit(name)
        return True

    def delete_experiment(self, name: str) -> bool:
        if name == self.proj_settings.current_experiment:
            self.error_occurred.emit("无法删除当前打开的试验")
            return False
        exp_path = Path(self.proj_settings.name) / "experiments" / name
        if exp_path.exists():
            shutil.rmtree(str(exp_path))
        self.proj_settings.remove_experiment(name)
        self._settings_repo.save_project_settings(self.proj_settings)
        if self._on_db_column_change:
            self._on_db_column_change("remove", name, "")
        self.experiment_list_changed.emit()
        if self._vm:
            self._vm.experiment_removed.emit(name)
        return True

    def rename_experiment(self, old_name: str, new_name: str) -> bool:
        if not new_name or new_name == old_name:
            return False
        exp_path = Path(self.proj_settings.name) / "experiments"
        old_path = exp_path / old_name
        new_path = exp_path / new_name
        if new_path.exists():
            self.error_occurred.emit("实验名称已存在")
            return False
        if old_path.exists():
            if self._on_db_column_change:
                self._on_db_column_change("rename", new_name, old_name)
            old_path.rename(new_path)
        self.proj_settings.rename_experiment(old_name, new_name)
        self._settings_repo.save_project_settings(self.proj_settings)
        self.experiment_list_changed.emit()
        if self._vm:
            self._vm.experiment_renamed.emit(old_name, new_name)
        return True

    def switch_experiment(self, name: str) -> bool:
        exp_path = Path(self.proj_settings.name) / "experiments" / name
        if not exp_path.exists():
            self.error_occurred.emit(f"实验 {name} 不存在")
            return False
        self._settings_repo.load_experiment_settings(name, self.proj_settings)
        self.experiment_changed.emit(name)
        return True

    def copy_experiment(self, source_name: str, target_name: str) -> bool:
        source_path = Path(self.proj_settings.name) / "experiments" / source_name
        target_path = Path(self.proj_settings.name) / "experiments" / target_name
        if not source_path.exists():
            self.error_occurred.emit(f"源实验 {source_name} 不存在")
            return False
        if target_path.exists():
            self.error_occurred.emit(f"目标实验 {target_name} 已存在")
            return False
        shutil.copytree(str(source_path), str(target_path))
        self.proj_settings.add_experiment(target_name)
        self._settings_repo.save_project_settings(self.proj_settings)
        if self._on_db_column_change:
            self._on_db_column_change("copy", target_name, source_name)
        self.experiment_list_changed.emit()
        if self._vm:
            self._vm.experiment_added.emit(target_name)
        return True

    def get_names(self) -> list[str]:
        self.proj_settings.check_experiments()
        return list(self.proj_settings.experiments)

    def get_description(self, name: str) -> str:
        exp_path = Path(self.proj_settings.name) / "experiments" / name / "SETTINGS.yaml"
        if exp_path.exists():
            data = yaml_load(str(exp_path))
            return data.get("description", "暂无描述")
        return "暂无描述"

    def set_description(self, name: str, description: str) -> None:
        exp_path = Path(self.proj_settings.name) / "experiments" / name / "SETTINGS.yaml"
        if exp_path.exists():
            data = yaml_load(str(exp_path))
            data["description"] = description
            yaml_save(str(exp_path), data)

    def get_experiment_view(self, parent=None) -> QWidget:
        self._vm = ExperimentViewModel(
            self.proj_settings, self.exp_settings, self._settings_repo, parent,
        )
        self._view = ExperimentView(self._vm, parent)
        self._vm.experiment_changed.connect(self.experiment_changed)
        self._vm.error_occurred.connect(self.error_occurred)
        return self._view.widget
