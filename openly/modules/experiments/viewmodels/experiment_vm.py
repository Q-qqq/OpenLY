"""实验 ViewModel —— 实验的 CRUD 操作。

从 ``APP.Ops.experiments.ExperimentsTool`` + ``ExperimentsModel`` 迁移。
"""

from __future__ import annotations

import glob
import shutil
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ultralytics.utils import yaml_load, yaml_save, LOGGER

from openly.core.observable import Observable
from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.core.repository import SettingsRepository


class ExperimentViewModel(Observable):
    """实验管理的 ViewModel —— 创建、删除、重命名、切换实验。"""

    experiment_added = Signal(str)
    experiment_removed = Signal(str)
    experiment_renamed = Signal(str, str)
    experiment_changed = Signal(str)  # 切换实验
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
        self.settings_repo = settings_repo

        self._dataset = None  # 由 shell 注入

    def bind_dataset(self, dataset) -> None:
        self._dataset = dataset

    # ── 实验 CRUD ──

    def add_experiment(self, name: str, task: str = "detect") -> bool:
        """创建新实验。

        Args:
            name: 实验名称。
            task: 任务类型。

        Returns:
            成功返回 True。
        """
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
        self.settings_repo.save_project_settings(self.proj_settings)

        # 初始化实验设置
        self.exp_settings.name = name
        self.exp_settings.task = task
        self.settings_repo.save_experiment_settings(self.exp_settings)

        if self._dataset:
            self._dataset.db.add_experiment_column(name)

        self.experiment_added.emit(name)
        return True

    def remove_experiment(self, name: str) -> bool:
        """删除实验。

        Args:
            name: 实验名称。

        Returns:
            成功返回 True。
        """
        if name == self.proj_settings.current_experiment:
            self.error_occurred.emit("无法删除当前打开的试验")
            return False

        exp_path = Path(self.proj_settings.name) / "experiments" / name
        if exp_path.exists():
            shutil.rmtree(str(exp_path))

        self.proj_settings.remove_experiment(name)
        self.settings_repo.save_project_settings(self.proj_settings)

        if self._dataset:
            self._dataset.db.remove_experiment_column(name)

        self.experiment_removed.emit(name)
        return True

    def rename_experiment(self, old_name: str, new_name: str) -> bool:
        """重命名实验。

        Args:
            old_name: 旧名称。
            new_name: 新名称。

        Returns:
            成功返回 True。
        """
        if not new_name or new_name == old_name:
            return False

        exp_path = Path(self.proj_settings.name) / "experiments"
        old_path = exp_path / old_name
        new_path = exp_path / new_name

        if new_path.exists():
            self.error_occurred.emit("实验名称已存在")
            return False

        if old_path.exists():
            if self._dataset:
                self._dataset.db.rename_experiment_column(old_name, new_name)
            old_path.rename(new_path)

        self.proj_settings.rename_experiment(old_name, new_name)
        self.settings_repo.save_project_settings(self.proj_settings)
        self.experiment_renamed.emit(old_name, new_name)
        return True

    def switch_experiment(self, name: str) -> bool:
        """切换到指定实验。

        Args:
            name: 实验名称。

        Returns:
            成功返回 True。
        """
        exp_path = Path(self.proj_settings.name) / "experiments" / name
        if not exp_path.exists():
            self.error_occurred.emit(f"实验 {name} 不存在")
            return False

        self.settings_repo.load_experiment_settings(name, self.proj_settings)
        self.experiment_changed.emit(name)
        return True

    def copy_experiment(self, source_name: str, target_name: str) -> bool:
        """复制实验（包括混淆矩阵数据）。"""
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
        self.settings_repo.save_project_settings(self.proj_settings)

        if self._dataset:
            self._dataset.db.copy_experiment_column(source_name, target_name)

        self.experiment_added.emit(target_name)
        return True

    @property
    def experiment_names(self) -> list[str]:
        """获取所有有效实验名称。"""
        self.proj_settings.check_experiments()
        return list(self.proj_settings.experiments)

    def get_description(self, name: str) -> str:
        """获取实验描述。"""
        exp_path = Path(self.proj_settings.name) / "experiments" / name / "SETTINGS.yaml"
        if exp_path.exists():
            data = yaml_load(str(exp_path))
            return data.get("description", "暂无描述")
        return "暂无描述"

    def set_description(self, name: str, description: str) -> None:
        """设置实验描述。"""
        exp_path = Path(self.proj_settings.name) / "experiments" / name / "SETTINGS.yaml"
        if exp_path.exists():
            data = yaml_load(str(exp_path))
            data["description"] = description
            yaml_save(str(exp_path), data)
            self.notify_prop("description", description)
