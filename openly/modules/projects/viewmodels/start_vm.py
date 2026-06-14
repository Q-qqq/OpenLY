"""项目启动 ViewModel。

管理项目创建、打开、删除的业务逻辑。从 ``APP.Make.startM.Ui_Start`` 提取。
"""

from __future__ import annotations

import glob
import shutil
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialogButtonBox

from openly.core.settings import AppSettings, ProjectSettings
from openly.core.repository import SettingsRepository
from openly.modules.projects.models.project_model import ProjectListModel
from openly.foundation.paths import get_experiment_path


class StartViewModel(QObject):
    """启动页面的 ViewModel。

    Signals:
        open_project_requested: 请求打开项目（携带项目路径）。
        close_requested: 请求关闭应用。
    """

    open_project_requested = Signal(str)
    close_requested = Signal()

    def __init__(
        self,
        app_settings: AppSettings,
        proj_settings: ProjectSettings,
        settings_repo: SettingsRepository,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.app_settings = app_settings
        self.proj_settings = proj_settings
        self.settings_repo = settings_repo
        self.project_model = ProjectListModel(
            projects=list(app_settings.valid_projects),
            current_project=app_settings.current_project,
        )
        self._started = False

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def project_paths(self) -> list[str]:
        return self.project_model.get_valid()

    def browse_new_directory(self, parent=None) -> str:
        """打开文件夹选择对话框，返回路径。"""
        from PySide6.QtWidgets import QFileDialog

        directory = QFileDialog.getExistingDirectory(parent, "选择项目文件夹")
        return directory

    def get_project_name(self, path: str) -> str:
        return Path(path).name

    def new_project(self, project_path: str, task: str = "detect") -> bool:
        """创建新项目。

        Args:
            project_path: 项目目录路径。
            task: 初始任务类型。

        Returns:
            成功返回 True。
        """
        project_path = str(Path(project_path))

        # 检查目录是否为空
        sub_files = glob.glob(f"{project_path}\\*")
        if sub_files:
            return False  # 调用者应显示警告

        Path(project_path).mkdir(parents=True, exist_ok=True)
        self.app_settings.add_project(project_path)
        self.settings_repo.save_app_settings(self.app_settings)

        self.proj_settings.name = project_path
        self.proj_settings.init_task = task
        self.settings_repo.save_project_settings(self.proj_settings)

        self.project_model.add(project_path)
        self._started = True
        self.open_project_requested.emit(project_path)
        return True

    def open_project(self, project_path: str) -> bool:
        """打开已有项目。

        Args:
            project_path: 项目路径。

        Returns:
            成功返回 True。
        """
        project_path = str(Path(project_path))

        # 验证
        if not Path(project_path).exists():
            return False
        settings_file = Path(project_path) / "SETTINGS.yaml"
        if not settings_file.exists():
            return False

        self.app_settings.add_project(project_path)
        self.settings_repo.save_app_settings(self.app_settings)
        self.settings_repo.load_project_settings(project_path, self.app_settings)

        self.project_model.add(project_path)
        self._started = True
        self.open_project_requested.emit(project_path)
        return True

    def remove_project(self, project_path: str) -> bool:
        """删除项目（从列表和磁盘）。

        Args:
            project_path: 项目路径。

        Returns:
            成功返回 True。
        """
        project_path = str(Path(project_path))

        if self.app_settings.current_project == project_path:
            return False  # 无法删除已打开的项目

        self.app_settings.remove_project(project_path)
        self.settings_repo.save_app_settings(self.app_settings)
        self.project_model.remove(project_path)

        # 删除目录
        if Path(project_path).exists():
            shutil.rmtree(project_path)
        return True

    def validate_project(self, project_path: str) -> bool:
        """检查项目路径是否为有效的 OpenLY 项目。"""
        from ultralytics.utils import yaml_load

        project_path = Path(project_path)
        settings_file = project_path / "SETTINGS.yaml"

        if not project_path.exists() or not settings_file.exists():
            return False

        data = yaml_load(str(settings_file))
        if data.get("current_experiment", None) is None:
            return False

        version = data.get("version", "")
        if not version:
            return False

        return True

    def close(self) -> None:
        self.close_requested.emit()
