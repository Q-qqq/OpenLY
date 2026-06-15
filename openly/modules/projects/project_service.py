"""项目模块服务 —— 封装项目 CRUD 和启动对话框。

对外唯一接口。外部代码只与 ``ProjectService`` 交互，不感知内部
``StartViewModel`` / ``StartView`` / ``ProjectListModel``。
"""

from __future__ import annotations

import glob
import shutil
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.core.settings import AppSettings, ProjectSettings
from openly.core.repository import SettingsRepository
from openly.modules.projects.models.project_model import ProjectListModel, check_project
from openly.modules.projects.viewmodels.start_vm import StartViewModel
from openly.modules.projects.views.start_view import StartView


class ProjectService(QObject):
    """项目模块对外接口。

    封装项目创建、打开、删除的全部业务逻辑和 UI 对话框。
    外部代码仅需调用本类的公开方法和连接本类的信号。

    Signals:
        project_opened: 项目已打开 → path
        close_requested: 请求关闭应用
    """

    # ── 对外信号 ──
    project_opened = Signal(str)
    close_requested = Signal()

    def __init__(
        self,
        app_settings: AppSettings,
        proj_settings: ProjectSettings,
        settings_repo: SettingsRepository,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app_settings = app_settings
        self._proj_settings = proj_settings
        self._settings_repo = settings_repo

        self._project_model = ProjectListModel(
            projects=list(app_settings.valid_projects),
            current_project=app_settings.current_project,
        )
        self._start_vm: StartViewModel | None = None

    # ── 项目 CRUD ──

    def create_project(self, project_path: str, task: str = "detect") -> ProjectSettings | None:
        project_path = str(Path(project_path))
        sub_files = glob.glob(f"{project_path}\\*")
        if sub_files:
            return None
        Path(project_path).mkdir(parents=True, exist_ok=True)
        self._app_settings.add_project(project_path)
        self._settings_repo.save_app_settings(self._app_settings)
        self._proj_settings.name = project_path
        self._proj_settings.init_task = task
        self._settings_repo.save_project_settings(self._proj_settings)
        self._project_model.add(project_path)
        self.project_opened.emit(project_path)
        return self._proj_settings

    def open_project(self, project_path: str) -> ProjectSettings | None:
        project_path = str(Path(project_path))
        if not Path(project_path).exists():
            return None
        settings_file = Path(project_path) / "SETTINGS.yaml"
        if not settings_file.exists():
            return None
        self._app_settings.add_project(project_path)
        self._settings_repo.save_app_settings(self._app_settings)
        self._settings_repo.load_project_settings(project_path, self._app_settings)
        self._project_model.add(project_path)
        self.project_opened.emit(project_path)
        return self._proj_settings

    def delete_project(self, project_path: str) -> bool:
        project_path = str(Path(project_path))
        if self._app_settings.current_project == project_path:
            return False
        self._app_settings.remove_project(project_path)
        self._settings_repo.save_app_settings(self._app_settings)
        self._project_model.remove(project_path)
        if Path(project_path).exists():
            shutil.rmtree(project_path)
        return True

    @staticmethod
    def validate_project(project_path: str) -> tuple[bool, str]:
        return check_project(project_path)

    def get_project_paths(self) -> list[str]:
        return self._project_model.get_valid()

    # ── 启动对话框 ──

    def show_start_dialog(self, parent=None) -> int:
        self._start_vm = StartViewModel(
            self._app_settings, self._proj_settings, self._settings_repo, parent,
        )
        self._start_vm.open_project_requested.connect(self.project_opened)
        self._start_vm.close_requested.connect(self.close_requested)
        view = StartView(self._start_vm, parent)
        return view.exec()

    @property
    def project_settings(self) -> ProjectSettings:
        return self._proj_settings
