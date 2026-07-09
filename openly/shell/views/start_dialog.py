"""项目管理 Dialog —— 创建/打开/删除项目。

继承 ``FramelessDialog``，直接操作 ``AppSettings``，无需额外 Model/ViewModel。
提供 ``show_dialog()`` 作为对外唯一入口。
"""

from __future__ import annotations

import glob
import shutil
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QMenu

from openly.shell.contracts.app_settings import AppSettings
from openly.shell.contracts.project_settings import ProjectSettings
from openly.shell.views import startQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import MessageDialog, InputDialog


class StartDialog(FramelessDialog):
    """项目管理对话框 —— 创建/打开/删除项目。"""

    project_opened = Signal(ProjectSettings)
    """打开项目信号，携带已加载的 ProjectSettings 实例。"""

    def __init__(self, app_settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self._app_settings = app_settings

        self.ui = startQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        self._populate_projects()
        self._connect()

    # =============================================================
    # 静态工厂 —— 对外唯一入口
    # =============================================================

    @staticmethod
    def show_dialog(app_settings: AppSettings, parent=None) -> tuple[int, str]:
        """显示项目管理对话框。

        Args:
            app_settings: 应用设置实例。
            parent: 父窗口。

        Returns:
            ``(result_code, project_path)`` 元组。
            result_code: 1 表示成功选择了项目，0 表示取消。
            project_path: 选中的项目路径（取消时为空字符串）。
        """
        view = StartDialog(app_settings, parent)
        result = view.exec()
        project_path = app_settings.current_project if result == 1 else ""
        return result, project_path

    # =============================================================
    # 项目 CRUD
    # =============================================================

    def _new_project(self, project_path: str, task: str = "detect") -> bool:
        """创建新项目。"""
        project_path = str(Path(project_path))

        sub_files = glob.glob(f"{project_path}\\*")
        if sub_files:
            return False

        Path(project_path).mkdir(parents=True, exist_ok=True)
        self._app_settings.add_project(project_path)
        self._app_settings.save()

        proj = ProjectSettings(name=project_path, task=task)
        proj.save()
        return True

    def _open_project(self, project_path: str) -> ProjectSettings | None:
        """打开已有项目。

        Returns:
            加载的 ProjectSettings 实例，失败时返回 None。
        """
        project_path = str(Path(project_path))

        if not Path(project_path).exists():
            return None
        settings_file = Path(project_path) / "SETTINGS.json"
        if not settings_file.exists():
            return None

        self._app_settings.add_project(project_path)
        self._app_settings.save()
        return ProjectSettings.load(project_path)

    def _remove_project(self, project_path: str) -> bool:
        """删除项目（从列表和磁盘）。"""
        project_path = str(Path(project_path))

        if self._app_settings.current_project == project_path:
            return False

        self._app_settings.remove_project(project_path)
        self._app_settings.save()

        if Path(project_path).exists():
            shutil.rmtree(project_path)
        return True

    def _validate_project(self, project_path: str) -> bool:
        """检查项目路径是否为有效的 OpenLY 项目。"""
        from openly.foundation.file_io import read_yaml

        project_path = Path(project_path)
        settings_file = project_path / "SETTINGS.json"

        if not project_path.exists() or not settings_file.exists():
            return False

        data = read_yaml(str(settings_file))
        if data.get("current_experiment", None) is None:
            return False

        version = data.get("version", "")
        if not version:
            return False

        return True

    # =============================================================
    # UI 逻辑
    # =============================================================

    def _populate_projects(self) -> None:
        self.ui.Projs_lw.clear()
        for p in self._app_settings.valid_projects:
            if Path(p).exists():
                self.ui.Projs_lw.addItem(p)

    def _connect(self) -> None:
        self.ui.Projs_lw.doubleClicked.connect(self._on_open_project)
        self.ui.Projs_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.ui.Projs_lw.customContextMenuRequested.connect(self._on_context_menu)
        self.ui.Create_proj_pb.clicked.connect(self._on_create)
        self.ui.load_proj.clicked.connect(self._on_load_proj)
        self.ui.Browse_proj_dir_pb.clicked.connect(self._on_browse)

    def _on_browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择项目文件夹")
        if d:
            self.ui.Proj_dir_le.setText(d)
            self.ui.Proj_name_le.setText(Path(d).name)

    def _on_create(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not project:
            return
        sub = glob.glob(f"{project}\\*")
        if sub:
            MessageDialog.warning(self, "警告", f"{project} 路径下存在其他文件，请重新选择空白文件夹")
            return

        task, ok = InputDialog.get_item(
            self, "检测任务", "选择项目任务",
            ["classify", "detect", "segment", "pose", "obb"], 0, False,
        )
        if not ok:
            return

        if self._new_project(project, task):
            self.done(1)

    def _on_open_project(self, index) -> None:
        item = self.ui.Projs_lw.item(index.row())
        proj = item.text()
        if not self._validate_project(proj):
            ans = MessageDialog.information(
                self, "提示", f"{proj} 不是一个完整的项目，是否将其删除？",
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans == QDialogButtonBox.StandardButton.Yes:
                self._remove_project(proj)
                self._populate_projects()
            return

        if settings := self._open_project(proj):
            self.project_opened.emit(settings)
            self.done(1)

    def _on_load_proj(self) -> None:
        project = self.ui.Proj_dir_le.text()
        if not Path(project).exists():
            MessageDialog.warning(self, "警告", f"{project} 路径不存在")
            return
        if not self._validate_project(project):
            MessageDialog.warning(self, "警告", f"{project} 不是完整的项目")
            return

        if self._open_project(project):
            self._populate_projects()

    def _on_context_menu(self, pos) -> None:
        item = self.ui.Projs_lw.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        del_action = menu.addAction("删除")
        action = menu.exec(self.ui.Projs_lw.mapToGlobal(pos))
        if action == del_action:
            proj = item.text()
            ans = MessageDialog.information(
                self, "提示", f"是否删除项目 {proj}？\n此操作不可恢复",
                QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
            )
            if ans == QDialogButtonBox.StandardButton.Yes:
                self._remove_project(proj)
                self._populate_projects()
