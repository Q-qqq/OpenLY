"""主窗口 ViewModel —— 项目生命周期管理。

仅负责项目打开/关闭的状态管理，不持有任何子 VM 或 View 引用。
所有跨 VM 交互通过 Signal 完成，由 ``MainWindowView`` 负责连线。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal

from openly.core.observable import Observable
from openly.shell.contracts.project_settings import ProjectEntry, ProjectSettings
from openly.shell.models.project_model import SettingsModel
from openly.share.i18n import install_language
from openly.share.Pathes import PATHES


class MainWindowViewModel(Observable):
    """主窗口 ViewModel —— 纯项目生命周期管理。

    不持有任何子 VM 或 View 引用。项目打开/关闭通过 Signal 通知，
    由 ``MainWindowView`` 连接各子 VM 的初始化槽。

    Signals:
        project_opened: 项目已加载，携带 ProjectSettings。
        project_closed: 项目已关闭。
        start_dialog_requested: 请求显示启动对话框。
        language_changed: 界面语言已切换 (language_code)。
    """

    project_opened = Signal(ProjectSettings)
    project_closed = Signal()
    start_dialog_requested = Signal()
    language_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        """初始化 ViewModel。

        内部创建 ``SettingsModel``，自动从磁盘加载应用设置。

        Args:
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self._model = SettingsModel()
        self.proj_settings: ProjectSettings | None = None

    # ── 便捷属性 ──────────────────────────────────────

    @property
    def style(self) -> str:
        """当前主题样式名。"""
        return self._model.app_settings.style

    @property
    def language(self) -> str:
        """当前界面语言码。"""
        return self._model.app_settings.language

    @property
    def current_project(self) -> str:
        """当前打开的项目路径。"""
        return self._model.current_project

    @property
    def all_project_paths(self) -> list[str]:
        """所有已记录的项目路径（含磁盘上已失效的路径）。"""
        return self._model.all_project_paths

    @property
    def valid_project_paths(self) -> list[str]:
        """所有磁盘上仍存在的项目路径。"""
        return self._model.valid_project_paths

    @property
    def project_entries(self) -> list[ProjectEntry]:
        """项目列表展示条目（路径、存在性、任务类型）。"""
        return self._model.list_project_entries()

    # ═══════════════════════════════════════════════════════
    # 项目生命周期
    # ═══════════════════════════════════════════════════════

    def open_project(self, project_dir: str) -> None:
        """打开项目：加载设置、绑定路径、发射信号。

        子 VM 的初始化由 ``MainWindowView._on_project_opened`` 按序完成。

        Args:
            project_dir: 项目目录路径。
        """
        project_path = str(Path(project_dir))
        self.proj_settings = ProjectSettings.load(project_path)
        PATHES.set_project_dir(project_dir)
        self.project_opened.emit(self.proj_settings)

    # ═══════════════════════════════════════════════════════
    # 项目 CRUD（中转 Model）
    # ═══════════════════════════════════════════════════════

    def create_project(self, project_path: str, task: str = "detect") -> ProjectSettings | None:
        """创建新项目。"""
        return self._model.create_project(project_path, task)

    def load_project(self, project_path: str) -> ProjectSettings | None:
        """加载已有项目设置（不触发 project_opened）。"""
        return self._model.open_project(project_path)

    def delete_project(self, project_path: str, *, from_disk: bool = False) -> bool:
        """删除项目。"""
        return self._model.delete_project(project_path, from_disk=from_disk)

    def validate_project(self, project_path: str) -> bool:
        """检查项目路径是否为有效的 OpenLY 项目。"""
        return self._model.validate_project(project_path)

    def is_app_root(self, project_path: str) -> bool:
        """判断路径是否为应用运行根目录（不能作为项目）。"""
        return self._model.is_app_root(project_path)

    def save_app_settings(self) -> None:
        """持久化应用设置。"""
        self._model.save_app_settings()

    # ═══════════════════════════════════════════════════════
    # 对话框
    # ═══════════════════════════════════════════════════════

    def manage_projects(self, parent=None) -> bool:
        """显示项目管理对话框，成功则加载返回的项目。

        Args:
            parent: 父窗口。

        Returns:
            True 表示成功打开项目，False 表示取消。
        """
        from openly.shell.views.start_dialog import StartDialog

        result, proj_path = StartDialog.show_dialog(self, parent)
        if result == 1 and proj_path:
            self.open_project(proj_path)
            return True
        return False

    def on_style_changed(self, style: str) -> None:
        """主题切换时更新设置并持久化。"""
        self._model.app_settings.style = style
        self._model.save_app_settings()

    def on_language_changed(self, language: str) -> None:
        """界面语言切换：安装翻译器、写设置并发信号。"""
        code = install_language(language)
        self._model.app_settings.language = code
        self._model.save_app_settings()
        self.language_changed.emit(code)

    def close(self) -> None:
        """关闭项目并通知所有订阅者清理。"""
        self.project_closed.emit()
