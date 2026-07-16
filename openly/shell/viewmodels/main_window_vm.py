"""主窗口 ViewModel —— 项目生命周期管理。

仅负责项目打开/关闭的状态管理和子模块初始化编排。
不持有任何 View 引用，不参与跨模块信号连线。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal

from openly.core.observable import Observable
from openly.shell.contracts.project_settings import ProjectSettings
from openly.share.Pathes import PATHES


class MainWindowViewModel(Observable):
    """主窗口 ViewModel —— 纯项目生命周期管理，不持有任何 View 引用。

    跨模块信号连线由 ``OpenLYApplication.__init__`` 负责。
    View 内部管理（LOGGER 桥接、进度条）由 ``MainWindowView`` 负责。
    """

    project_opened = Signal(ProjectSettings)
    project_closed = Signal()

    def __init__(self, container, parent=None) -> None:
        """初始化 ViewModel。

        Args:
            container: AppContainer，持有所有模块 Service。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self.container = container

    # ═══════════════════════════════════════════════════════
    # 项目生命周期
    # ═══════════════════════════════════════════════════════

    def open_project(self, project_dir: str) -> None:
        """打开项目并初始化所有子模块。

        加载项目设置、绑定路径，按顺序初始化各模块 Service。

        Args:
            project_dir: 项目目录路径。
        """
        project_path = str(Path(project_dir))
        self.container.bind_project(project_path)
        PATHES.set_project_dir(project_dir)

        c = self.container

        # 初始化数据集
        if c.dataset_service:
            c.dataset_service.on_project_loaded(c.proj_settings)
            c.dataset_service.refresh_dataset()

        # 初始化标注面板
        if c.annotation_service:
            c.annotation_service.on_project_loaded(c.proj_settings)

        # 初始化训练引擎
        if c.training_service:
            c.training_service.on_project_loaded(c.proj_settings)

        # 初始化实验列表
        if c.experiment_service:
            c.experiment_service.on_project_loaded(c.proj_settings)

        self.project_opened.emit(c.proj_settings)

    def close(self) -> None:
        """关闭项目并通知所有订阅者清理。"""
        self.project_closed.emit()
