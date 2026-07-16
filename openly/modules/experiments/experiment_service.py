"""实验模块服务 —— 管理 ExperimentViewModel/View 生命周期。

通过 ``initial(project_settings)`` 绑定项目上下文，实验列表
通过扫描项目目录下 ``experiments/`` 文件夹获取。

外部代码通过 ``_vm`` 属性直接访问 ViewModel 进行 CRUD 操作。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.base_service import BaseService
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
from openly.modules.experiments.views.experiment_view import ExperimentView

if TYPE_CHECKING:
    from openly.shell.contracts.project_settings import ProjectSettings


class ExperimentService(BaseService):
    """实验模块服务 —— 管理 VM/View 生命周期和信号转发。

    Signals:
        experiment_changed: 切换到新实验时发射（携带实验设置）。
    """

    experiment_changed = Signal(ExperimentSettings)

    def __init__(
        self,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = ExperimentViewModel(parent)
        self._view = ExperimentView(self._vm, parent)

        # VM → Service 信号转发
        self._vm.experiment_selected.connect(self.experiment_changed)

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, project_settings: ProjectSettings) -> None:
        """按项目设置初始化实验模块。

        扫描 ``{project_path}/experiments/`` 目录获取实验列表。

        Args:
            project_settings: 项目设置数据对象。
        """
        self._vm.on_project_loaded(project_settings.name)

    # ═══════════════════════════════════════════════════════
    # View
    # ═══════════════════════════════════════════════════════

    def get_widget(self) -> QWidget:
        """返回实验列表面板的根控件。"""
        return self._view.widget
