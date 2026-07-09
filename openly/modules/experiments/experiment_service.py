"""实验模块服务 —— 管理 ExperimentViewModel/View 生命周期。

通过 ``init_project(project_path)`` 绑定项目上下文，实验列表
通过扫描项目目录下 ``experiments/`` 文件夹获取。

外部代码通过 ``_vm`` 属性直接访问 ViewModel 进行 CRUD 操作。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
from openly.modules.experiments.views.experiment_view import ExperimentView


class ExperimentService(QObject):
    """实验模块服务 —— 管理 VM/View 生命周期和信号转发。

    Signals:
        experiment_changed: 切换到新实验时发射（携带实验名称）。
    """

    experiment_changed = Signal(str)

    def __init__(
        self,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = ExperimentViewModel(parent)
        self._view = ExperimentView(self._vm, parent)

        # View → Service 信号转发
        self._view.experiment_selected.connect(self.experiment_changed)

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def init_project(self, project_path: str) -> None:
        """绑定项目上下文（切换到新项目时调用）。

        扫描 ``{project_path}/experiments/`` 目录获取实验列表。

        Args:
            project_path: 项目根目录路径。
        """
        self._vm.init_project(project_path)

    # ═══════════════════════════════════════════════════════
    # View
    # ═══════════════════════════════════════════════════════

    def get_experiment_view(self) -> QWidget:
        """返回实验列表面板的根控件。"""
        return self._view.widget
