"""训练模块服务 —— 封装训练所有内部组件。

对外唯一接口。外部代码只与 ``TrainingService`` 交互，不感知内部
``YoloModel`` / ``TrainingViewModel`` 等细节。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.base_service import BaseService
from openly.modules.training.viewmodels.training_vm import TrainingViewModel
from openly.modules.training.views.train_view import TrainView

if TYPE_CHECKING:
    from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
    from openly.shell.contracts.project_settings import ProjectSettings


class TrainingService(BaseService):
    """训练模块对外接口。

    封装 YOLO/RTDETR 模型的训练、验证、预测、导出全流程。

    Signals:
        training_started: 训练已开始
        training_finished: 训练已完成
        progress_updated: 进度更新 → current, total, remaining_time
    """

    # ── 对外信号 ──
    progress_updated = Signal(int, int, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

        # ── 内部组件（VM / View 在构造时创建） ──
        self._vm = TrainingViewModel(parent=self)
        self._view = TrainView(self._vm)

        # ── VM → Service 信号转发 ──
        self._vm.progress_updated.connect(self.progress_updated)

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, project_settings: ProjectSettings) -> None:
        """按项目设置初始化训练引擎。

        TrainingViewModel 在内部根据 task 自动创建 YoloModel。

        Args:
            project_settings: 项目设置数据对象。
        """
        task = str(project_settings.task)
        self._vm.on_project_loaded(task)

    def on_experiment_loaded(self, experiment_settings: ExperimentSettings) -> None:
        """加载当前实验的历史指标数据。

        Args:
            experiment_settings: 实验设置数据对象。
        """
        self._vm.on_experiment_loaded(level=experiment_settings.level)

    # ═══════════════════════════════════════════════════════
    # View
    # ═══════════════════════════════════════════════════════

    def get_widget(self) -> QWidget:
        """返回指标面板根控件，供 shell 嵌入主窗口布局。"""
        return self._view

    def create_run_view(self, parent: QWidget | None = None):
        """创建运行日志面板 View 实例。

        Args:
            parent: 父 widget。

        Returns:
            新创建的 RunView 实例。
        """
        from openly.modules.training.views.run_view import RunView
        return RunView(parent)

    def create_train_view(self, parent: QWidget | None = None) -> QWidget:
        """返回指标面板 View（已在构造时创建）。

        Args:
            parent: 父 widget（用于 Qt 父子关系）。

        Returns:
            TrainView 实例。
        """
        if parent is not None:
            self._view.setParent(parent)
        return self._view

