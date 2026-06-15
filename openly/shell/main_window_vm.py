"""主窗口 ViewModel —— 应用连线中心。

替代 ``APP.Make.trainM.Ui_Train`` (~500行)。
跨模块连线已移至 ``application.py`` 通过 Service 完成，
此处仅保留少量 View 层自身的信号连接。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.shell._container import AppContainer


class MainWindowViewModel(Observable):
    """主窗口的 ViewModel —— 持有 View 引用和菜单 ViewModel。

    跨模块连线已由 ``OpenLYApplication._wire_all()`` 通过 Service 处理，
    此处不再直接持有子 ViewModel/Model 引用。
    """

    project_opened = Signal(str)
    project_closed = Signal()

    def __init__(
        self,
        container: AppContainer,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self._ui = None

        # ── 菜单 ViewModel（暂未封装 Service） ──
        self.menu_vm = None

        # ── View 引用（过渡期保留，由 application.py 填充） ──
        self.annotation_panel = None
        self.canvas_view = None
        self.experiment_view = None
        self.sift_view = None
        self.run_view = None

    def set_ui(self, ui) -> None:
        """注入 Qt Designer 生成的 UI 对象。"""
        self._ui = ui

    # ═══════════════════════════════════════════════════════
    # 跨模块信号连接（精简版 —— 大部分已移至 application.py）
    # ═══════════════════════════════════════════════════════

    def _wire_signals(self) -> None:
        """连接 View 层自身的信号。

        跨模块业务连线已移至 ``OpenLYApplication._wire_all()``，
        通过 Service 之间直接连线完成。此处仅保留少量 View ↔ View 信号。
        """
        ui = self._ui
        if ui is None:
            return

        # ── 实验 View ↔ 内部信号（ExperimentView 内部已自行连接） ──
        # 保留：实验选中后触发切换（ExperimentView → 自身 VM）
        if self.experiment_view:
            c = self.container
            if c.experiment_service and hasattr(c.experiment_service, '_vm'):
                exp_vm = c.experiment_service._vm
                self.experiment_view.experiment_selected.connect(
                    exp_vm.switch_experiment
                )

        # ── 筛选 View 信号 ──
        if self.sift_view:
            c = self.container
            if c.dataset_service and hasattr(c.dataset_service, '_sift_vm'):
                sift_vm = c.dataset_service._sift_vm
                if hasattr(sift_vm, 'filter_changed') and hasattr(self.sift_view, '_on_filter_changed'):
                    sift_vm.filter_changed.connect(self.sift_view._on_filter_changed)

        # ── RunView 进度 → QProgressBar ──
        if self.run_view and hasattr(ui, 'ProgressBar'):
            if hasattr(self.run_view, 'progress_updated'):
                self.run_view.progress_updated.connect(self._on_progress_updated)

    # ═══════════════════════════════════════════════════════
    # 项目生命周期
    # ═══════════════════════════════════════════════════════

    def open_project(self, project_path: str) -> None:
        """打开项目并初始化所有子模块。"""
        project_path = str(Path(project_path))
        self.container.bind_project(project_path)

        c = self.container

        # 初始化数据集
        if c.dataset_service:
            c.dataset_service.init_project(project_path)

        # 初始化筛选
        if c.dataset_service:
            c.dataset_service.refresh_sift()

        # 初始化标注面板
        if c.annotation_service and self.annotation_panel:
            task = c.proj_settings.init_task
            c.annotation_service.set_label_by_task(task)

        # 初始化类别列表
        if c.annotation_service and c.dataset_service:
            class_names = c.dataset_service.get_class_names()
            c.annotation_service.set_class_names(class_names)

        # 初始化训练引擎
        if c.training_service:
            ds_model = c.dataset_service.model if c.dataset_service else None
            c.training_service.initialize(ds_model)

        self.project_opened.emit(project_path)

    def close(self) -> None:
        """关闭项目并清理。"""
        self.project_closed.emit()

    # ═══════════════════════════════════════════════════════

    def _on_progress_updated(self, value: int, fmt: str) -> None:
        """RunView 进度更新 → QProgressBar。"""
        ui = self._ui
        if ui and hasattr(ui, 'ProgressBar'):
            if value > 0:
                ui.ProgressBar.setValue(value)
            ui.ProgressBar.setFormat(fmt)
