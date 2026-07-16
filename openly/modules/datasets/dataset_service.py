"""数据集模块服务 —— 封装数据集所有内部组件。

对外唯一接口。外部代码只与 ``DatasetService`` 交互，不感知内部
``ImageDatabase`` / ``DatasetModel`` / ``DatasetViewModel`` 等细节。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.base_service import BaseService
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views.dataset_view import DatasetView
from openly.share import LOGGER

if TYPE_CHECKING:
    from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
    from openly.shell.contracts.project_settings import ProjectSettings
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class DatasetService(BaseService):
    """数据集模块对外接口。"""

    # ── 对外信号 ──
    classes_changed = Signal(list[str])  # names: list[str]

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._vm = DatasetViewModel(parent=self)
        self._dataset_view = DatasetView(self._vm)

        # ── 种类变更由 ClassManagerView 触发时，同步发射 classes_changed ──
        self._vm.classes_changed.connect(self.classes_changed)

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, project_settings: ProjectSettings) -> None:
        """按项目设置初始化数据集。

        VM 完成 Model 初始化后发射 ``project_loaded`` 和 ``classes_changed``，
        View 自动响应刷新 UI，Service 通过已连接的 ``classes_changed`` 中继对外通知。

        Args:
            project_settings: 项目设置数据对象。
        """
        task = str(project_settings.task)
        self._vm.on_project_loaded(task)

    def on_experiment_loaded(self, experiment_settings: ExperimentSettings) -> None:
        """初始化实验混淆矩阵。

        VM 完成 Model 设置后发射 ``experiment_loaded``，View 自动刷新混淆矩阵选项。
        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。

        Args:
            experiment_settings: 实验设置数据对象。
        """
        self._vm.on_experiment_loaded()

    # ═══════════════════════════════════════════════════════
    # 视图
    # ═══════════════════════════════════════════════════════

    def get_widget(self) -> QWidget:
        """返回 DatasetView 的根 widget，供 shell 嵌入主窗口布局。"""
        return self._dataset_view.widget

    def refresh_dataset(self) -> None:
        """强制刷新数据集筛选结果。"""
        self._vm.refresh()

    # ═══════════════════════════════════════════════════════
    # 标注保存
    # ═══════════════════════════════════════════════════════

    def on_annotation_changed(self, instances: AnnotationInstances) -> None:
        """接收标注变更数据并委托 ViewModel 保存标签。

        Args:
            instances: 由 AnnotationTool.emit_change 发射的 AnnotationInstances。
        """
        try:
            self._vm.save_label(instances)
        except Exception:
            LOGGER.exception("保存标签失败: %s", instances.im_file)


