"""数据集模块服务 —— 封装数据集所有内部组件。

对外唯一接口。外部代码只与 ``DatasetService`` 交互，不感知内部
``ImageDatabase`` / ``DatasetModel`` / ``DatasetViewModel`` 等细节。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.base_service import BaseService
from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views.dataset_view import DatasetView

if TYPE_CHECKING:
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances
    from openly.shell.contracts.project_settings import ProjectSettings

logger = logging.getLogger(__name__)


class DatasetService(BaseService):
    """数据集模块对外接口。"""

    # ── 对外信号 ──
    classes_changed = Signal(list)  # names: list[str]

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = DatasetModel()
        self._vm = DatasetViewModel(self._model)
        self._dataset_view = DatasetView(self._vm)

        # ── 种类变更由 ClassManagerView 触发时，同步发射 classes_changed ──
        self._vm.classes_changed.connect(self._emit_classes_changed)

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def initial(self, project_settings: ProjectSettings) -> None:
        """按项目设置初始化数据集。

        VM 完成 Model 初始化后发射 ``project_initialized`` 和 ``classes_changed``，
        View 自动响应刷新 UI，Service 通过已连接的 ``classes_changed`` 中继对外通知。

        Args:
            project_settings: 项目设置数据对象。
        """
        project_path = str(Path(project_settings.name))
        init_task = str(project_settings.task)
        self._vm.init_project(project_path, init_task)

    def set_experiment(self, experiment_path: str) -> None:
        """设置当前实验路径并初始化混淆矩阵。

        VM 完成 Model 设置后发射 ``experiment_set``，View 自动刷新混淆矩阵选项。

        Args:
            experiment_path: 实验目录路径。
        """
        self._vm.set_experiment(experiment_path)


    # ═══════════════════════════════════════════════════════
    # 种类查询
    # ═══════════════════════════════════════════════════════

    def get_class_names(self) -> list[str]:
        """获取当前种类名称列表。"""
        return list(self._model.classes)

    def _emit_classes_changed(self, names: list[str]) -> None:
        """中继 ViewModel.classes_changed → Service.classes_changed。"""
        self.classes_changed.emit(names)

    # ═══════════════════════════════════════════════════════
    # 视图
    # ═══════════════════════════════════════════════════════

    def get_widget(self) -> QWidget:
        """返回 DatasetView 的根 widget，供 shell 嵌入主窗口布局。"""
        return self._dataset_view.widget

    def refresh_dataset(self) -> None:
        """刷新数据集视图的筛选结果。"""
        self._vm.refresh()

    # ═══════════════════════════════════════════════════════
    # 标注保存
    # ═══════════════════════════════════════════════════════

    def save_label(self, instances: AnnotationInstances) -> None:
        """接收标注变更数据并委托 DatasetModel 保存标签。

        Args:
            instances: 由 AnnotationTool.emit_change 发射的 AnnotationInstances。
        """
        try:
            self._model.Save_label(instances)
        except Exception:
            logger.exception("保存标签失败: %s", instances.im_file)


