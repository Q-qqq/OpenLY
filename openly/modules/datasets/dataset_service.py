"""数据集模块服务 —— 封装数据集所有内部组件。

对外唯一接口。外部代码只与 ``DatasetService`` 交互，不感知内部
``ImageDatabase`` / ``DatasetModel`` / ``DatasetViewModel`` 等细节。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget

from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views.dataset_view import DatasetView
from openly.ui.widgets.geometry import generate_distinct_colors

if TYPE_CHECKING:
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances

logger = logging.getLogger(__name__)


class DatasetService(QObject):
    """数据集模块对外接口。"""

    # ── 对外信号 ──
    classes_changed = Signal(list, object)  # names: list[str], colors: dict[str, QColor]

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

    def init_project(self, project_path: str, init_task: str) -> None:
        """初始化项目数据集。

        级联初始化：View → ViewModel → Model。
        Service 只调 View，下层由各层自行委托。

        Args:
            project_path: 项目根路径。
            init_task: 任务类型（"detect" | "segment" | "pose" | "obb" | "classify"）。
        """
        project_path = str(Path(project_path))
        self._dataset_view.init_project(project_path, init_task)

        # ── 发射初始状态（级联调用已同步完成 Model 初始化）──
        self._emit_classes_changed()

    def set_experiment(self, experiment_path: str) -> None:
        """设置当前实验路径并初始化混淆矩阵。

        级联初始化：View → ViewModel → Model。

        Args:
            experiment_path: 实验目录路径。
        """
        self._dataset_view.set_experiment(experiment_path)


    # ═══════════════════════════════════════════════════════
    # 种类查询
    # ═══════════════════════════════════════════════════════

    def get_class_names(self) -> list[str]:
        """获取当前种类名称列表。"""
        return list(self._model.classes)

    def _emit_classes_changed(self) -> None:
        """发射全量种类状态变更信号。

        由 init_project 初始调用，后续由 ViewModel.classes_changed 触发。
        """
        names = list(self._model.classes)
        n = max(len(names), 1)
        rgb_list = generate_distinct_colors(n)
        colors: dict[str, QColor] = {}
        for i, name in enumerate(names):
            r, g, b = rgb_list[i]
            colors[name] = QColor(r, g, b)
        self.classes_changed.emit(names, colors)

    # ═══════════════════════════════════════════════════════
    # 视图
    # ═══════════════════════════════════════════════════════

    def get_dataset_view(self) -> QWidget:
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


