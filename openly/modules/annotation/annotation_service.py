"""标注模块服务 —— 封装标注所有内部组件。

对外唯一接口。外部代码只与 ``AnnotationService`` 交互，不感知内部
``AnnotationPanel`` 等细节。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from openly.core.base_service import BaseService
from openly.modules.annotation.views.annotation_panel import AnnotationPanel
from openly.share import logger

if TYPE_CHECKING:
    from openly.shell.contracts.project_settings import ProjectSettings


class AnnotationService(BaseService):
    """标注模块对外接口。

    封装标注面板的所有内部组件。
    外部通过信号接收事件通知，通过方法执行操作。
    """

    paint_mode_changed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

        # 标注面板在构造时即创建
        self._panel = AnnotationPanel()

    # ── Panel 管理 ──

    def get_widget(self) -> AnnotationPanel:
        """返回标注面板 QWidget。"""
        return self._panel

    # ── 接收 DatasetService 状态变更 → 刷新显示 ──

    def _on_classes_changed(self, names: list[str]) -> None:
        """DatasetService 种类状态变更 → 刷新 Panel 显示。"""
        self._panel.refresh_class_list(names)

    def set_class_names(self, names: list[str]) -> None:
        """外部设置类别列表。"""
        self._panel.refresh_class_list(names)

    # ── 对外方法 ──

    def initial(self, project_settings: ProjectSettings) -> None:
        """按项目设置初始化标注面板。

        Args:
            project_settings: 项目设置数据对象。
        """
        task = str(project_settings.task)
        logger.info("标注模块初始化，任务类型=%s", task)
        self.clear()
        self._panel.create_tool(task)

    def bind_dataset_service(self, dataset_service) -> None:
        """绑定 DatasetService，连接 Panel.label_changed → DatasetService.save_label。"""
        self._panel.label_changed.connect(dataset_service.save_label)

    def set_label_by_task(self, task: str) -> None:
        """按任务类型切换 Tool。"""
        self._panel.create_tool(task)

    def load_image(self, image_path: str) -> None:
        """加载图像到画布。"""
        self._panel.load_image(image_path)

    def clear(self) -> None:
        """清空画布。"""
        self._panel.clear()

    def reset_tool(self) -> None:
        """重置当前 Tool 状态，不清空图像。"""
        self._panel.reset_tool()

    # ── 内部访问器 ──

    @property
    def panel(self) -> AnnotationPanel:
        return self._panel
