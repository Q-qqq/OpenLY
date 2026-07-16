"""标注模块服务 —— 封装标注所有内部组件。

对外唯一接口。外部代码只与 ``AnnotationService`` 交互，不感知内部
``AnnotationPanel`` 等细节。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal

from openly.core.base_service import BaseService
from openly.modules.annotation.views.annotation_panel import AnnotationPanel
from openly.share import LOGGER

if TYPE_CHECKING:
    from openly.shell.contracts.project_settings import ProjectSettings


class AnnotationService(BaseService):
    """标注模块对外接口。

    封装标注面板的所有内部组件。
    外部通过信号接收事件通知，通过方法执行操作。
    """

    label_changed = Signal(object)  # 标注数据变更 → 外部保存

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

        # 标注面板在构造时即创建
        self._panel = AnnotationPanel()

        # 转发 Panel 内部信号
        self._panel.label_changed.connect(self.label_changed)


    def on_project_loaded(self, project_settings: ProjectSettings) -> None:
        """按项目设置初始化标注面板。

        Args:
            project_settings: 项目设置数据对象。
        """
        task = str(project_settings.task)
        LOGGER.info("标注模块初始化，任务类型=%s", task)
        self._panel.clear()
        self._panel.create_tool(task)

    # ── Panel 管理 ──

    def get_widget(self) -> AnnotationPanel:
        """返回标注面板 QWidget。"""
        return self._panel


    # ── 对外方法 ──
    def on_task_changed(self, task: str) -> None:
        """任务类型变更 → 切换 Tool。"""
        self._panel.create_tool(task)

    def on_select_image_changed(self, image_path: str) -> None:
        """选中图像变更 → 加载到画布。"""
        self._panel.load_image(image_path)

    def on_classes_changed(self, names: list[str]) -> None:
        """DatasetService 种类状态变更 → 刷新 Panel 显示。"""
        self._panel.refresh_class_list(names)
        


