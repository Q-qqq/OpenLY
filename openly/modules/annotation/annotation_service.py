"""标注模块服务 —— 封装标注所有内部组件。

对外唯一接口。外部代码只与 ``AnnotationService`` 交互，不感知内部
``AnnotationPanel`` 等细节。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.modules.annotation.views.annotation_panel import AnnotationPanel


class AnnotationService(QObject):
    """标注模块对外接口。

    封装标注面板的所有内部组件。
    外部通过信号接收事件通知，通过方法执行操作。
    """

    paint_mode_changed = Signal(str)

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._proj_settings = proj_settings
        self._exp_settings = exp_settings

        self._panel: AnnotationPanel | None = None

    # ── Panel 创建 ──

    def create_panel(self, parent: QWidget | None = None) -> AnnotationPanel:
        """创建标注面板，返回完整连线的 QWidget。"""
        self._panel = AnnotationPanel(parent=parent)
        return self._panel

    # ── 接收 DatasetService 状态变更 → 刷新显示 ──

    def _on_categories_changed(
        self, names: list[str], colors: dict[str, object]
    ) -> None:
        """DatasetService 类别状态变更 → 刷新 Panel 显示。"""
        if self._panel:
            self._panel.refresh_class_list(names, colors)

    def set_class_names(self, names: list[str]) -> None:
        """外部设置类别列表。"""
        if self._panel:
            self._panel.refresh_class_list(names, {})

    # ── 对外方法 ──

    def bind_dataset_service(self, dataset_service) -> None:
        """绑定 DatasetService，连接 Panel.label_changed → DatasetService.save_label。"""
        if self._panel is not None:
            self._panel.label_changed.connect(dataset_service.save_label)

    def set_label_by_task(self, task: str) -> None:
        """按任务类型切换 Tool。"""
        if self._panel is not None:
            self._panel.create_tool(task)

    def load_image(self, image_path: str) -> None:
        """加载图像到画布。"""
        if self._panel:
            self._panel.load_image(image_path)

    def clear(self) -> None:
        """清空画布。"""
        if self._panel:
            self._panel.clear()

    def on_tip(self, tip: str) -> None:
        """接收外部提示信息并显示在画布上。"""
        if self._panel and self._panel.img_label and hasattr(self._panel.img_label, 'addTip'):
            self._panel.img_label.addTip(tip)

    # ── 内部访问器 ──

    @property
    def panel(self) -> AnnotationPanel | None:
        return self._panel
