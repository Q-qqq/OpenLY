"""标注模块服务 —— 封装标注所有内部组件。

对外唯一接口。外部代码只与 ``AnnotationService`` 交互，不感知内部
``PainterModel`` / ``PainterViewModel`` / ``AnnotationPanel`` 等细节。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, QTimer
from PySide6.QtWidgets import QWidget

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.modules.annotation.models.painter_model import PainterModel
from openly.modules.annotation.viewmodels.painter_vm import PainterViewModel
from openly.modules.annotation.views.annotation_panel import AnnotationPanel


class AnnotationService(QObject):
    """标注模块对外接口。

    封装标注面板、画笔工具的所有内部组件。
    外部通过信号接收事件通知，通过方法执行操作。

    Signals:
        paint_mode_changed: 画笔模式变更 → mode_name
    """

    paint_mode_changed = Signal(str)  # mode_name

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._proj_settings = proj_settings
        self._exp_settings = exp_settings

        # 内部组件（延迟创建）
        self._painter_model: PainterModel | None = None
        self._painter_vm: PainterViewModel | None = None
        self._panel: AnnotationPanel | None = None

    # ── Panel 创建 ──

    def create_panel(self, parent: QWidget | None = None) -> AnnotationPanel:
        """创建标注面板，返回完整连线的 QWidget。

        内部创建 PainterModel、PainterViewModel，
        并完成所有信号连线。工具对话框由 Panel 内部懒创建。

        这是标注模块对外的唯一入口。
        """
        self._painter_model = PainterModel(self._exp_settings)

        self._painter_vm = PainterViewModel(
            self._proj_settings,
            self._exp_settings,
            self._painter_model,
            parent,
        )

        self._panel = AnnotationPanel(
            painter_vm=self._painter_vm,
            parent=parent,
        )

        return self._panel

    # ── 接收 DatasetService 状态变更 → 刷新显示 ──

    def _on_categories_changed(
        self, names: list[str], colors: dict[str, object]
    ) -> None:
        """DatasetService 类别状态变更 → 刷新 Panel 显示。"""
        if self._panel:
            self._panel.refresh_class_list(names, colors)

    def set_class_names(self, names: list[str]) -> None:
        """外部设置类别列表（项目打开时由 shell 调用）。"""
        if self._panel:
            self._panel.refresh_class_list(names, {})

    # ── 对外方法 ──

    def set_label_by_task(self, task: str) -> None:
        """按任务类型切换 Tool（由 VM 管理）。"""
        if self._painter_vm is not None:
            self._painter_vm.create_tool(task, self._panel)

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

    # ── 内部访问器（仅供 shell 过渡期使用，后续移除） ──

    @property
    def panel(self) -> AnnotationPanel | None:
        return self._panel
