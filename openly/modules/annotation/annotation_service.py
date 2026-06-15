"""标注模块服务 —— 封装标注所有内部组件。

对外唯一接口。外部代码只与 ``AnnotationService`` 交互，不感知内部
``PainterModel`` / ``PainterViewModel`` / ``ClassesViewModel`` / ``AnnotationPanel`` 等细节。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, QTimer
from PySide6.QtWidgets import QWidget

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.modules.annotation.models.painter_model import PainterModel
from openly.modules.annotation.viewmodels.painter_vm import PainterViewModel
from openly.modules.annotation.viewmodels.classes_vm import ClassesViewModel
from openly.modules.annotation.views.annotation_panel import AnnotationPanel


class AnnotationService(QObject):
    """标注模块对外接口。

    封装标注面板、画笔工具、类别管理的所有内部组件。
    外部通过信号接收事件通知，通过方法执行操作。

    Signals:
        class_added: 类别新增 → name, color
        class_removed: 类别删除 → name
        class_renamed: 类别重命名 → old_name, new_name
        class_reordered: 类别排序 → from_idx, to_idx
        class_inserted: 类别插入 → idx, name
        paint_mode_changed: 画笔模式变更 → mode_name
    """

    # ── 对外信号（从内部 ClassesViewModel 转发） ──
    class_added = Signal(str, object)        # name, QColor
    class_removed = Signal(str)              # name
    class_renamed = Signal(str, str)         # old_name, new_name
    class_reordered = Signal(int, int)       # from_idx, to_idx
    class_inserted = Signal(int, str)        # idx, name
    paint_mode_changed = Signal(str)         # mode_name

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
        self._classes_vm: ClassesViewModel | None = None
        self._panel: AnnotationPanel | None = None

    # ── Panel 创建 ──

    def create_panel(self, parent: QWidget | None = None) -> AnnotationPanel:
        """创建标注面板，返回完整连线的 QWidget。

        内部创建 PainterModel、PainterViewModel、ClassesViewModel，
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

        self._classes_vm = ClassesViewModel(parent)

        self._panel = AnnotationPanel(
            painter_vm=self._painter_vm,
            classes_vm=self._classes_vm,
            parent=parent,
        )

        # ── 内部信号转发到 Service 信号 ──
        self._classes_vm.class_added.connect(self.class_added)
        self._classes_vm.class_removed.connect(self.class_removed)
        self._classes_vm.class_renamed.connect(self.class_renamed)
        self._classes_vm.class_reordered.connect(self.class_reordered)
        self._classes_vm.class_inserted.connect(self.class_inserted)

        return self._panel

    # ── 对外方法 ──

    def set_class_names(self, names: list[str]) -> None:
        """外部设置类别列表（项目打开时调用）。"""
        if self._classes_vm:
            self._classes_vm.set_class_names(names)

    def set_label_by_task(self, task: str) -> None:
        """按任务类型切换标签控件。"""
        if self._panel:
            self._panel.set_label_by_task(task)

    def load_image(self, img_info: dict, true_label: dict | None = None) -> None:
        """加载图像和标签到画布。"""
        if self._panel:
            self._panel.load_image(img_info, true_label)

    def update_img_info(self, img_info: dict) -> None:
        """仅更新图像元信息。"""
        if self._panel:
            self._panel.update_img_info(img_info)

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
