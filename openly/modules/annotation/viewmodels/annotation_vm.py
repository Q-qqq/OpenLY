"""标注会话 ViewModel —— 管理 tool 生命周期、UI 状态和子 ViewModel。

遵循 MVVM 原则：
- 持有 ``_tool`` 引用，管理 tool 创建/切换/信号连接
- 通过 ``Observable.set_prop`` 暴露 UI 状态属性
- 持有子 ViewModel（FastSelect / Levels / PencilSet）
- 不持有任何 widget 引用
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.framework.dialogs import MessageDialog

from openly.modules.annotation.viewmodels.fast_select_vm import FastSelectViewModel
from openly.modules.annotation.viewmodels.levels_augment_vm import LevelsAugmentViewModel
from openly.modules.annotation.viewmodels.pencil_set_vm import PencilSetViewModel

from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.views.annotationtools import (
    AnnotationTool,
    DetectTool,
    SegmentTool,
    KeypointTool,
    ObbTool,
    ClassifyTool,
    FastSelectMixin,
    PencilMixin,
)

# ═══════════════════════════════════════════════════════
# Tool 类注册表
# ═══════════════════════════════════════════════════════

_TOOL_MAP: dict[str, type] = {
    "detect": DetectTool,
    "v5detect": DetectTool,
    "rt-detr": DetectTool,
    "segment": SegmentTool,
    "v5segment": SegmentTool,
    "obb": ObbTool,
    "pose": KeypointTool,
    "classify": ClassifyTool,
}


class AnnotationViewModel(Observable):
    """标注会话 ViewModel —— 管理 tool 生命周期与 UI 状态。

    继承 ``Observable``，通过 ``set_prop`` 管理以下属性：
    - annotation_mode: 当前标注操作模式 (AnnotationMode 枚举)
    - show_pred: 预测标签显示
    - show_true: 真实标签显示
    - class_names: 当前类别列表

    信号:
        label_changed: 标注变更 → DatasetViewModel.save_label
        classes_changed: 种类变更 → View 刷新类别列表
    """

    # ── 信号 ──
    label_changed = Signal(AnnotationInstances)
    classes_changed = Signal(list)
    tool_changed = Signal()         # Tool 创建/切换后发射，View 连接以更新 UI（set_tool_ui）
    clear_requested = Signal()      # 请求 View 清空画布
    canvas_update_requested = Signal()  # 请求 View 刷新画布（如种类切换后）
    image_selected = Signal(str, int)    # 图像选中 → (image_path, classify_cls)，View 加载图像并选种类

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化标注会话 ViewModel。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._tool: AnnotationTool | None = None
        self._class_names: list[str] = []

        # ── 子 ViewModel（预创建，供 View 层使用） ──
        self._fastselect_vm = FastSelectViewModel(self)
        self._levels_vm = LevelsAugmentViewModel(self)
        self._pencilset_vm = PencilSetViewModel(self)

    # ═══════════════════════════════════════════════════════
    # 子 ViewModel 访问
    # ═══════════════════════════════════════════════════════

    @property
    def fastselect_vm(self) -> FastSelectViewModel:
        """快速选区 ViewModel。"""
        return self._fastselect_vm

    @property
    def levels_vm(self) -> LevelsAugmentViewModel:
        """色阶增强 ViewModel。"""
        return self._levels_vm

    @property
    def pencilset_vm(self) -> PencilSetViewModel:
        """铅笔设置 ViewModel。"""
        return self._pencilset_vm

    # ═══════════════════════════════════════════════════════
    # Tool 访问
    # ═══════════════════════════════════════════════════════

    @property
    def tool(self) -> AnnotationTool | None:
        """当前活动的标注 Tool。"""
        return self._tool

    @property
    def is_fast_select_tool(self) -> bool:
        """当前 Tool 是否支持快速选区。"""
        return isinstance(self._tool, FastSelectMixin)

    @property
    def is_pencil_tool(self) -> bool:
        """当前 Tool 是否支持铅笔模式。"""
        return isinstance(self._tool, PencilMixin)

    @property
    def class_names(self) -> list[str]:
        """当前类别列表。"""
        return self._class_names

    # ═══════════════════════════════════════════════════════
    # Tool 生命周期
    # ═══════════════════════════════════════════════════════

    def create_tool(self, task: str, parent: QObject | None = None) -> AnnotationTool:
        """根据 task 创建对应的 Tool 并设入 VM。

        Args:
            task: 任务类型字符串（"detect" / "segment" / "obb" / "pose" / "classify" 等）。
            parent: Tool 的 Qt 父对象。

        Returns:
            新创建的 Tool 实例。
        """
        tool_cls = _TOOL_MAP.get(task, DetectTool)
        new_tool = tool_cls(parent)
        self.set_tool(new_tool)
        return new_tool

    def set_tool(self, tool: AnnotationTool) -> None:
        """替换当前 Tool。

        断开旧 Tool 的 label_changed，连接新 Tool 的信号。
        更新子 ViewModel 的 Mixin 引用。

        Args:
            tool: 新的 Tool 实例。
        """
        if self._tool is not None:
            try:
                self._tool.label_changed.disconnect(self.label_changed)
            except RuntimeError:
                pass

        self._tool = tool
        tool.label_changed.connect(self.label_changed)

        # 更新子 ViewModel 的 Mixin 引用
        if isinstance(tool, FastSelectMixin):
            self._fastselect_vm.set_mixin(tool)
        if isinstance(tool, PencilMixin):
            self._pencilset_vm.set_mixin(tool)
        # LevelsMixin 是所有 tool 都有的（通过 AnnotationTool 继承）
        self._levels_vm.set_mixin(tool)

        # 通知 View 更新状态
        self.set_prop("has_tool", True)
        if tool.class_names:
            self.set_prop("class_names", tool.class_names)

    # ═══════════════════════════════════════════════════════
    # 委托给 tool 的方法
    # ═══════════════════════════════════════════════════════

    def load_instances(
        self,
        true_instances: AnnotationInstances | None = None,
        pred_instances: AnnotationInstances | None = None,
    ) -> None:
        """加载标注实例到 Tool。

        Args:
            true_instances: 真实标注实例。
            pred_instances: 预测标注实例。
        """
        if self._tool is not None:
            self._tool.load_instances(true_instances, pred_instances)
        else:
            LOGGER.warning("load_instances 调用时 tool 未创建，标注实例未加载")

    def on_image_selected(
        self,
        true_instances: AnnotationInstances | None = None,
        pred_instances: AnnotationInstances | None = None,
    ) -> None:
        """图像选中回调 —— 加载标注实例并通知 View 加载图像。

        由 DatasetViewModel.selection_changed 信号直接连接，
        替代之前在 MainWindowView._wire_all 中的 lambda。

        Args:
            true_instances: 真实标注实例。
            pred_instances: 预测标注实例。
        """
        if true_instances is not None:
            self.load_instances(true_instances, pred_instances)
            self.image_selected.emit(true_instances.im_file, true_instances.classify_cls)

    def emit_change(self) -> None:
        """触发 Tool 标注变更信号。"""
        if self._tool is not None:
            self._tool.emit_change()
        else:
            LOGGER.warning("emit_change 调用时 tool 未创建，标注变更信号未发射")

    # ── 状态切换 ──────────────────────────────────────────

    def set_annotation_mode(self, mode: AnnotationMode) -> None:
        """设置标注操作模式。

        Args:
            mode: 目标标注模式 (DISABLED / EDIT / CREATE)。
        """
        if self._tool is None:
            LOGGER.warning("set_annotation_mode 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return
        class_names = self._tool.class_names
        if not class_names:
            LOGGER.warning("set_annotation_mode 调用时 class_names 为空")
            MessageDialog.warning(self.parent(), "操作失败", "当前项目没有类别，无法进入标注模式")
            return
        self._tool.mode = mode
        self.set_prop("annotation_mode", self._tool.mode)

    def toggle_show_pred(self) -> None:
        """切换预测显示。"""
        if self._tool is None:
            LOGGER.warning("toggle_show_pred 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return
        self._tool.show_pred = not self._tool.show_pred
        self.set_prop("show_pred", self._tool.show_pred)

    def toggle_show_true(self) -> None:
        """切换真实标签显示。"""
        if self._tool is None:
            LOGGER.warning("toggle_show_true 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return
        self._tool.show_true = not self._tool.show_true
        self.set_prop("show_true", self._tool.show_true)

    def activate_pen(self) -> None:
        """激活钢笔模式。"""
        if self._tool is None:
            LOGGER.warning("activate_pen 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return
        if not hasattr(self._tool, 'openPen'):
            LOGGER.warning(f"activate_pen 调用失败，当前任务类型不支持钢笔模式 task={self._tool.task}")
            MessageDialog.warning(self.parent(), "操作失败", "当前任务类型不支持钢笔模式")
            return
        self._tool.openPen()
        self.set_prop("pen_active", True)
        self.set_prop("pencil_active", False)

    def activate_pencil(self) -> None:
        """激活铅笔模式。"""
        if self._tool is None:
            LOGGER.warning("activate_pencil 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return
        if not hasattr(self._tool, 'openPencil'):
            LOGGER.warning(f"activate_pencil 调用失败，当前任务类型不支持铅笔模式 task={self._tool.task}")
            MessageDialog.warning(self.parent(), "操作失败", "当前任务类型不支持铅笔模式")
            return
        self._tool.openPencil()
        self.set_prop("pen_active", False)
        self.set_prop("pencil_active", True)

    # ── 种类选择 ──────────────────────────────────────────

    def on_class_selected(self, cls: int) -> None:
        """响应种类选中，同步到当前 Tool 并刷新画布。

        Args:
            cls: 种类索引。
        """
        if self._tool is not None:
            self._tool.set_cls(cls)
            self.canvas_update_requested.emit()
        else:
            LOGGER.warning(f"on_class_selected 调用时 tool 未创建 cls={cls}，种类未设置")

    # ═══════════════════════════════════════════════════════
    # 数据转换
    # ═══════════════════════════════════════════════════════

    def pred_to_true(
        self,
        img_shape: tuple[int, int] | None = None,
    ) -> None:
        """将预测实例转为真实实例。

        Args:
            img_shape: 图像尺寸 (height, width)。
        """
        if self._tool is None:
            LOGGER.warning("pred_to_true 调用时 tool 未创建")
            return
        pred_instances = self._tool.pred_instances
        if pred_instances is None:
            LOGGER.warning("pred_to_true 调用时 pred_instances 为空，无需转换")
            MessageDialog.warning(self.parent(), "操作失败", "没有预测标签可转换为真实标签")
            return
        if img_shape and img_shape[0] > 0:
            pred_instances.ori_shape = img_shape
        self.load_instances(true_instances=pred_instances, pred_instances=None)

    # ═══════════════════════════════════════════════════════
    # 初始化 / 重置
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, task: str) -> None:
        """项目打开时初始化标注会话。

        先通知 View 清空画布，再清空 VM 状态并创建 Tool，
        最后发射 ``tool_changed`` 通知 View 更新 UI。

        Args:
            task: 任务类型字符串（"detect" / "segment" / "obb" / "pose" / "classify"）。
        """
        self.clear_requested.emit()
        self.clear()
        self.create_tool(task)
        self.tool_changed.emit()

    def reset_tool(self) -> None:
        """重置当前 Tool 状态。"""
        if self._tool is not None:
            self._tool.on_init()
        else:
            LOGGER.warning("reset_tool 调用时 tool 未创建，跳过重置")

    def clear(self) -> None:
        """清空 VM 状态（tool、子 VM、属性）。"""
        if self._tool is not None:
            try:
                self._tool.label_changed.disconnect(self.label_changed)
            except RuntimeError:
                pass
        self._tool = None

        # 重置子 ViewModel
        self._fastselect_vm.cancel()
        self._levels_vm.reset_levels()
        self._levels_vm._mixin_tool = None

        # 重置属性（class_names 是项目级数据，不随 tool 重置清除）
        self.set_prop("has_tool", False)
        self.set_prop("annotation_mode", AnnotationMode.DISABLED)
        self.set_prop("show_pred", False)
        self.set_prop("show_true", True)

    # ═══════════════════════════════════════════════════════
    # 种类变更处理
    # ═══════════════════════════════════════════════════════

    def on_classes_changed(self, names: list[str]) -> None:
        """接收 DatasetViewModel 种类变更，更新内部状态并发射信号通知 View。

        Args:
            names: 新的种类名称列表。
        """
        self.set_prop("class_names", names)
        self.classes_changed.emit(names)
