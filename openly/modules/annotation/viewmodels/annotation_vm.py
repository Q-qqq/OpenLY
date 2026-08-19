"""标注会话 ViewModel —— 管理 tool 生命周期和 UI 状态。

遵循 MVVM 原则：
- 持有 ``_tool`` 引用，管理 tool 创建/切换/信号连接
- 通过 ``Observable.set_prop`` 暴露 UI 状态属性
- Tool 能力通过 ``tool.has_plugin()`` 检测
- 不持有任何 widget 引用
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.framework.dialogs import MessageDialog

from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.views.annotationtools import (
    AnnotationTool,
    DetectTool,
    SegmentTool,
    SemanticTool,
    KeypointTool,
    ObbTool,
    ClassifyTool,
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
    "semantic": SemanticTool,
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
    class_selection_changed = Signal(int)  # 请求 View 更新类别选中高亮（VM 侧修正选中时）

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化标注会话 ViewModel。

        Args:
            parent: Qt 父对象，可为 None。
        """
        super().__init__(parent)
        self._tool: AnnotationTool | None = None
        self._class_names: list[str] = []
        self._task: str = ""  # 当前任务类型（on_project_loaded 时设置）

    # ═══════════════════════════════════════════════════════
    # Tool 访问
    # ═══════════════════════════════════════════════════════

    @property
    def tool(self) -> AnnotationTool | None:
        """当前活动的标注 Tool。"""
        return self._tool

    @property
    def is_fast_select_tool(self) -> bool:
        """当前 Tool 是否支持快速选区（通过插件检测）。"""
        return self._tool is not None and self._tool.has_plugin("fast_select")

    @property
    def is_pencil_tool(self) -> bool:
        """当前 Tool 是否支持铅笔模式（通过插件检测）。"""
        return self._tool is not None and self._tool.has_plugin("pencil")

    @property
    def class_names(self) -> list[str]:
        """当前类别列表。"""
        return self._class_names

    @property
    def is_semantic_task(self) -> bool:
        """当前项目是否为语义分割任务。"""
        return self._task == "semantic"

    def get_disabled_class_indices(self) -> set[int]:
        """返回类别列表中禁用的索引集合。

        语义分割的 background（索引 0）不可选中（由用户标注未覆盖区域决定）。

        Returns:
            禁用的类别索引集合。
        """
        return {0} if self.is_semantic_task else set()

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
        插件已由 Tool.__init__ 自动创建和绑定，无需额外操作。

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
            LOGGER.warning("load_instances 调用时 tool 未创建，标注实例未加载", show_popups=True)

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

    def on_selection_cleared(self) -> None:
        """图像列表变空 → 卸载当前图像标注并清空画布。

        保留 tool 与项目级 class_names（项目仍打开），仅清空当前图像实例。
        """
        if self._tool is not None:
            self._tool.load_instances(None, None)  # 卸载实例 → has_instances 变为 False
        self.set_prop("annotation_mode", AnnotationMode.DISABLED)
        self.clear_requested.emit()

    def emit_change(self) -> None:
        """触发 Tool 标注变更信号。"""
        if self._tool is not None:
            self._tool.emit_change()
        else:
            LOGGER.warning("emit_change 调用时 tool 未创建，标注变更信号未发射", show_popups=True)

    # ── 状态切换 ──────────────────────────────────────────

    def set_annotation_mode(self, mode: AnnotationMode) -> bool:
        """设置标注操作模式。

        Args:
            mode: 目标标注模式 (DISABLED / EDIT / CREATE)。

        Returns:
            切换成功返回 True，失败返回 False（调用方需回退 UI 状态）。
        """
        if self._tool is None:
            LOGGER.warning("set_annotation_mode 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return False
        # 切换到禁止模式无需校验（只是关闭标注操作）
        if mode != AnnotationMode.DISABLED:
            # 用 VM 持有的项目级类别列表（tool.class_names 仅反映当前已加载图像，未选图像时为空会误判）
            class_names = self.class_names
            if not class_names:
                LOGGER.warning(f"set_annotation_mode 调用时 class_names 为空 mode={mode}")
                MessageDialog.warning(self.parent(), "操作失败", "当前项目没有类别，无法进入标注模式")
                return False
            if not self._tool.has_instances:
                LOGGER.warning(f"set_annotation_mode 调用时未加载图像 mode={mode}")
                MessageDialog.warning(self.parent(), "操作失败", "请先选择图像，再进入标注模式")
                return False
        self._tool.mode = mode
        self.set_prop("annotation_mode", self._tool.mode)
        return True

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
        pencil = self._tool.get_plugin("pencil")
        if pencil is None:
            LOGGER.warning(f"activate_pen 调用失败，当前任务类型不支持钢笔模式 task={self._tool.task}")
            MessageDialog.warning(self.parent(), "操作失败", "当前任务类型不支持钢笔模式")
            return
        pencil.open_pen()
        self.set_prop("pen_active", True)
        self.set_prop("pencil_active", False)

    def activate_pencil(self) -> None:
        """激活铅笔模式。"""
        if self._tool is None:
            LOGGER.warning("activate_pencil 调用时 tool 未创建")
            MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
            return
        pencil = self._tool.get_plugin("pencil")
        if pencil is None:
            LOGGER.warning(f"activate_pencil 调用失败，当前任务类型不支持铅笔模式 task={self._tool.task}")
            MessageDialog.warning(self.parent(), "操作失败", "当前任务类型不支持铅笔模式")
            return
        pencil.open_pencil()
        self.set_prop("pen_active", False)
        self.set_prop("pencil_active", True)

    # ── 种类选择 ──────────────────────────────────────────

    def on_class_selected(self, cls: int) -> None:
        """响应种类选中，同步到当前 Tool 并刷新画布。

        语义分割的 background（索引 0）禁止选中（未覆盖区域即背景，
        无需也不可绘制 background 多边形）。

        Args:
            cls: 种类索引。
        """
        if cls == 0 and self.is_semantic_task:
            LOGGER.warning("语义分割禁止选中 background 种类（索引 0），忽略")
            return
        if self._tool is not None:
            self._tool.set_cls(cls)
            self.canvas_update_requested.emit()
        else:
            LOGGER.warning(f"on_class_selected 调用时 tool 未创建 cls={cls}，种类未设置", show_popups=True)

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
            LOGGER.warning("pred_to_true 调用时 tool 未创建", show_popups=True)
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
        try:
            self.clear_requested.emit()
            self.clear()
            old_task = self._task
            self._task = task
            self.create_tool(task)
            if task != old_task and self._class_names:
                # 首次 classes_changed 在 _task 更新前已发射（MainWindowView 先调
                # dataset_vm.on_project_loaded），列表的禁用集按旧任务刷新；
                # 任务变更（或首次加载）后重发，让 View 以新任务刷新列表。
                self.classes_changed.emit(self._class_names)
            # 语义分割：tool 创建后默认选中第一个普通类（跳过 background）
            if self.is_semantic_task and self._tool is not None and self._tool.cls == 0:
                self._tool.set_cls(1)
                self.class_selection_changed.emit(1)
            self.tool_changed.emit()
        except Exception:
            LOGGER.exception(f"标注模块项目加载失败 task={task}")

    def reset_tool(self) -> None:
        """重置当前 Tool 状态。"""
        if self._tool is not None:
            self._tool.on_init()
        else:
            LOGGER.warning("reset_tool 调用时 tool 未创建，跳过重置", show_popups=True)

    def clear(self) -> None:
        """清空 VM 状态（tool、属性）。"""
        if self._tool is not None:
            try:
                self._tool.label_changed.disconnect(self.label_changed)
            except RuntimeError:
                pass
        self._tool = None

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

        语义分割：当前类别若停留在 background（索引 0），修正为第一个
        普通类（索引 1）并通知 View 同步选中高亮。

        Args:
            names: 新的种类名称列表。
        """
        self.set_prop("class_names", names)
        self.classes_changed.emit(names)
        if self.is_semantic_task and self._tool is not None and self._tool.cls == 0:
            self._tool.set_cls(1)
            self.class_selection_changed.emit(1)
