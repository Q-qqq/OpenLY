"""标注会话 ViewModel —— 管理 tool 生命周期和 UI 状态。

遵循 MVVM 原则：
- 会话状态（mode / 显示开关 / 类别）唯一存放在 ``AnnotationSession``
- 持有 ``_tool`` 引用，通过 ``set_tool`` 接入由 View 层工厂创建的实例
- Tool 能力通过 ``tool.has_plugin()`` 检测
- 不持有任何 widget 引用，不 import 具体 Tool 子类
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QCoreApplication, QObject, Signal

from openly.core.observable import Observable
from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.framework.dialogs import MessageDialog

from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.models.annotation_session import AnnotationSession

if TYPE_CHECKING:
    from openly.modules.annotation.tools.annotation_tool import AnnotationTool


class AnnotationViewModel(Observable):
    """标注会话 ViewModel —— 管理 tool 生命周期与 UI 状态。

    会话数据在 ``AnnotationSession``；通过 ``notify_prop`` 把变更转给 View。
    Tool 绑定同一份 session，只读 mode / 显示开关 / 当前类别。

    信号:
        label_changed: 标注变更 → DatasetViewModel.save_label
        classes_changed: 种类变更 → View 刷新类别列表
    """

    # ── 信号 ──
    label_changed = Signal(AnnotationInstances)
    classes_changed = Signal(list)
    tool_changed = Signal()         # Tool 创建/切换后发射，View 连接以更新 UI（set_tool_ui）
    tool_create_requested = Signal(str)  # 请求 View 按 task 创建 Tool 并 vm.set_tool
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
        self._session = AnnotationSession()

    # ═══════════════════════════════════════════════════════
    # 会话 / Tool 访问
    # ═══════════════════════════════════════════════════════

    @property
    def session(self) -> AnnotationSession:
        """当前标注会话（mode / 显示开关 / 类别列表的唯一数据源）。"""
        return self._session

    @property
    def tool(self) -> AnnotationTool | None:
        """当前活动的标注 Tool。"""
        return self._tool

    @property
    def annotation_mode(self) -> AnnotationMode:
        """当前标注操作模式。"""
        return self._session.mode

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
        """当前类别列表（项目级，来自 session）。"""
        return self._session.class_names

    @property
    def is_semantic_task(self) -> bool:
        """当前项目是否为语义分割任务。"""
        return self._session.task == "semantic"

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

    def set_tool(self, tool: AnnotationTool) -> None:
        """接入 View 层创建的 Tool。

        断开旧 Tool 的 label_changed，绑定 session，连接新 Tool 的信号。
        插件已由 Tool.__init__ 自动创建和绑定，无需额外操作。

        Args:
            tool: 新的 Tool 实例（由 ``create_annotation_tool`` 创建）。
        """
        if self._tool is not None:
            try:
                self._tool.label_changed.disconnect(self.label_changed)
            except RuntimeError:
                pass
            self._tool.bind_session(None)

        self._tool = tool
        tool.bind_session(self._session)
        tool.label_changed.connect(self.label_changed)
        tool.apply_class_names(self._session.class_names)
        tool.apply_mode(self._session.mode)

        self.set_prop("has_tool", True)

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
            self._session.has_image = true_instances is not None
        else:
            LOGGER.warning("load_instances 调用时 tool 未创建，标注实例未加载")

    def on_image_selected(self, payload: dict) -> None:
        """图像选中回调 —— 加载标注实例并通知 View 加载图像。

        由 DatasetViewModel.selection_changed 信号直接连接。

        Args:
            payload: ``{"true": AnnotationInstances | None, "pred": ...}``。
        """
        true_instances = payload.get("true")
        pred_instances = payload.get("pred")
        if true_instances is not None:
            self.load_instances(true_instances, pred_instances)
            self.image_selected.emit(true_instances.im_file, true_instances.classify_cls)

    def on_selection_cleared(self) -> None:
        """图像列表变空 → 卸载当前图像标注并清空画布。

        保留 tool 与项目级 class_names（项目仍打开），仅清空当前图像实例。
        """
        self._session.has_image = False
        if self._tool is not None:
            self._tool.load_instances(None, None)
            self._tool.apply_mode(AnnotationMode.DISABLED)
        if self._session.mode != AnnotationMode.DISABLED:
            self._session.mode = AnnotationMode.DISABLED
            self.notify_prop("annotation_mode", self._session.mode)
        self.clear_requested.emit()

    def emit_change(self) -> None:
        """触发 Tool 标注变更信号。"""
        if self._tool is not None:
            self._tool.emit_change()
        else:
            LOGGER.warning("emit_change 调用时 tool 未创建，标注变更信号未发射")

    def undo(self) -> bool:
        """撤销一步标注变更。

        Returns:
            True 表示已撤销。
        """
        if self._tool is None:
            return False
        if not self._tool.undo():
            return False
        LOGGER.info(f"撤销标注一步 task={self._session.task}")
        self.canvas_update_requested.emit()
        return True

    def redo(self) -> bool:
        """重做一步标注变更。

        Returns:
            True 表示已重做。
        """
        if self._tool is None:
            return False
        if not self._tool.redo():
            return False
        LOGGER.info(f"重做标注一步 task={self._session.task}")
        self.canvas_update_requested.emit()
        return True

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
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )
            return False
        # 切换到禁止模式无需校验（只是关闭标注操作）
        if mode != AnnotationMode.DISABLED:
            if not self._session.class_names:
                LOGGER.warning(f"set_annotation_mode 调用时 class_names 为空 mode={mode}")
                MessageDialog.warning(
                    self.parent(),
                    QCoreApplication.translate("Dialog", "操作失败"),
                    QCoreApplication.translate("Dialog", "当前项目没有类别，无法进入标注模式"),
                )
                return False
            if not self._session.has_image:
                LOGGER.warning(f"set_annotation_mode 调用时未加载图像 mode={mode}")
                MessageDialog.warning(
                    self.parent(),
                    QCoreApplication.translate("Dialog", "操作失败"),
                    QCoreApplication.translate("Dialog", "请先选择图像，再进入标注模式"),
                )
                return False
        if self._session.mode != mode:
            self._session.mode = mode
            self._tool.apply_mode(mode)
            self.notify_prop("annotation_mode", mode)
            LOGGER.info(f"切换标注模式 mode={mode.name} task={self._session.task}")
        if mode == AnnotationMode.DISABLED:
            self._exit_pencil_for_disable()
        return True

    def _exit_pencil_for_disable(self) -> None:
        """禁止模式下关闭铅笔，并将掩膜写回多边形。"""
        if self._tool is None:
            return
        pencil = self._tool.get_plugin("pencil")
        if pencil is None or not pencil.use_pencil:
            return
        pencil.open_pen()
        self.set_prop("pen_active", True)
        self.set_prop("pencil_active", False)
        self.canvas_update_requested.emit()
        LOGGER.info(f"禁止模式已关闭铅笔 task={self._session.task}")

    def toggle_show_pred(self) -> None:
        """切换预测显示。"""
        if self._tool is None:
            LOGGER.warning("toggle_show_pred 调用时 tool 未创建")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )
            return
        self._session.show_pred = not self._session.show_pred
        self.notify_prop("show_pred", self._session.show_pred)

    def toggle_show_true(self) -> None:
        """切换真实标签显示。"""
        if self._tool is None:
            LOGGER.warning("toggle_show_true 调用时 tool 未创建")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )
            return
        self._session.show_true = not self._session.show_true
        self.notify_prop("show_true", self._session.show_true)

    def activate_pen(self) -> None:
        """激活钢笔模式。"""
        if self._tool is None:
            LOGGER.warning("activate_pen 调用时 tool 未创建")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )
            return
        pencil = self._tool.get_plugin("pencil")
        if pencil is None:
            LOGGER.warning(f"activate_pen 调用失败，当前任务类型不支持钢笔模式 task={self._session.task}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "当前任务类型不支持钢笔模式"),
            )
            return
        pencil.open_pen()
        self.set_prop("pen_active", True)
        self.set_prop("pencil_active", False)
        LOGGER.info(f"激活钢笔模式 task={self._session.task}")

    def activate_pencil(self) -> bool:
        """激活铅笔模式。

        Returns:
            激活成功返回 True，失败返回 False。
        """
        if self._tool is None:
            LOGGER.warning("activate_pencil 调用时 tool 未创建")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )
            return False
        pencil = self._tool.get_plugin("pencil")
        if pencil is None:
            LOGGER.warning(f"activate_pencil 调用失败，当前任务类型不支持铅笔模式 task={self._session.task}")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "当前任务类型不支持铅笔模式"),
            )
            return False
        if self._session.mode == AnnotationMode.DISABLED:
            LOGGER.warning("禁止模式下无法激活铅笔模式")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "禁止模式下无法使用铅笔，请先切换到编辑或新增模式"),
            )
            self.notify_prop("pencil_active", False)
            return False
        pencil.open_pencil()
        self.set_prop("pen_active", False)
        self.set_prop("pencil_active", True)
        LOGGER.info(f"激活铅笔模式 task={self._session.task}")
        return True

    # ── 种类选择 ──────────────────────────────────────────

    def on_class_selected(self, cls: int) -> None:
        """响应种类选中，同步到当前会话并刷新画布。

        语义分割的 background（索引 0）禁止选中（未覆盖区域即背景，
        无需也不可绘制 background 多边形）。

        Args:
            cls: 种类索引。
        """
        if cls == 0 and self.is_semantic_task:
            LOGGER.warning("语义分割禁止选中 background 种类（索引 0），忽略")
            self._revert_class_selection()
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "无法选中"),
                QCoreApplication.translate("Dialog", "语义分割的 background 表示未覆盖区域，不可标注，请选择其他类别。"),
            )
            return
        # 分类任务在禁止模式下点选会写标签，需拦截；检测等任务仅更新当前画笔类别
        if (
            self._session.mode == AnnotationMode.DISABLED
            and self._session.task == "classify"
        ):
            LOGGER.warning("禁止模式下无法修改分类标签")
            self._revert_class_selection()
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "禁止模式下无法修改分类标签，请先切换到编辑模式"),
            )
            return
        self._session.current_cls = cls
        if self._tool is not None:
            self._tool.set_cls(cls)
            self.class_selection_changed.emit(cls)
            self.canvas_update_requested.emit()
        else:
            LOGGER.warning(f"on_class_selected 调用时 tool 未创建 cls={cls}，种类未设置")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )

    def _revert_class_selection(self) -> None:
        """将类别列表高亮恢复为当前有效类别（拦截非法点选后用）。"""
        cls = self._session.current_cls
        if self._session.task == "classify" and self._tool is not None:
            inst = self._tool.true_instances
            if inst is not None:
                cls = inst.classify.cls
        self.class_selection_changed.emit(cls)

    def _ensure_semantic_default_cls(self) -> None:
        """语义分割：当前类别若停在 background，修正为第一个普通类。"""
        if not self.is_semantic_task or self._session.current_cls != 0:
            return
        if len(self._session.class_names) <= 1:
            return
        self._session.current_cls = 1
        if self._tool is not None:
            self._tool.set_cls(1)
        self.class_selection_changed.emit(1)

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
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "请先打开项目或数据集"),
            )
            return
        pred_instances = self._tool.pred_instances
        if pred_instances is None:
            LOGGER.warning("pred_to_true 调用时 pred_instances 为空，无需转换")
            MessageDialog.warning(
                self.parent(),
                QCoreApplication.translate("Dialog", "操作失败"),
                QCoreApplication.translate("Dialog", "没有预测标签可转换为真实标签"),
            )
            return
        if img_shape and img_shape[0] > 0:
            pred_instances.ori_shape = img_shape
        # 预测实例可能仍带着 .txt 路径；保存时需用图像路径查库
        true_instances = self._tool.true_instances
        if true_instances is not None and true_instances.im_file:
            pred_instances.im_file = true_instances.im_file
        self.load_instances(true_instances=pred_instances, pred_instances=None)
        LOGGER.info(
            f"预测转真实完成 task={self._session.task} "
            f"file={pred_instances.im_file or '?'}"
        )

    # ═══════════════════════════════════════════════════════
    # 初始化 / 重置
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, task: str) -> None:
        """项目打开时初始化标注会话。

        先通知 View 清空画布，再清空 VM 状态并请求 View 创建 Tool，
        最后发射 ``tool_changed`` 通知 View 更新 UI。

        Args:
            task: 任务类型字符串（"detect" / "segment" / "obb" / "pose" / "classify"）。
        """
        try:
            self.clear_requested.emit()
            self.clear()
            old_task = self._session.task
            self._session.task = task
            self.tool_create_requested.emit(task)
            if task != old_task and self._session.class_names:
                # 首次 classes_changed 在 task 更新前已发射（MainWindowView 先调
                # dataset_vm.on_project_loaded），列表的禁用集按旧任务刷新；
                # 任务变更（或首次加载）后重发，让 View 以新任务刷新列表。
                self.classes_changed.emit(self._session.class_names)
            self._ensure_semantic_default_cls()
            self.tool_changed.emit()
            LOGGER.info(f"标注模块项目加载完成 task={task}")
        except Exception:
            LOGGER.exception(f"标注模块项目加载失败 task={task}")

    def reset_tool(self) -> None:
        """重置当前 Tool 状态。"""
        if self._tool is not None:
            self._tool.on_init()
            LOGGER.info(f"重置标注 Tool task={self._session.task}")
        else:
            LOGGER.warning("reset_tool 调用时 tool 未创建，跳过重置")

    def clear(self) -> None:
        """清空 VM 状态（tool、视图级会话属性）。"""
        self._session.reset_view_state()
        # 先通知 View（此时 tool 仍可用，Panel 可关闭 FastSelect）
        self.notify_prop("annotation_mode", self._session.mode)
        self.notify_prop("show_pred", self._session.show_pred)
        self.notify_prop("show_true", self._session.show_true)

        if self._tool is not None:
            try:
                self._tool.label_changed.disconnect(self.label_changed)
            except RuntimeError:
                pass
            self._tool.bind_session(None)
        self._tool = None
        self.set_prop("has_tool", False)

    # ═══════════════════════════════════════════════════════
    # 种类变更处理
    # ═══════════════════════════════════════════════════════

    def on_classes_changed(self, names: list[str]) -> None:
        """接收 DatasetViewModel 种类变更，写入 session 并刷新 Tool 颜色表。

        语义分割：当前类别若停留在 background（索引 0），修正为第一个
        普通类（索引 1）并通知 View 同步选中高亮。

        Args:
            names: 新的种类名称列表。
        """
        self._session.class_names = list(names)
        if names and self._session.current_cls >= len(names):
            self._session.current_cls = len(names) - 1
        if self._tool is not None:
            self._tool.apply_class_names(self._session.class_names)
        self.notify_prop("class_names", self._session.class_names)
        self.classes_changed.emit(self._session.class_names)
        self._ensure_semantic_default_cls()
