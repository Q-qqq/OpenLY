"""标注面板 —— 自包含的标注 QWidget。

遵循 MVVM 架构：
- ``AnnotationViewModel`` 管理 tool 生命周期和 UI 状态
- View 仅负责控件读写和信号桥接
- Canvas 生命周期保留在 View 层（纯 UI 管理）

整合**顶部工具栏** + **AnnotationCanvas 画布** + **类别面板**为一个嵌入式面板。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.contracts.shortcuts import ANNOTATION_SHORTCUTS
from openly.modules.annotation.views import annotation_panelQT_ui
from openly.ui.widgets.canvas.canvas import AnnotationCanvas
from openly.ui.widgets.editable_list import EditableListWidget

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.annotation_vm import AnnotationViewModel


class AnnotationPanel(QWidget):
    """自包含标注面板 —— 工具栏 + AnnotationCanvas + 类别面板。

    直接通过 ``AnnotationViewModel`` 管理 tool 操作和 UI 状态。
    标签保存由 VM 的 ``label_changed`` 信号向外发射。
    """

    # ── View 层信号（Canvas 生命周期） ──
    status_message = Signal(str)
    next_image_requested = Signal()
    last_image_requested = Signal()

    def __init__(
        self,
        view_model: AnnotationViewModel,
        parent: QWidget | None = None,
    ) -> None:
        """初始化标注面板。

        Args:
            view_model: 标注会话 ViewModel。
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self.vm = view_model

        # ── 画布 ──
        self._canvas: AnnotationCanvas | None = None
        self._plugin_dialogs: dict[str, QWidget] = {}

        # ── Designer UI ──
        self.ui = annotation_panelQT_ui.Ui_AnnotationPanel()
        self.ui.setupUi(self)
        self.setObjectName("annotation_panel")
        self.ui.main_area_layout.setStretchFactor(self.ui.Canvas_container, 1)

        # ── 类别列表控件 ──
        self._class_widget = EditableListWidget(self)
        self.ui.main_area_layout.addWidget(self._class_widget)

        # ── Canvas 网格伸缩：画布填满容器，切换按钮贴右边缘 ──
        self.ui.label_grid_layout.setColumnStretch(0, 1)
        self.ui.label_grid_layout.setColumnStretch(1, 0)
        self.ui.label_grid_layout.setRowStretch(0, 1)

        # ── 按钮连接 ──
        self._connect_buttons()
        self._connect_vm()
        self._setup_shortcuts()

        # ── 初始画布 ──
        self._create_canvas()

        # 默认禁止模式：P→T 仅编辑模式可用
        self._update_pred_to_true_enabled(AnnotationMode.DISABLED)

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def widget(self) -> QWidget:
        """根 widget（自身）。"""
        return self

    @property
    def canvas(self) -> AnnotationCanvas | None:
        """当前画布。"""
        return self._canvas

    @property
    def img_label(self):
        """向后兼容：返回画布。"""
        return self._canvas

    @property
    def tool(self):
        """当前 Tool（从 VM 读取）。"""
        return self.vm.tool

    # ═══════════════════════════════════════════════════════
    # Tool 生命周期（委托给 VM）
    # ═══════════════════════════════════════════════════════

    def set_tool_ui(self) -> None:
        """Tool 加载后更新 UI：按钮可见性和 Plugin 信号连接。"""
        self._dispose_plugin_dialogs()
        tool = self.vm.tool
        if tool is None:
            return

        if self._canvas is not None:
            self._canvas.set_tool(tool)

        # UniqueConnection：同一 tool 被 set_tool_ui 多次调用时不会重复接线
        tool.overlay_changed.connect(
            self._on_overlay_changed, Qt.ConnectionType.UniqueConnection,
        )

        # 按 Tool 的 Plugin 能力控制按钮可见性
        # FastSelect 仅 detect/segment/semantic；OBB/pose 故意不挂（见各 Tool 文档）
        self.ui.Tool_fast_select_pb.setVisible(self.vm.is_fast_select_tool)
        self.ui.Tool_pencil_pb.setVisible(self.vm.is_pencil_tool)

        # Classify：无 CREATE；点选类别即写标签，需在 UI 上说清楚
        is_classify = tool.task == "classify"
        self.ui.Mode_create_rb.setVisible(not is_classify)
        self._apply_mode_tooltips(is_classify)

    def _on_overlay_changed(self) -> None:
        """插件叠加层变更 → 刷新画布（如快速选区计算完成）。"""
        if self._canvas is not None:
            self._canvas.update()

    def _on_tool_create_requested(self, task: str) -> None:
        """VM 请求创建 Tool → 工厂实例化后交回 VM。"""
        from openly.modules.annotation.tools.registry import (
            create_annotation_tool,
        )
        tool = create_annotation_tool(task, self)
        self.vm.set_tool(tool)

    # ═══════════════════════════════════════════════════════
    # 类别列表显示
    # ═══════════════════════════════════════════════════════

    def refresh_class_list(self, names: list[str]) -> None:
        """刷新类别列表显示。

        Args:
            names: 类别名称列表。
        """
        self._class_widget.set_items(
            names, self._class_list_colors(names), self.vm.get_disabled_class_indices(),
        )

    def select_class(self, row: int) -> None:
        """选中指定行。

        Args:
            row: 行索引。
        """
        self._class_widget.select_item(row)

    def _class_list_colors(self, names: list[str]) -> list[QColor] | None:
        """构造类别列表色块颜色。

        语义分割：ignore（最后一个）用灰色，与画布调色板一致；
        其他任务返回 None 由控件自动生成。

        Args:
            names: 类别名称列表。

        Returns:
            颜色列表，或 None（自动生成）。
        """
        if not self.vm.is_semantic_task or len(names) < 2:
            return None
        from openly.ui.widgets.geometry import generate_distinct_colors
        colors = [QColor(r, g, b) for r, g, b in generate_distinct_colors(len(names))]
        colors[-1] = QColor(96, 96, 96)  # ignore 灰色
        return colors

    # ═══════════════════════════════════════════════════════
    # 按钮连接（UI → VM）
    # ═══════════════════════════════════════════════════════

    def _connect_buttons(self) -> None:
        """UI 按钮 → VM 方法（直接连接，无中间槽函数）。"""
        self.ui.Tool_fast_select_pb.clicked.connect(self._show_fastselect_dialog)
        self.ui.Tool_levels_augment_pb.clicked.connect(self._show_levels_dialog)
        self.ui.Tool_pred_to_true_pb.clicked.connect(self._on_pred_to_true_clicked)
        self.ui.Tool_pen_pb.clicked.connect(self._on_pen_clicked)
        self.ui.Tool_pencil_pb.clicked.connect(self._on_pencil_clicked)
        self.ui.Tool_show_pred_pb.clicked.connect(self._on_show_pred_toggled)
        self.ui.Tool_show_true_pb.clicked.connect(self._on_show_true_toggled)
        self.ui.Classes_toggle_pb.clicked.connect(self._toggle_classes_panel)

        # ── 标注模式 radio button → VM ──
        self.ui.Mode_disable_rb.toggled.connect(self._on_mode_disable)
        self.ui.Mode_edit_rb.toggled.connect(self._on_mode_edit)
        self.ui.Mode_create_rb.toggled.connect(self._on_mode_create)

        # ── 类别列表选中 → VM ──
        self._class_widget.item_selected.connect(self.vm.on_class_selected)

    # ═══════════════════════════════════════════════════════
    # VM 信号 → View 更新
    # ═══════════════════════════════════════════════════════

    def _connect_vm(self) -> None:
        """VM 信号 → View UI 更新。"""
        self.vm.property_changed.connect(self._on_vm_property_changed)
        # 种类变更 → 刷新类别列表控件（含禁用项与 ignore 灰色）
        self.vm.classes_changed.connect(self._on_classes_changed)
        # VM 修正选中（如语义项目跳过 background）→ 同步列表高亮
        self.vm.class_selection_changed.connect(self._class_widget.select_item)
        # VM 请求清空画布
        self.vm.clear_requested.connect(self.clear)
        # VM 请求 View 创建 Tool
        self.vm.tool_create_requested.connect(self._on_tool_create_requested)
        # VM 请求更新 tool UI（canvas.set_tool + 按钮可见性）
        self.vm.tool_changed.connect(self.set_tool_ui)
        # VM 请求刷新画布（如种类切换后）
        self.vm.canvas_update_requested.connect(self._on_canvas_update_requested)
        # 图像选中 → 加载图像到画布，重置类别选中状态
        self.vm.image_selected.connect(self._on_image_selected)

    def _on_canvas_update_requested(self) -> None:
        """响应 VM 的画布刷新请求。"""
        if self._canvas:
            self._canvas.update()

    def _on_classes_changed(self, names: list[str]) -> None:
        """类别变更 → 刷新列表（禁用项、ignore 灰色与画布一致）。"""
        self._class_widget.set_items(
            names, self._class_list_colors(names), self.vm.get_disabled_class_indices(),
        )

    def _on_vm_property_changed(self, name: str, value: object) -> None:
        """响应 VM 属性变更，更新 UI 控件状态。

        Args:
            name: 属性名。
            value: 新值。
        """
        if name == "annotation_mode":
            mode = value  # AnnotationMode 枚举
            self._sync_mode_buttons(mode)
            self._update_pred_to_true_enabled(mode)
            if mode != AnnotationMode.CREATE:
                self._close_fast_select()
        elif name == "show_pred":
            self.ui.Tool_show_pred_pb.setChecked(value)
            if self._canvas:
                self._canvas.update()
        elif name == "show_true":
            self.ui.Tool_show_true_pb.setChecked(value)
            if self._canvas:
                self._canvas.update()
        elif name == "pen_active":
            self.ui.Tool_pen_pb.setChecked(value)
        elif name == "pencil_active":
            self.ui.Tool_pencil_pb.setChecked(value)
            if not value:
                self._close_pencil_dialog()
                if self._canvas:
                    self._canvas.update()
        elif name == "class_names":
            self._class_widget.set_items(
                value, self._class_list_colors(value), self.vm.get_disabled_class_indices(),
            )

    def _close_fast_select(self) -> None:
        """离开 CREATE 模式后关闭快速选择弹窗。"""
        dlg = self._plugin_dialogs.get("fast_select")
        if dlg is not None and dlg.isVisible():
            dlg.close()

    def _dispose_plugin_dialogs(self) -> None:
        """销毁当前 Tool 关联的插件对话框。"""
        for dlg in self._plugin_dialogs.values():
            dlg.close()
            dlg.deleteLater()
        self._plugin_dialogs.clear()

    def _dialog_for(self, plugin_id: str, dialog_cls: type, plugin) -> QWidget:
        """获取或创建指定插件的 Dialog 实例。

        Args:
            plugin_id: 插件标识符。
            dialog_cls: Dialog 类。
            plugin: 插件实例。

        Returns:
            对话框 widget。
        """
        if plugin_id not in self._plugin_dialogs:
            self._plugin_dialogs[plugin_id] = dialog_cls(plugin, self)
        return self._plugin_dialogs[plugin_id]

    # ═══════════════════════════════════════════════════════
    # 按钮槽函数（委托给 VM + UI 操作）
    # ═══════════════════════════════════════════════════════

    def _on_mode_disable(self, checked: bool) -> None:
        """标注模式 → 禁止。"""
        if checked:
            if not self.vm.set_annotation_mode(AnnotationMode.DISABLED):
                self._revert_mode_buttons()

    def _on_mode_edit(self, checked: bool) -> None:
        """标注模式 → 编辑。"""
        if checked:
            if not self.vm.set_annotation_mode(AnnotationMode.EDIT):
                self._revert_mode_buttons()

    def _on_mode_create(self, checked: bool) -> None:
        """标注模式 → 新增。"""
        if checked:
            if not self.vm.set_annotation_mode(AnnotationMode.CREATE):
                self._revert_mode_buttons()

    def _revert_mode_buttons(self) -> None:
        """将模式单选按钮回退到 VM 中当前存储的状态。"""
        current = self.vm.annotation_mode
        self._sync_mode_buttons(current)

    def _sync_mode_buttons(self, mode: AnnotationMode) -> None:
        """同步模式单选按钮的选中状态。

        Args:
            mode: 目标标注模式枚举值。
        """
        self.ui.Mode_disable_rb.blockSignals(True)
        self.ui.Mode_edit_rb.blockSignals(True)
        self.ui.Mode_create_rb.blockSignals(True)
        self.ui.Mode_disable_rb.setChecked(mode == AnnotationMode.DISABLED)
        self.ui.Mode_edit_rb.setChecked(mode == AnnotationMode.EDIT)
        self.ui.Mode_create_rb.setChecked(mode == AnnotationMode.CREATE)
        self.ui.Mode_disable_rb.blockSignals(False)
        self.ui.Mode_edit_rb.blockSignals(False)
        self.ui.Mode_create_rb.blockSignals(False)

    def _close_pencil_dialog(self) -> None:
        """关闭铅笔设置对话框。"""
        dlg = self._plugin_dialogs.get("pencil")
        if dlg is not None and dlg.isVisible():
            dlg.close()

    def _on_pen_clicked(self) -> None:
        """钢笔模式：委托给 VM 并关闭铅笔对话框。"""
        self.vm.activate_pen()
        self._close_pencil_dialog()

    def _on_pencil_clicked(self) -> None:
        """铅笔模式：委托给 VM 并显示铅笔设置对话框。"""
        if self.vm.tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先打开项目或数据集"),
            )
            self.ui.Tool_pencil_pb.setChecked(False)
            return
        if not self.vm.is_pencil_tool:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("当前任务类型不支持铅笔模式"),
            )
            self.ui.Tool_pencil_pb.setChecked(False)
            return
        if not self.vm.activate_pencil():
            self.ui.Tool_pencil_pb.setChecked(False)
            return
        self._show_pencilset_dialog()

    def _on_show_pred_toggled(self) -> None:
        """预测显示切换。"""
        self.vm.toggle_show_pred()

    def _on_show_true_toggled(self) -> None:
        """真实标签显示切换。"""
        self.vm.toggle_show_true()

    def _toggle_classes_panel(self) -> None:
        """切换类别面板的显示/隐藏（带动画）。

        禁止模式也可查看种类列表；写入标签仍由编辑/新增模式控制。
        """
        if self._class_widget.fixed:
            # 当前展开 → 收起
            self._class_widget.toggle_panel(False)
            self.ui.Classes_toggle_pb.setText("◀")
            self.ui.Classes_toggle_pb.setToolTip(self.tr("显示类别面板"))
        else:
            # 当前收起 → 展开
            self._class_widget.toggle_panel(True)
            self.ui.Classes_toggle_pb.setText("▶")
            self.ui.Classes_toggle_pb.setToolTip(self.tr("隐藏类别面板"))

    def _apply_mode_tooltips(self, is_classify: bool) -> None:
        """按任务刷新模式与类别列表 tooltip。"""
        if is_classify:
            self._class_widget.setToolTip(
                self.tr("点击类别即可写入当前图像的分类标签"),
            )
            self.ui.Mode_edit_rb.setToolTip(
                self.tr("编辑模式：在右侧类别列表中点选即可完成分类标注"),
            )
            self.ui.Mode_disable_rb.setToolTip(self.tr("禁止模式：不修改分类标签"))
        else:
            self._class_widget.setToolTip("")
            self.ui.Mode_edit_rb.setToolTip(self.tr("编辑模式"))
            self.ui.Mode_disable_rb.setToolTip(self.tr("禁止模式"))
            self.ui.Mode_create_rb.setToolTip(self.tr("新增模式"))

    def _apply_classes_toggle_tooltip(self) -> None:
        """按面板展开状态刷新类别切换按钮 tooltip。"""
        if self._class_widget.fixed:
            self.ui.Classes_toggle_pb.setToolTip(self.tr("隐藏类别面板"))
        else:
            self.ui.Classes_toggle_pb.setToolTip(self.tr("显示类别面板"))

    def _update_pred_to_true_enabled(self, mode: AnnotationMode) -> None:
        """P→T 仅在编辑模式下可用（禁止 / 新增时禁用）。"""
        self.ui.Tool_pred_to_true_pb.setEnabled(mode == AnnotationMode.EDIT)

    def _on_pred_to_true_clicked(self) -> None:
        """预测转真实标签 —— 将预测实例设为真实实例。"""
        if self.vm.annotation_mode != AnnotationMode.EDIT:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("请先切换到编辑模式再将预测转为真实标签"),
            )
            return
        img_shape = (
            (self._canvas.img.shape[0], self._canvas.img.shape[1])
            if self._canvas and self._canvas.img is not None else (0, 0)
        )
        self.vm.pred_to_true(img_shape=img_shape)
        if self._canvas:
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # Canvas 生命周期
    # ═══════════════════════════════════════════════════════

    def _create_canvas(self) -> None:
        """创建并放置 AnnotationCanvas。"""
        if self._canvas is not None:
            self._canvas.next_requested.disconnect()
            self._canvas.last_requested.disconnect()
            self._canvas.status_message.disconnect()
            self._canvas.class_shortcut_requested.disconnect()
            self._canvas.toggle_pred_requested.disconnect()
            self.ui.label_grid_layout.removeWidget(self._canvas)
            self._canvas.deleteLater()

        self._canvas = AnnotationCanvas(self.ui.Canvas_container)
        self._canvas.setObjectName("annotation_canvas")
        self._canvas.next_requested.connect(self.next_image_requested)
        self._canvas.last_requested.connect(self.last_image_requested)
        self._canvas.status_message.connect(self.status_message)
        self._canvas.class_shortcut_requested.connect(self._on_class_shortcut)
        self._canvas.toggle_pred_requested.connect(self._on_toggle_pred_requested)
        self.ui.label_grid_layout.addWidget(self._canvas, 0, 0, 1, 1)

    def _on_class_shortcut(self, cls: int) -> None:
        """画布数字键 → 按项目级类别列表校验后交给 VM。"""
        if cls < 0 or cls >= len(self.vm.class_names):
            return
        self.vm.on_class_selected(cls)

    def _on_toggle_pred_requested(self) -> None:
        """画布空格键 → 切换预测显示（走 VM，同步工具栏按钮）。"""
        self.vm.toggle_show_pred()

    def load_image(self, image_path: str) -> None:
        """加载图像到画布。instances 由外部单独加载。

        Args:
            image_path: 图像文件路径。
        """
        if self._canvas is not None:
            self._canvas.load_image(image_path)

    def _on_image_selected(self, image_path: str, cls_index: int) -> None:
        """图像选中时加载图像并同步类别选中状态。

        Args:
            image_path: 图像文件路径。
            cls_index: 分类类别索引，-1 表示无分类（取消选中）。
        """
        self.load_image(image_path)
        if cls_index >= 0:
            self._class_widget.select_item(cls_index)

    def reset_tool(self) -> None:
        """重置当前 Tool 状态，不清空图像。"""
        self.vm.reset_tool()
        if self._canvas:
            self._canvas.update()

    def clear(self) -> None:
        """清空画布。"""
        if self._canvas:
            self._canvas.init()

    def update(self) -> None:
        """刷新面板和画布。"""
        super().update()
        if self._canvas:
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # 工具对话框
    # ═══════════════════════════════════════════════════════

    def _show_fastselect_dialog(self) -> None:
        """显示快速选择对话框。

        只能在新增模式下打开；打开前自动取消正在进行的绘制，
        防止半成品标注在快速选择拦截后变成孤例。
        """
        from openly.modules.annotation.views.dialogs.fast_select_dialog import (
            FastSelectDialog,
        )

        tool = self.vm.tool
        if tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先打开项目或数据集"),
            )
            return
        plugin = tool.get_plugin("fast_select")
        if plugin is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("提示"), self.tr("当前工具不支持快速选择功能"),
            )
            return
        if tool.mode != AnnotationMode.CREATE:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("快速选择功能只能在新增模式下使用，请先切换到新增模式"),
            )
            return
        if tool.is_drawing:
            tool.cancel_drawing()
        dlg = self._dialog_for("fast_select", FastSelectDialog, plugin)
        dlg.show()

    def _show_levels_dialog(self) -> None:
        """显示色阶增强对话框。"""
        from openly.modules.annotation.views.dialogs.levels_dialog import LevelsDialog

        tool = self.vm.tool
        if tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("提示"), self.tr("请先加载图像和标注工具"),
            )
            return
        plugin = tool.get_plugin("levels")
        if plugin is not None:
            dlg = self._dialog_for("levels", LevelsDialog, plugin)
            dlg.show()

    def _show_pencilset_dialog(self) -> None:
        """显示铅笔设置对话框。"""
        from openly.modules.annotation.views.dialogs.pencil_set_dialog import (
            PencilSetDialog,
        )

        tool = self.vm.tool
        if tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先打开项目或数据集"),
            )
            return
        plugin = tool.get_plugin("pencil")
        if plugin is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, self.tr("提示"), self.tr("当前工具不支持铅笔设置功能"),
            )
            return
        dlg = self._dialog_for("pencil", PencilSetDialog, plugin)
        dlg.show()

    # ═══════════════════════════════════════════════════════
    # 快捷键（集中注册，见 contracts/shortcuts.py）
    # ═══════════════════════════════════════════════════════

    def _setup_shortcuts(self) -> None:
        """按快捷键表注册面板级快捷键（子控件获焦时仍可用）。"""
        self._shortcuts: list[QShortcut] = []
        for binding in ANNOTATION_SHORTCUTS:
            handler = getattr(self, binding.handler, None)
            if handler is None:
                continue
            sc = QShortcut(QKeySequence(binding.sequence), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(handler)
            self._shortcuts.append(sc)

    @staticmethod
    def _shortcut_blocked() -> bool:
        """焦点在文本/数值输入控件时不响应字母快捷键。"""
        w = QApplication.focusWidget()
        return isinstance(
            w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox),
        )

    def _on_undo_shortcut(self) -> None:
        """Undo：绘制中撤回顶点，否则撤销历史。"""
        tool = self.vm.tool
        if tool is not None and tool.is_drawing:
            if tool.undo_drawing_step() and self._canvas is not None:
                self._canvas.update()
            return
        self.vm.undo()

    def _on_redo_shortcut(self) -> None:
        """Redo：重做历史一步。"""
        self.vm.redo()

    def _on_shortcut_mode_disable(self) -> None:
        """Esc：先关插件弹窗 → 取消绘制 → 否则切禁止模式。"""
        for dlg in self._plugin_dialogs.values():
            if dlg is not None and dlg.isVisible():
                dlg.close()
                return
        tool = self.vm.tool
        if tool is not None and tool.is_drawing:
            tool.cancel_drawing()
            tool.emit_change()
            if self._canvas is not None:
                self._canvas.update()
            return
        if not self.vm.set_annotation_mode(AnnotationMode.DISABLED):
            self._revert_mode_buttons()

    def _on_shortcut_mode_edit(self) -> None:
        """E：编辑模式。"""
        if self._shortcut_blocked():
            return
        if not self.vm.set_annotation_mode(AnnotationMode.EDIT):
            self._revert_mode_buttons()

    def _on_shortcut_mode_create(self) -> None:
        """W：新增模式（分类任务无此模式）。"""
        if self._shortcut_blocked():
            return
        tool = self.vm.tool
        if tool is not None and tool.task == "classify":
            return
        if not self.vm.set_annotation_mode(AnnotationMode.CREATE):
            self._revert_mode_buttons()

    def _on_shortcut_pen(self) -> None:
        """P：钢笔模式。"""
        if self._shortcut_blocked():
            return
        if not self.vm.is_pencil_tool:
            return
        self._on_pen_clicked()

    def _on_shortcut_pencil(self) -> None:
        """B：铅笔模式。"""
        if self._shortcut_blocked():
            return
        if not self.vm.is_pencil_tool:
            return
        self._on_pencil_clicked()

    def _on_shortcut_pred_to_true(self) -> None:
        """Ctrl+T：预测转真实。"""
        self._on_pred_to_true_clicked()

    def _on_shortcut_next_image(self) -> None:
        """下一张图像。"""
        self.next_image_requested.emit()

    def _on_shortcut_last_image(self) -> None:
        """上一张图像。"""
        self.last_image_requested.emit()

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新 Designer 静态文案与动态 tooltip。"""
        self.ui.retranslateUi(self)
        tool = self.vm.tool
        is_classify = tool is not None and tool.task == "classify"
        self._apply_mode_tooltips(is_classify)
        self._apply_classes_toggle_tooltip()

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        """关闭时清理插件弹窗。"""
        self._dispose_plugin_dialogs()
        super().closeEvent(event)
