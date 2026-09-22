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
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QWidget

from openly.modules.annotation.contracts.enums import AnnotationMode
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
        self.ui.Tool_fast_select_pb.setVisible(self.vm.is_fast_select_tool)
        self.ui.Tool_pencil_pb.setVisible(self.vm.is_pencil_tool)

        # Classify 任务没有 CREATE 模式，隐藏新增 radio button
        self.ui.Mode_create_rb.setVisible(tool.task != "classify")

    def _on_overlay_changed(self) -> None:
        """插件叠加层变更 → 刷新画布（如快速选区计算完成）。"""
        if self._canvas is not None:
            self._canvas.update()

    def _on_tool_create_requested(self, task: str) -> None:
        """VM 请求创建 Tool → 工厂实例化后交回 VM。"""
        from openly.modules.annotation.views.annotationtools.registry import (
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

            # 禁止模式：收回类别面板并禁止弹出
            if mode == AnnotationMode.DISABLED:
                if self._class_widget.fixed:
                    self._class_widget.toggle_panel(False)
                    self.ui.Classes_toggle_pb.setText("◀")
                    self.ui.Classes_toggle_pb.setToolTip("显示类别面板")
                self.ui.Classes_toggle_pb.setEnabled(False)
            else:
                self.ui.Classes_toggle_pb.setEnabled(True)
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
        elif name == "class_names":
            self._class_widget.set_items(
                value, self._class_list_colors(value), self.vm.get_disabled_class_indices(),
            )

    def _close_fast_select(self) -> None:
        """离开 CREATE 模式后关闭快速选择弹窗。"""
        tool = self.vm.tool
        if tool is None:
            return
        plugin = tool.get_plugin("fast_select")
        if plugin is not None and plugin.isVisible():
            plugin.close()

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

    def _on_pen_clicked(self) -> None:
        """钢笔模式：委托给 VM 并关闭铅笔对话框。"""
        self.vm.activate_pen()
        tool = self.vm.tool
        if tool is not None:
            pencil = tool.get_plugin("pencil")
            if pencil is not None:
                pencil.close()

    def _on_pencil_clicked(self) -> None:
        """铅笔模式：委托给 VM 并显示铅笔设置对话框。"""
        if self.vm.tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "操作失败", "请先打开项目或数据集")
            return
        if not self.vm.is_pencil_tool:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "操作失败", "当前任务类型不支持铅笔模式")
            return
        self.vm.activate_pencil()
        self._show_pencilset_dialog()

    def _on_show_pred_toggled(self) -> None:
        """预测显示切换。"""
        self.vm.toggle_show_pred()

    def _on_show_true_toggled(self) -> None:
        """真实标签显示切换。"""
        self.vm.toggle_show_true()

    def _toggle_classes_panel(self) -> None:
        """切换类别面板的显示/隐藏（带动画）。

        禁止模式下不允许弹出类别面板。
        """
        if self.ui.Mode_disable_rb.isChecked():
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "操作失败", "禁止模式下无法展开类别面板，请先切换到编辑或新增模式")
            return
        if self._class_widget.fixed:
            # 当前展开 → 收起
            self._class_widget.toggle_panel(False)
            self.ui.Classes_toggle_pb.setText("◀")
            self.ui.Classes_toggle_pb.setToolTip("显示类别面板")
        else:
            # 当前收起 → 展开
            self._class_widget.toggle_panel(True)
            self.ui.Classes_toggle_pb.setText("▶")
            self.ui.Classes_toggle_pb.setToolTip("隐藏类别面板")

    def _update_pred_to_true_enabled(self, mode: AnnotationMode) -> None:
        """P→T 仅在编辑模式下可用（禁止 / 新增时禁用）。"""
        self.ui.Tool_pred_to_true_pb.setEnabled(mode == AnnotationMode.EDIT)

    def _on_pred_to_true_clicked(self) -> None:
        """预测转真实标签 —— 将预测实例设为真实实例。"""
        if self.vm.annotation_mode != AnnotationMode.EDIT:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(
                self, "操作失败", "请先切换到编辑模式再将预测转为真实标签",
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
        """显示快速选择对话框（Plugin 即是弹窗）。

        只能在新增模式下打开；打开前自动取消正在进行的绘制，
        防止半成品标注在快速选择拦截后变成孤例。
        """
        tool = self.vm.tool
        if tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "操作失败", "请先打开项目或数据集")
            return
        plugin = tool.get_plugin("fast_select")
        if plugin is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "提示", "当前工具不支持快速选择功能")
            return
        # 只能在新增模式下打开
        if tool.mode != AnnotationMode.CREATE:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "操作失败", "快速选择功能只能在新增模式下使用，请先切换到新增模式")
            return
        # 如果正在绘制中，先取消（否则基类事件拦截后无法完成/取消绘制）
        if tool.is_drawing:
            tool.cancel_drawing()
        plugin.show()

    def _show_levels_dialog(self) -> None:
        """显示色阶增强对话框（Plugin 即是弹窗）。"""
        tool = self.vm.tool
        if tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "提示", "请先加载图像和标注工具")
            return
        plugin = tool.get_plugin("levels")
        if plugin is not None:
            plugin.show()

    def _show_pencilset_dialog(self) -> None:
        """显示铅笔设置对话框（Plugin 即是弹窗）。"""
        tool = self.vm.tool
        if tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "操作失败", "请先打开项目或数据集")
            return
        plugin = tool.get_plugin("pencil")
        if plugin is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "提示", "当前工具不支持铅笔设置功能")
            return
        plugin.show()

    # ═══════════════════════════════════════════════════════
    # 键盘事件
    # ═══════════════════════════════════════════════════════

    def keyPressEvent(self, event) -> None:
        """捕获方向键，发射图像切换信号。

        上下/左右箭头分别对应上一张/下一张图像。
        Canvas 内也有相同的按键处理，此处覆盖面板级别的焦点场景
        （如 toolbar 按钮、类别列表等控件获得焦点时）。
        """
        if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Right):
            self.next_image_requested.emit()
            return
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Left):
            self.last_image_requested.emit()
            return
        super().keyPressEvent(event)

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        """关闭时清理插件弹窗。"""
        tool = self.vm.tool
        if tool is not None:
            for plugin_id in ("fast_select", "levels", "pencil"):
                p = tool.get_plugin(plugin_id)
                if p is not None:
                    p.close()
        super().closeEvent(event)
