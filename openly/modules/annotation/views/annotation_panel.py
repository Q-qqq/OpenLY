"""标注面板 —— 自包含的标注 QWidget。

整合**顶部工具栏** + **AnnotationCanvas 画布** + **类别面板**为一个嵌入式面板。

**MVVM 原则**：Panel 不持有 Tool 引用，不直接操作 Tool。
所有 Tool 交互通过 PainterViewModel 的方法和信号完成。
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from openly.modules.annotation.views import annotation_panelQT_ui
from openly.ui.commons.binding import BindingGroup
from openly.ui.widgets.canvas.canvas import AnnotationCanvas
from openly.ui.widgets.editable_list import EditableListWidget

# ── Tool 类（仅用于 VM 注册） ──
from openly.modules.annotation.viewmodels.detect_tool import DetectTool
from openly.modules.annotation.viewmodels.segment_tool import SegmentTool
from openly.modules.annotation.viewmodels.keypoint_tool import KeypointTool
from openly.modules.annotation.viewmodels.obb_tool import ObbTool
from openly.modules.annotation.viewmodels.classify_tool import ClassifyTool
from openly.modules.annotation.viewmodels.annotation_tool import AnnotationTool
from openly.modules.annotation.viewmodels.painter_vm import PainterViewModel

# ── 注册 Tool 类到 VM ──
PainterViewModel._TOOL_MAP.update({
    "detect": DetectTool,
    "v5detect": DetectTool,
    "rt-detr": DetectTool,
    "segment": SegmentTool,
    "v5segment": SegmentTool,
    "obb": ObbTool,
    "pose": KeypointTool,
    "classify": ClassifyTool,
})


class AnnotationPanel(QWidget):
    """自包含标注面板 —— 工具栏 + AnnotationCanvas + 类别面板。

    Tool 由 PainterViewModel 管理，Panel 仅通过 VM 信号/方法交互。
    类别列表为纯显示+选中，增删改由外部（DatasetService）负责。
    """

    status_message = Signal(str)
    class_selected = Signal(int)
    next_image_requested = Signal()
    last_image_requested = Signal()

    def __init__(
        self,
        painter_vm: PainterViewModel | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._painter_vm = painter_vm

        self._bindings = BindingGroup(self)

        # ── 工具对话框（懒创建） ──
        self._fastselect_view = None
        self._levels_view = None
        self._pencilset_view = None

        # ── 画布（Panel 持有 Canvas，Tool 由 VM 管理） ──
        self._canvas: AnnotationCanvas | None = None

        # ── Designer UI ──
        self.ui = annotation_panelQT_ui.Ui_AnnotationPanel()
        self.ui.setupUi(self)
        self.setObjectName("annotation_panel")
        self.ui.main_area_layout.setStretchFactor(self.ui.Canvas_container, 1)

        # ── 类别列表控件（纯显示+选中） ──
        self._class_widget = EditableListWidget(self)
        self.ui.main_area_layout.addWidget(self._class_widget)

        # ── 按钮 ──
        self._connect_buttons()

        # ── 初始画布 ──
        self._create_canvas()

        # ── VM 信号 → Panel ──
        if self._painter_vm:
            self._wire_painter()

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def widget(self) -> QWidget:
        return self

    @property
    def canvas(self) -> AnnotationCanvas | None:
        return self._canvas

    @property
    def img_label(self):
        """向后兼容：返回画布。"""
        return self._canvas

    # ═══════════════════════════════════════════════════════
    # 类别列表显示
    # ═══════════════════════════════════════════════════════

    def refresh_class_list(
        self, names: list[str], colors: dict[str, object]
    ) -> None:
        """刷新类别列表显示（由 AnnotationService 调用）。

        Args:
            names: 类别名称列表。
            colors: {name: QColor} 映射。
        """
        color_list = [colors.get(n, None) for n in names] if colors else None
        self._class_widget.set_items(names, color_list)

    def select_class(self, row: int) -> None:
        """选中指定行（由 PainterVM 触发）。"""
        self._class_widget.select_item(row)

    # ═══════════════════════════════════════════════════════
    # 按钮连接（全部指向 VM 方法，不触碰 Tool）
    # ═══════════════════════════════════════════════════════

    def _connect_buttons(self) -> None:
        self.ui.Tool_fast_select_pb.clicked.connect(self._show_fastselect_dialog)
        self.ui.Tool_levels_augment_pb.clicked.connect(self._show_levels_dialog)
        self.ui.Tool_pred_to_true_pb.clicked.connect(self._on_pred_to_true_clicked)
        # show_pred / show_true / paint / pen / pencil → _wire_painter 中连 VM

    def _on_pred_to_true_clicked(self) -> None:
        if self._painter_vm is None:
            return
        tool = self._painter_vm.tool
        if tool is None:
            return
        pred_instances = tool.pred_instances
        pred_label = (
            {"instances": pred_instances, "names": tool.names}
            if pred_instances else None
        )
        im_file = self._canvas.im_file if self._canvas else ""
        img_shape = (
            (self._canvas.img.shape[0], self._canvas.img.shape[1])
            if self._canvas and self._canvas.img is not None else (0, 0)
        )
        self._painter_vm.pred_to_true(pred_label, im_file, img_shape)

    # ═══════════════════════════════════════════════════════
    # VM 信号 → Panel UI 更新
    # ═══════════════════════════════════════════════════════

    def _wire_painter(self) -> None:
        """绑定 VM 信号 → Panel UI，按钮 → VM 方法。"""
        self._bindings.clear()
        vm = self._painter_vm

        # 按钮 → VM 方法
        self.ui.Tool_paint_pb.clicked.connect(vm.toggle_paint)
        self.ui.Tool_pen_pb.clicked.connect(vm.activate_pen)
        self.ui.Tool_pencil_pb.clicked.connect(vm.activate_pencil)
        self.ui.Tool_show_pred_pb.clicked.connect(vm.toggle_show_pred)
        self.ui.Tool_show_true_pb.clicked.connect(vm.toggle_show_true)

        # VM 信号 → UI
        vm.paint_changed.connect(self.ui.Tool_paint_pb.setChecked)
        vm.pen_active_changed.connect(self._on_pen_active_changed)
        vm.pencil_active_changed.connect(self.ui.Tool_pencil_pb.setChecked)
        vm.show_pred_changed.connect(self.ui.Tool_show_pred_pb.setChecked)
        vm.show_pred_changed.connect(lambda _: self._canvas.update() if self._canvas else None)
        vm.show_true_changed.connect(self.ui.Tool_show_true_pb.setChecked)
        vm.show_true_changed.connect(lambda _: self._canvas.update() if self._canvas else None)
        vm.tool_changed.connect(self._on_tool_changed)
        vm.class_selected.connect(self.class_selected)
        vm.pred_to_true_requested.connect(self._on_pred_to_true)

        # VM class_selected → 高亮类别列表
        self.class_selected.connect(self._class_widget.select_item)

    def _on_pen_active_changed(self, active: bool) -> None:
        self.ui.Tool_pen_pb.setChecked(active)

    def _on_tool_changed(self, tool: AnnotationTool) -> None:
        """VM 中 Tool 变更 → Canvas 同步。"""
        if self._canvas is not None:
            self._canvas.set_tool(tool)

    def _on_pred_to_true(self, pred_data: dict) -> None:
        if self._canvas and pred_data:
            self._canvas.load_image(pred_data["im_file"])
            self._painter_vm.load_instances(
                true_instances=pred_data.get("instances"),
                pred_instances=None,
                im_file=pred_data.get("im_file", ""),
                img=self._canvas.img,
            )
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # Canvas & Tool 生命周期
    # ═══════════════════════════════════════════════════════

    def _create_canvas(self) -> None:
        """创建并放置 AnnotationCanvas。"""
        if self._canvas is not None:
            self._canvas.Next_Image_Signal.disconnect()
            self._canvas.Last_Image_Signal.disconnect()
            self._canvas.Show_Status_Signal.disconnect()
            self.ui.label_grid_layout.removeWidget(self._canvas)
            self._canvas.deleteLater()

        self._canvas = AnnotationCanvas(self.ui.Canvas_container)
        self._canvas.setObjectName("annotation_canvas")
        self._canvas.Next_Image_Signal.connect(self.next_image_requested)
        self._canvas.Last_Image_Signal.connect(self.last_image_requested)
        self._canvas.Show_Status_Signal.connect(self.status_message)
        self.ui.label_grid_layout.addWidget(self._canvas, 0, 0, 1, 1)

    def load_image(self, image_path: str) -> None:
        """加载图像到画布。instances 由 VM 单独加载。"""
        if self._canvas is not None:
            self._canvas.load_image(image_path)

    def clear(self) -> None:
        if self._canvas:
            self._canvas.init()

    def update(self) -> None:
        super().update()
        if self._canvas:
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # 工具对话框（读取 vm.tool 状态，不修改 Tool）
    # ═══════════════════════════════════════════════════════

    def _show_fastselect_dialog(self) -> None:
        if self._fastselect_view is None:
            from openly.modules.annotation.views.fastselect_view import FastSelectDialog

            self._fastselect_view = FastSelectDialog(self)

        tool = self._painter_vm.tool if self._painter_vm else None
        if tool is not None:
            self._fastselect_view.set_mixin(tool)
            self._fastselect_view.set_image(
                self._canvas.img if self._canvas else None,
            )
        self._fastselect_view.show()

    def _show_levels_dialog(self) -> None:
        if self._levels_view is None:
            from openly.modules.annotation.views.levels_view import LevelsAugmentDialog

            self._levels_view = LevelsAugmentDialog(self)
        tool = self._painter_vm.tool if self._painter_vm else None
        if tool is not None:
            self._levels_view.set_tool(tool)
        if self._canvas is not None:
            self._levels_view.set_image(self._canvas.img)
        self._levels_view.show()

    # ═══════════════════════════════════════════════════════
    # 兼容旧 API
    # ═══════════════════════════════════════════════════════

    def bind_tool_panels(
        self,
        levels_view=None,
        fastselect_view=None,
        pencilset_view=None,
    ) -> None:
        tool = self._painter_vm.tool if self._painter_vm else None
        if levels_view is not None:
            if hasattr(levels_view, 'set_tool') and tool is not None:
                levels_view.set_tool(tool)
            if hasattr(levels_view, 'set_image') and self._canvas is not None:
                levels_view.set_image(self._canvas.img)
            self._levels_view = levels_view
        if fastselect_view is not None:
            if hasattr(fastselect_view, 'set_mixin') and tool is not None:
                fastselect_view.set_mixin(tool)
            self._fastselect_view = fastselect_view
        if pencilset_view is not None:
            if hasattr(pencilset_view, 'set_img_label') and tool is not None:
                pencilset_view.set_img_label(tool)
            self._pencilset_view = pencilset_view

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        for dlg in (self._fastselect_view, self._levels_view, self._pencilset_view):
            if dlg is not None:
                dlg.close()
        super().closeEvent(event)
