"""标注面板 —— 自包含的标注 QWidget。

整合**顶部工具栏** + **AnnotationCanvas 画布** + **类别面板**为一个嵌入式面板。
直接持有 Tool 引用，通过 ``label_changed`` 信号直接对接 DatasetViewModel 保存标签。
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from openly.modules.annotation.views import annotation_panelQT_ui
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.ui.commons.binding import BindingGroup
from openly.ui.widgets.canvas.canvas import AnnotationCanvas
from openly.ui.widgets.editable_list import EditableListWidget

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

# ── Tool 类注册表 ─────────────────────────────────────────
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


class AnnotationPanel(QWidget):
    """自包含标注面板 —— 工具栏 + AnnotationCanvas + 类别面板。

    直接持有 Tool 引用，所有 Tool 操作由 Panel 方法执行。
    标签保存通过 ``label_changed`` 信号向外发射。
    """

    status_message = Signal(str)
    next_image_requested = Signal()
    last_image_requested = Signal()
    label_changed = Signal(AnnotationInstances)  # 标注保存数据 → OpenLYApplication._wire_all → DatasetViewModel.save_label

    def __init__(
        self,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._tool: AnnotationTool | None = None

        self._bindings = BindingGroup(self)

        # ── 工具对话框（懒创建） ──
        self._fastselect_view = None
        self._levels_view = None
        self._pencilset_view = None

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

        # ── 按钮连接 ──
        self._connect_buttons()

        # ── 初始画布 ──
        self._create_canvas()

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

    @property
    def tool(self) -> AnnotationTool | None:
        return self._tool

    # ═══════════════════════════════════════════════════════
    # Tool 生命周期
    # ═══════════════════════════════════════════════════════

    def set_tool(self, tool: AnnotationTool) -> None:
        """替换当前 Tool。断开旧 Tool 信号，连接 label_changed。"""
        if self._tool is not None:
            try:
                self._tool.Change_Label_Signal.disconnect(self.label_changed)
            except RuntimeError:
                pass
        self._tool = tool
        tool.Change_Label_Signal.connect(self.label_changed)
        if self._canvas is not None:
            self._canvas.set_tool(tool)

        # 按 Tool 的 Mixin 能力控制按钮可见性
        self.ui.Tool_fast_select_pb.setVisible(isinstance(tool, FastSelectMixin))
        self.ui.Tool_pencil_pb.setVisible(isinstance(tool, PencilMixin))

    def create_tool(self, task: str, parent=None) -> AnnotationTool:
        """根据 task 创建对应的 Tool 并设入 Panel。"""
        tool_cls = _TOOL_MAP.get(task, DetectTool)
        new_tool = tool_cls(parent)
        self.set_tool(new_tool)
        return new_tool

    # ═══════════════════════════════════════════════════════
    # Tool 操作方法（直接操作 Tool + UI，不经过信号）
    # ═══════════════════════════════════════════════════════

    def toggle_paint(self) -> None:
        """切换画笔模式。"""
        if self._tool is None:
            return
        names = self._tool.names if self._tool.names else {}
        if not names:
            return
        self._tool.paint_enabled = not self._tool.paint_enabled
        self.ui.Tool_paint_pb.setChecked(self._tool.paint_enabled)

    def activate_pen(self) -> None:
        """激活钢笔模式，关闭铅笔设置界面。"""
        if self._tool is None:
            return
        if hasattr(self._tool, 'openPen'):
            self._tool.openPen()
        self.ui.Tool_pen_pb.setChecked(True)
        self.ui.Tool_pencil_pb.setChecked(False)
        if self._pencilset_view is not None:
            self._pencilset_view.close()

    def activate_pencil(self) -> None:
        """激活铅笔模式并显示铅笔设置对话框（仅 segment 任务）。"""
        if self._tool is None:
            return
        if not hasattr(self._tool, 'openPencil'):
            return
        self._tool.openPencil()
        self.ui.Tool_pen_pb.setChecked(False)
        self.ui.Tool_pencil_pb.setChecked(True)
        self._show_pencilset_dialog()

    def toggle_show_pred(self) -> None:
        """切换预测显示。"""
        if self._tool is None:
            return
        self._tool.show_pred = not self._tool.show_pred
        self.ui.Tool_show_pred_pb.setChecked(self._tool.show_pred)
        if self._canvas:
            self._canvas.update()

    def toggle_show_true(self) -> None:
        """切换真实标签显示。"""
        if self._tool is None:
            return
        self._tool.show_true = not self._tool.show_true
        self.ui.Tool_show_true_pb.setChecked(self._tool.show_true)
        if self._canvas:
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # 数据操作
    # ═══════════════════════════════════════════════════════

    def load_instances(
        self,
        true_instances=None,
        pred_instances=None,
        im_file: str = "",
        img=None,
        train_val: str = "no_label",
    ) -> None:
        """加载标注实例到 Tool。"""
        if self._tool is not None:
            self._tool.load_instances(
                true_instances, pred_instances, im_file, img, train_val,
            )

    def emit_change(self) -> None:
        """触发 Tool 标注变更信号。"""
        if self._tool is not None:
            self._tool.emit_change()

    # ═══════════════════════════════════════════════════════
    # 类别列表显示
    # ═══════════════════════════════════════════════════════

    def refresh_class_list(self, names: list[str]) -> None:
        """刷新类别列表显示，颜色由 EditableListWidget 内部自动生成。"""
        self._class_widget.set_items(names, None)

    def select_class(self, row: int) -> None:
        """选中指定行。"""
        self._class_widget.select_item(row)

    # ═══════════════════════════════════════════════════════
    # 按钮连接
    # ═══════════════════════════════════════════════════════

    def _connect_buttons(self) -> None:
        self.ui.Tool_fast_select_pb.clicked.connect(self._show_fastselect_dialog)
        self.ui.Tool_levels_augment_pb.clicked.connect(self._show_levels_dialog)
        self.ui.Tool_pred_to_true_pb.clicked.connect(self._on_pred_to_true_clicked)
        self.ui.Tool_paint_pb.clicked.connect(self.toggle_paint)
        self.ui.Tool_pen_pb.clicked.connect(self.activate_pen)
        self.ui.Tool_pencil_pb.clicked.connect(self.activate_pencil)
        self.ui.Tool_show_pred_pb.clicked.connect(self.toggle_show_pred)
        self.ui.Tool_show_true_pb.clicked.connect(self.toggle_show_true)

    def _on_pred_to_true_clicked(self) -> None:
        """预测转真实标签 —— 将预测实例设为真实实例。"""
        if self._tool is None:
            return
        pred_instances = self._tool.pred_instances
        if pred_instances is None:
            return
        img_shape = (
            (self._canvas.img.shape[0], self._canvas.img.shape[1])
            if self._canvas and self._canvas.img is not None else (0, 0)
        )
        pred_instances.ori_shape = img_shape
        self.load_instances(
            true_instances=pred_instances,
            pred_instances=None,
            im_file=self._canvas.im_file if self._canvas else "",
            img=self._canvas.img if self._canvas else None,
        )
        if self._canvas:
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # Canvas 生命周期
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
        """加载图像到画布。instances 由外部单独加载。"""
        if self._canvas is not None:
            self._canvas.load_image(image_path)

    def reset_tool(self) -> None:
        """重置当前 Tool 状态，不清空图像。"""
        if self._tool is not None:
            self._tool.on_init()
            if self._canvas:
                self._canvas.update()

    def clear(self) -> None:
        if self._canvas:
            self._canvas.init()

    def update(self) -> None:
        super().update()
        if self._canvas:
            self._canvas.update()

    # ═══════════════════════════════════════════════════════
    # 工具对话框
    # ═══════════════════════════════════════════════════════

    def _show_fastselect_dialog(self) -> None:
        if not isinstance(self._tool, FastSelectMixin):
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "提示", "当前工具不支持快速选择功能")
            return
        if self._fastselect_view is None:
            from openly.modules.annotation.views.fastselect_view import FastSelectDialog
            self._fastselect_view = FastSelectDialog(self)
        self._fastselect_view.set_mixin(self._tool)
        self._fastselect_view.show()

    def _show_levels_dialog(self) -> None:
        if self._tool is None:
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "提示", "请先加载图像和标注工具")
            return
        if self._levels_view is None:
            from openly.modules.annotation.views.levels_view import LevelsAugmentDialog
            self._levels_view = LevelsAugmentDialog(self)
        self._levels_view.set_mixin(self._tool)
        self._levels_view.show()

    def _show_pencilset_dialog(self) -> None:
        if not isinstance(self._tool, PencilMixin):
            from openly.ui.framework.dialogs import MessageDialog
            MessageDialog.warning(self, "提示", "当前工具不支持铅笔设置功能")
            return
        if self._pencilset_view is None:
            from openly.modules.annotation.views.pencilset_view import PencilSetDialog
            self._pencilset_view = PencilSetDialog(self)
        self._pencilset_view.set_mixin(self._tool)
        self._pencilset_view.show()


    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        for dlg in (self._fastselect_view, self._levels_view, self._pencilset_view):
            if dlg is not None:
                dlg.close()
        super().closeEvent(event)
