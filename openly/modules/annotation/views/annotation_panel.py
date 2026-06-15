"""标注面板 —— 自包含的标注 QWidget。

整合**顶部工具栏** + **图像 Label** + **类别面板**为一个嵌入式面板。
替代旧 ``AnnotationCanvasView(QObject)`` + training 模块分散控件的架构。

MVVM 原则：Panel 持有 UI 控件树，通过 PainterViewModel 管理标注状态，
通过 ClassesViewModel 管理类别数据。所有业务逻辑委托给 ViewModel。

UI 布局由 Qt Designer 定义（``annotation_panelQT.ui``），
对应的 ``annotation_panelQT_ui.py`` 由 pyside6-uic 编译生成。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

from openly.modules.annotation.views import annotation_panelQT_ui
from openly.ui.commons.binding import BindingGroup
from openly.ui.widgets.labels import (
    QTransformerLabel,
    QFastSelectLabel,
    DetectTransformerLabel,
    SegmentTransformerLabel,
    KeypointsTransformerLabel,
    ObbTransformerLabel,
    ClassifyTransformerLabel,
)


class AnnotationPanel(QWidget):
    """自包含标注面板 —— 工具栏 + 画布 + 类别面板。

    信号（供 shell 连接）:
        status_message: 状态栏消息。
        class_selected: 类别被选中。
        next_image_requested: 请求下一张图像。
        last_image_requested: 请求上一张图像。
    """

    status_message = Signal(str)
    class_selected = Signal(int)
    next_image_requested = Signal()
    last_image_requested = Signal()

    def __init__(
        self,
        painter_vm=None,
        classes_vm=None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._painter_vm = painter_vm
        self._classes_vm = classes_vm
        self._current_task: str = "detect"

        # ── 双向绑定组（生命周期随自身销毁自动释放） ──
        self._bindings = BindingGroup(self)

        # ── 工具对话框（懒创建） ──
        self._fastselect_view = None
        self._fastselect_vm = None
        self._levels_view = None
        self._levels_vm = None
        self._pencilset_view = None
        self._pencilset_vm = None

        # ── 控件引用 ──
        self._img_label: QFastSelectLabel | None = None
        self._classes_view = None

        # ── 从 Designer UI 文件加载布局 ──
        self.ui = annotation_panelQT_ui.Ui_AnnotationPanel()
        self.ui.setupUi(self)
        self.setObjectName("annotation_panel")

        # label_container 占满主区域剩余空间（stretch=1）
        self.ui.main_area_layout.setStretchFactor(self.ui.label_container, 1)

        # ── 动态添加 ClassesView（若传入了 classes_vm） ──
        if self._classes_vm:
            from openly.modules.annotation.views.classes_view import ClassesView
            self._classes_view = ClassesView(self._classes_vm, self)
            self.ui.main_area_layout.addWidget(self._classes_view.widget)

        # ── 连接工具栏按钮 ──
        self._connect_buttons()

        # ── 初始默认画布 ──
        self.set_label_by_task("detect")

        # ── 桥接 PainterViewModel → 控件 ──
        if self._painter_vm:
            self._wire_painter()

    # ═══════════════════════════════════════════════════════
    # 兼容属性（替代旧 AnnotationCanvasView）
    # ═══════════════════════════════════════════════════════

    @property
    def widget(self) -> QWidget:
        """返回自身（兼容旧 canvas_view.widget）。"""
        return self

    @property
    def img_label(self) -> QFastSelectLabel | None:
        return self._img_label

    @property
    def current_task(self) -> str:
        return self._current_task

    # ═══════════════════════════════════════════════════════
    # 工具栏 ── 按钮引用来自 Designer UI
    # ═══════════════════════════════════════════════════════

    def _connect_buttons(self) -> None:
        """连接工具栏按钮 → ViewModel 方法。

        有 VM 时 paint/pen/pencil 由 bind() 通过 toggled 接管，不连 clicked。
        无 VM 时使用 clicked → 手动回退 handler。
        """
        if self._painter_vm:
            # VM 路径：bind() 处理双向绑定
            pass
        else:
            # 无 VM 回退
            self.ui.Tool_paint_pb.clicked.connect(self._on_paint_clicked)
            self.ui.Tool_pencil_pb.clicked.connect(self._on_pencil_clicked)
            self.ui.Tool_pen_pb.clicked.connect(self._on_pen_clicked)
        # Fast Select
        self.ui.Tool_fast_select_pb.clicked.connect(self._show_fastselect_dialog)
        # Levels
        self.ui.Tool_levels_augment_pb.clicked.connect(self._show_levels_dialog)
        # Show Pred
        self.ui.Tool_show_pred_pb.clicked.connect(self._on_show_pred_clicked)
        # Show True
        self.ui.Tool_show_true_pb.clicked.connect(self._on_show_true_clicked)
        # Pred to True
        self.ui.Tool_pred_to_true_pb.clicked.connect(self._on_pred_to_true_clicked)

    # ── 按钮槽（无 VM 回退） ──

    def _on_paint_clicked(self) -> None:
        """无 VM 回退：直接操作 img_label。"""
        if self._img_label:
            self._img_label.paint = not self._img_label.paint
            self.ui.Tool_paint_pb.setChecked(self._img_label.paint)

    def _on_pencil_clicked(self) -> None:
        """无 VM 回退：直接操作 img_label。"""
        if self._img_label:
            self._img_label.openPencil()
            self.ui.Tool_pencil_pb.setChecked(True)
            self.ui.Tool_pen_pb.setChecked(False)

    def _on_pen_clicked(self) -> None:
        """无 VM 回退：直接操作 img_label。"""
        if self._img_label:
            self._img_label.openPen()
            self.ui.Tool_pen_pb.setChecked(True)
            self.ui.Tool_pencil_pb.setChecked(False)

    def _on_show_pred_clicked(self) -> None:
        if self._painter_vm and self._img_label:
            self._painter_vm.toggle_show_pred(self._img_label.show_pred)
        elif self._img_label:
            self._img_label.show_pred = not self._img_label.show_pred
            self._img_label.update()

    def _on_show_true_clicked(self) -> None:
        if self._painter_vm and self._img_label:
            self._painter_vm.toggle_show_true(self._img_label.show_true)
        elif self._img_label:
            self._img_label.show_true = not self._img_label.show_true
            self._img_label.update()

    def _on_pred_to_true_clicked(self) -> None:
        if not self._img_label or not self._painter_vm:
            return
        pred_label = getattr(self._img_label, 'pred_label', None)
        im_file = getattr(self._img_label, 'im_file', '')
        img = getattr(self._img_label, 'img', None)
        img_shape = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
        self._painter_vm.pred_to_true(pred_label, im_file, img_shape)

    # ═══════════════════════════════════════════════════════
    # PainterViewModel 信号 → 控件
    # ═══════════════════════════════════════════════════════

    def _wire_painter(self) -> None:
        """桥接 PainterViewModel ↔ 工具栏按钮 + img_label。

        模式按钮用 bind('checked') 双向绑定：
          - widget toggled → vm.set_xxx()
          - vm.set_prop() → property_changed → btn.setChecked（bind 自动处理）
          - pen/pencil 不可取消 → bind re-sync 自动恢复
        """
        self._bindings.clear()
        g = self._bindings
        vm = self._painter_vm

        # 双向：按钮 checked ↔ VM 属性
        g.bind(self.ui.Tool_paint_pb, 'checked',
               to_vm=vm.set_paint, vm=vm, vm_prop='paint_active')

        g.bind(self.ui.Tool_pen_pb, 'checked',
               to_vm=lambda v: vm.set_pen() if v else None,
               vm=vm, vm_prop='pen_active')

        g.bind(self.ui.Tool_pencil_pb, 'checked',
               to_vm=lambda v: vm.set_pencil(self._current_task) if v else None,
               vm=vm, vm_prop='pencil_active')

        # VM 属性变更 → img_label 副作用
        vm.property_changed.connect(self._on_vm_prop_changed)

        # 动作信号（非属性变更，保留显式连接）
        vm.show_pred_changed.connect(self._on_show_pred_changed)
        vm.show_true_changed.connect(self._on_show_true_changed)
        vm.pred_to_true_requested.connect(self._on_pred_to_true)

        # class_selected → classes_view
        if self._classes_view:
            self.class_selected.connect(self._classes_view.show_class)

        self._sync_show_states()

    def _on_vm_prop_changed(self, name: str, value: object) -> None:
        """VM 属性变更 → img_label 副作用。

        按钮 checked 状态由 bind() 自动同步，此处只处理 img_label。
        """
        if self._img_label is None:
            return
        if name == 'paint_active':
            self._img_label.paint = value
        elif name == 'pen_active' and value:
            self._img_label.use_pencil = False
            self._img_label.use_pen = True
            self._img_label.openPen()
        elif name == 'pencil_active' and value:
            self._img_label.use_pencil = True
            self._img_label.use_pen = False
            self._img_label.openPencil()

    def _on_show_pred_changed(self, show: bool) -> None:
        self.ui.Tool_show_pred_pb.setChecked(show)
        if self._img_label:
            self._img_label.show_pred = show
            self._img_label.update()

    def _on_show_true_changed(self, show: bool) -> None:
        self.ui.Tool_show_true_pb.setChecked(show)
        if self._img_label:
            self._img_label.show_true = show
            self._img_label.update()

    def _on_pred_to_true(self, pred_data: dict) -> None:
        if self._img_label and pred_data:
            self._img_label.load_image(self._img_label.im_file, pred_data)
            self._img_label.pred_label = None
            self._img_label.update()

    def _sync_show_states(self) -> None:
        """从 img_label 同步 show_pred / show_true 按钮状态。

        VM 属性按钮的同步已由 BindingGroup.bind() 自动处理。
        """
        if self._img_label:
            self.ui.Tool_show_pred_pb.setChecked(getattr(self._img_label, 'show_pred', False))
            self.ui.Tool_show_true_pb.setChecked(getattr(self._img_label, 'show_true', True))

    # ═══════════════════════════════════════════════════════
    # 任务切换 & 图像加载
    # ═══════════════════════════════════════════════════════

    def set_label_by_task(self, task: str) -> None:
        """根据任务类型创建对应的 label 控件。

        支持的 task: detect, v5detect, rt-detr, segment, v5segment,
                      obb, pose, classify
        """
        self._current_task = task

        task_map = {
            "detect": DetectTransformerLabel,
            "v5detect": DetectTransformerLabel,
            "rt-detr": DetectTransformerLabel,
            "segment": SegmentTransformerLabel,
            "v5segment": SegmentTransformerLabel,
            "obb": ObbTransformerLabel,
            "pose": KeypointsTransformerLabel,
            "classify": ClassifyTransformerLabel,
        }
        label_cls = task_map.get(task, QTransformerLabel)

        # 清理旧控件
        if self._img_label:
            self._img_label.Show_Status_Signal.disconnect()
            self._img_label.Show_Classes_Signal.disconnect()
            if hasattr(self._img_label, 'Next_Image_Signal'):
                self._img_label.Next_Image_Signal.disconnect()
            if hasattr(self._img_label, 'Last_Image_Signal'):
                self._img_label.Last_Image_Signal.disconnect()
            self.ui.label_grid_layout.removeWidget(self._img_label)
            self._img_label.deleteLater()

        # 创建新控件
        self._img_label = label_cls(self.ui.label_container)
        self._img_label.setObjectName("image_label")
        self._img_label.Show_Status_Signal.connect(self.status_message)
        self._img_label.Show_Classes_Signal.connect(self.class_selected)
        if hasattr(self._img_label, 'Next_Image_Signal'):
            self._img_label.Next_Image_Signal.connect(self.next_image_requested)
        if hasattr(self._img_label, 'Last_Image_Signal'):
            self._img_label.Last_Image_Signal.connect(self.last_image_requested)

        self.ui.label_grid_layout.addWidget(self._img_label, 0, 0, 1, 1)

        # 重新桥接 VM 信号 + 同步按钮状态
        if self._painter_vm:
            self._wire_painter()

    def load_image(self, img_info: dict, true_label: dict | None = None) -> None:
        """加载图像和标签到画布。"""
        if self._img_label is None:
            return
        self._img_label.init()
        if true_label is None:
            self._img_label.update_img_info(img_info)
        else:
            self._img_label.load_image(true_label["im_file"], img_info)

    def update_img_info(self, img_info: dict) -> None:
        """仅更新图像元信息。"""
        if self._img_label:
            self._img_label.update_img_info(img_info)

    def clear(self) -> None:
        """清空画布。"""
        if self._img_label:
            self._img_label.init()

    def update(self) -> None:
        """触发重绘。"""
        super().update()
        if self._img_label:
            self._img_label.update()

    # ═══════════════════════════════════════════════════════
    # 工具对话框（懒创建）
    # ═══════════════════════════════════════════════════════

    def _show_fastselect_dialog(self) -> None:
        """懒创建并显示快速选择对话框。"""
        if self._fastselect_view is None:
            from openly.modules.annotation.models.fastselect_model import FastSelectModel
            from openly.modules.annotation.viewmodels.fastselect_vm import FastSelectViewModel
            from openly.modules.annotation.views.fastselect_view import FastSelectView

            model = FastSelectModel()
            self._fastselect_vm = FastSelectViewModel(model, self)
            self._fastselect_view = FastSelectView(self._fastselect_vm, self)
            self._fastselect_view.set_img_label(self._img_label)
        self._fastselect_view.show()

    def _show_levels_dialog(self) -> None:
        """懒创建并显示色阶增强对话框。"""
        if self._levels_view is None:
            from openly.modules.annotation.models.levels_model import LevelsModel
            from openly.modules.annotation.viewmodels.levels_vm import LevelsAugmentViewModel
            from openly.modules.annotation.views.levels_view import LevelsAugmentView

            model = LevelsModel()
            self._levels_vm = LevelsAugmentViewModel(model, self)
            self._levels_view = LevelsAugmentView(self._levels_vm, self)
            self._levels_view.set_img_label(self._img_label)
        self._levels_view.show()

    # ═══════════════════════════════════════════════════════
    # 工具面板绑定（兼容旧 API）
    # ═══════════════════════════════════════════════════════

    def bind_tool_panels(
        self,
        levels_view=None,
        fastselect_view=None,
        pencilset_view=None,
    ) -> None:
        """为外部创建的工具面板提供 img_label 引用（兼容旧 API）。"""
        if levels_view and hasattr(levels_view, 'set_img_label'):
            levels_view.set_img_label(self._img_label)
            self._levels_view = levels_view
        if fastselect_view and hasattr(fastselect_view, 'set_img_label'):
            fastselect_view.set_img_label(self._img_label)
            self._fastselect_view = fastselect_view
        if pencilset_view and hasattr(pencilset_view, 'set_img_label'):
            pencilset_view.set_img_label(self._img_label)
            self._pencilset_view = pencilset_view

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def closeEvent(self, event) -> None:
        """关闭面板时清理工具对话框。"""
        for dlg in (self._fastselect_view, self._levels_view, self._pencilset_view):
            if dlg is not None:
                dlg.close()
        super().closeEvent(event)
