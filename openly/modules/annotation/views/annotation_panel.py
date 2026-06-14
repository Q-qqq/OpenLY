"""标注面板 —— 自包含的标注 QWidget。

整合**顶部工具栏** + **图像 Label** + **类别面板**为一个嵌入式面板。
替代旧 ``AnnotationCanvasView(QObject)`` + training 模块分散控件的架构。

MVVM 原则：Panel 持有 UI 控件树，通过 PainterViewModel 管理标注状态，
通过 ClassesViewModel 管理类别数据。所有业务逻辑委托给 ViewModel。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QFrame, QSpacerItem, QSizePolicy,
)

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
        self.setObjectName("annotation_panel")

        self._painter_vm = painter_vm
        self._classes_vm = classes_vm
        self._current_task: str = "detect"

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

        # ── 构建布局 ──
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._create_toolbar()
        self._create_main_area()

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
    # 工具栏
    # ═══════════════════════════════════════════════════════

    def _create_toolbar(self) -> None:
        """创建顶部标注操作工具栏。"""
        toolbar = QWidget()
        toolbar.setObjectName("annotation_toolbar")
        toolbar.setFixedHeight(36)

        tbar_layout = QHBoxLayout(toolbar)
        tbar_layout.setContentsMargins(6, 2, 6, 2)
        tbar_layout.setSpacing(4)

        font = QFont()
        font.setFamilies(["Arial"])
        font.setPointSize(9)

        # ── 标注 (Paint) ──
        self._paint_btn = QPushButton("标注")
        self._paint_btn.setObjectName("Tool_paint_pb")
        self._paint_btn.setCheckable(True)
        self._paint_btn.setMinimumWidth(50)
        self._paint_btn.setFont(font)
        self._paint_btn.setToolTip("标注模式 (绘制检测框)")
        tbar_layout.addWidget(self._paint_btn)

        # ── 铅笔 (Pencil) ──
        self._pencil_btn = QPushButton("铅笔")
        self._pencil_btn.setObjectName("Tool_pencil_pb")
        self._pencil_btn.setCheckable(True)
        self._pencil_btn.setMinimumWidth(50)
        self._pencil_btn.setFont(font)
        self._pencil_btn.setToolTip("铅笔模式 (分割任务)")
        tbar_layout.addWidget(self._pencil_btn)

        # ── 钢笔 (Pen) ──
        self._pen_btn = QPushButton("钢笔")
        self._pen_btn.setObjectName("Tool_pen_pb")
        self._pen_btn.setCheckable(True)
        self._pen_btn.setMinimumWidth(50)
        self._pen_btn.setFont(font)
        self._pen_btn.setToolTip("钢笔模式 (分割描点)")
        tbar_layout.addWidget(self._pen_btn)

        # ── 分隔线 ──
        tbar_layout.addWidget(self._create_separator())

        # ── 快速选择 ──
        self._fastselect_btn = QPushButton("快速选择")
        self._fastselect_btn.setObjectName("Tool_fast_select_pb")
        self._fastselect_btn.setMinimumWidth(68)
        self._fastselect_btn.setFont(font)
        self._fastselect_btn.setToolTip("快速选择工具 (阈值/grabcut/floodfill)")
        tbar_layout.addWidget(self._fastselect_btn)

        # ── 色阶 ──
        self._levels_btn = QPushButton("色阶")
        self._levels_btn.setObjectName("Tool_levels_augment_pb")
        self._levels_btn.setMinimumWidth(50)
        self._levels_btn.setFont(font)
        self._levels_btn.setToolTip("色阶增强")
        tbar_layout.addWidget(self._levels_btn)

        # ── 分隔线 ──
        tbar_layout.addWidget(self._create_separator())

        # ── 显示预测 (P) ──
        self._show_pred_btn = QPushButton("P")
        self._show_pred_btn.setObjectName("Tool_show_pred_pb")
        self._show_pred_btn.setCheckable(True)
        self._show_pred_btn.setMinimumWidth(30)
        self._show_pred_btn.setMaximumWidth(36)
        self._show_pred_btn.setFont(font)
        self._show_pred_btn.setToolTip("显示/隐藏预测标签")
        tbar_layout.addWidget(self._show_pred_btn)

        # ── 显示真实标签 (T) ──
        self._show_true_btn = QPushButton("T")
        self._show_true_btn.setObjectName("Tool_show_true_pb")
        self._show_true_btn.setCheckable(True)
        self._show_true_btn.setChecked(True)
        self._show_true_btn.setMinimumWidth(30)
        self._show_true_btn.setMaximumWidth(36)
        self._show_true_btn.setFont(font)
        self._show_true_btn.setToolTip("显示/隐藏真实标签")
        tbar_layout.addWidget(self._show_true_btn)

        # ── 预测转真实 (P→T) ──
        self._pred2true_btn = QPushButton("P→T")
        self._pred2true_btn.setObjectName("Tool_pred_to_true_pb")
        self._pred2true_btn.setMinimumWidth(50)
        self._pred2true_btn.setFont(font)
        self._pred2true_btn.setToolTip("将预测结果转为真实标签")
        tbar_layout.addWidget(self._pred2true_btn)

        # ── 弹性空间 ──
        tbar_layout.addItem(QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))

        self._layout.addWidget(toolbar)

        # ── 连接按钮 ──
        self._connect_buttons()

    @staticmethod
    def _create_separator() -> QFrame:
        """创建竖线分隔符。"""
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        line.setFixedWidth(2)
        return line

    def _connect_buttons(self) -> None:
        """连接工具栏按钮到 ViewModel 方法。"""
        # Paint
        self._paint_btn.clicked.connect(self._on_paint_clicked)
        # Pencil
        self._pencil_btn.clicked.connect(self._on_pencil_clicked)
        # Pen
        self._pen_btn.clicked.connect(self._on_pen_clicked)
        # Fast Select
        self._fastselect_btn.clicked.connect(self._show_fastselect_dialog)
        # Levels
        self._levels_btn.clicked.connect(self._show_levels_dialog)
        # Show Pred
        self._show_pred_btn.clicked.connect(self._on_show_pred_clicked)
        # Show True
        self._show_true_btn.clicked.connect(self._on_show_true_clicked)
        # Pred to True
        self._pred2true_btn.clicked.connect(self._on_pred_to_true_clicked)

    # ── 按钮槽（不依赖 VM 的备选路径） ──

    def _on_paint_clicked(self) -> None:
        if self._painter_vm:
            self._painter_vm.toggle_paint()
        elif self._img_label:
            self._img_label.paint = not self._img_label.paint
            self._paint_btn.setChecked(self._img_label.paint)

    def _on_pencil_clicked(self) -> None:
        if self._painter_vm:
            self._painter_vm.toggle_pencil(self._current_task)
        elif self._img_label:
            self._img_label.openPencil()
            self._pencil_btn.setChecked(True)
            self._pen_btn.setChecked(False)

    def _on_pen_clicked(self) -> None:
        if self._painter_vm:
            self._painter_vm.toggle_pen()
        elif self._img_label:
            self._img_label.openPen()
            self._pen_btn.setChecked(True)
            self._pencil_btn.setChecked(False)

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
    # 主区域（Label + ClassesView）
    # ═══════════════════════════════════════════════════════

    def _create_main_area(self) -> None:
        """创建主区域：左侧 label 容器 + 右侧类别面板。"""
        main_area = QWidget()
        main_area.setObjectName("annotation_main_area")

        main_layout = QHBoxLayout(main_area)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Label 容器 ──
        self._label_container = QWidget()
        self._label_container.setObjectName("label_container")
        self._label_layout = QGridLayout(self._label_container)
        self._label_layout.setContentsMargins(2, 2, 2, 2)
        self._label_layout.setObjectName("label_grid_layout")

        main_layout.addWidget(self._label_container, 1)

        # ── ClassesView（若传入了 classes_vm） ──
        if self._classes_vm:
            from openly.modules.annotation.views.classes_view import ClassesView
            self._classes_view = ClassesView(self._classes_vm, self)
            main_layout.addWidget(self._classes_view.widget)

        self._layout.addWidget(main_area, 1)

    # ═══════════════════════════════════════════════════════
    # PainterViewModel 信号 → 控件
    # ═══════════════════════════════════════════════════════

    def _wire_painter(self) -> None:
        """桥接 PainterViewModel 状态信号到 img_label 和工具栏按钮。"""
        vm = self._painter_vm
        vm.paint_mode_changed.connect(self._on_paint_changed)
        vm.pen_mode_changed.connect(self._on_pen_changed)
        vm.pencil_mode_changed.connect(self._on_pencil_changed)
        vm.show_pred_changed.connect(self._on_show_pred_changed)
        vm.show_true_changed.connect(self._on_show_true_changed)
        vm.pred_to_true_requested.connect(self._on_pred_to_true)

        # class_selected → classes_view
        if self._classes_view:
            self.class_selected.connect(self._classes_view.show_class)

        self._sync_button_states()

    def _on_paint_changed(self, active: bool) -> None:
        self._paint_btn.setChecked(active)
        if self._img_label:
            self._img_label.paint = active

    def _on_pen_changed(self, active: bool) -> None:
        self._pen_btn.setChecked(active)
        if self._img_label and active:
            self._img_label.use_pencil = False
            self._img_label.use_pen = True
            self._img_label.openPen()

    def _on_pencil_changed(self, active: bool) -> None:
        self._pencil_btn.setChecked(active)
        if self._img_label and active:
            self._img_label.use_pencil = True
            self._img_label.use_pen = False
            self._img_label.openPencil()

    def _on_show_pred_changed(self, show: bool) -> None:
        self._show_pred_btn.setChecked(show)
        if self._img_label:
            self._img_label.show_pred = show
            self._img_label.update()

    def _on_show_true_changed(self, show: bool) -> None:
        self._show_true_btn.setChecked(show)
        if self._img_label:
            self._img_label.show_true = show
            self._img_label.update()

    def _on_pred_to_true(self, pred_data: dict) -> None:
        if self._img_label and pred_data:
            self._img_label.load_image(self._img_label.im_file, pred_data)
            self._img_label.pred_label = None
            self._img_label.update()

    def _sync_button_states(self) -> None:
        """从 VM 状态同步所有 checkable 按钮。"""
        vm = self._painter_vm
        if vm:
            self._paint_btn.setChecked(vm.paint_active)
            self._pen_btn.setChecked(vm.pen_active)
            self._pencil_btn.setChecked(vm.pencil_active)
        if self._img_label:
            self._show_pred_btn.setChecked(getattr(self._img_label, 'show_pred', False))
            self._show_true_btn.setChecked(getattr(self._img_label, 'show_true', True))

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
            self._label_layout.removeWidget(self._img_label)
            self._img_label.deleteLater()

        # 创建新控件
        self._img_label = label_cls(self._label_container)
        self._img_label.setObjectName("image_label")
        self._img_label.Show_Status_Signal.connect(self.status_message)
        self._img_label.Show_Classes_Signal.connect(self.class_selected)
        if hasattr(self._img_label, 'Next_Image_Signal'):
            self._img_label.Next_Image_Signal.connect(self.next_image_requested)
        if hasattr(self._img_label, 'Last_Image_Signal'):
            self._img_label.Last_Image_Signal.connect(self.last_image_requested)

        self._label_layout.addWidget(self._img_label, 0, 0, 1, 1)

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
