"""标注画布 View —— 中央图像标注控件的容器。

从 ``APP/Make/trainM.Ui_Train`` 中的 img_label 创建/切换/加载逻辑迁移。

MVVM 原则：View 拥有 img_label 控件树，桥接 PainterViewModel 信号到控件。
工具面板（LevelsAugmentView/FastSelectView/PencilSetView）通过
``set_img_label()`` 获取画布引用。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Qt
from PySide6.QtWidgets import QWidget, QGridLayout

from openly.ui.widgets.labels import (
    QTransformerLabel,
    QFastSelectLabel,
    DetectTransformerLabel,
    SegmentTransformerLabel,
    KeypointsTransformerLabel,
    ObbTransformerLabel,
    ClassifyTransformerLabel,
)


class AnnotationCanvasView(QObject):
    """中央标注画布视图。

    拥有 label 控件，负责：
    - 根据任务类型创建对应的 QFastSelectLabel 子类
    - 加载图像和标签数据
    - 桥接 PainterViewModel 信号到控件
    - 为工具面板提供 img_label 引用

    信号（供 shell 连接）:
        status_message: 状态栏消息。
        class_selected: 类别被选中（通知 ClassesView 展开）。
        next_image_requested: 请求上一张图像。
        last_image_requested: 请求下一张图像。
    """

    status_message = Signal(str)
    class_selected = Signal(int)          # cls index
    next_image_requested = Signal()
    last_image_requested = Signal()

    def __init__(
        self,
        painter_vm=None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._painter_vm = painter_vm

        # ── 自有控件树 ──
        self._widget = QWidget()
        self._layout = QGridLayout(self._widget)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setObjectName("canvas_layout")

        self._img_label: QFastSelectLabel | None = None
        self._current_task: str = "detect"

        # ── 初始默认画布 ──
        self.set_label_by_task("detect")

        # ── 桥接 PainterViewModel → 控件 ──
        if self._painter_vm:
            self._wire_painter()

    @property
    def widget(self) -> QWidget:
        return self._widget

    @property
    def img_label(self) -> QFastSelectLabel | None:
        return self._img_label

    # ── 任务切换 ──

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
            self._layout.removeWidget(self._img_label)
            self._img_label.deleteLater()

        # 创建新控件
        self._img_label = label_cls(self._widget)
        self._img_label.setObjectName("image_label")
        self._img_label.Show_Status_Signal.connect(self.status_message)
        self._img_label.Show_Classes_Signal.connect(self.class_selected)
        if hasattr(self._img_label, 'Next_Image_Signal'):
            self._img_label.Next_Image_Signal.connect(self.next_image_requested)
        if hasattr(self._img_label, 'Last_Image_Signal'):
            self._img_label.Last_Image_Signal.connect(self.last_image_requested)

        self._layout.addWidget(self._img_label, 0, 0, 1, 1)

    # ── 图像加载 ──

    def load_image(self, img_info: dict, true_label: dict | None = None) -> None:
        """加载图像和标签到画布。

        Args:
            img_info: 图像信息字典（包含 image_path, width, height 等）。
            true_label: 真实标签字典（含 im_file, instances, cls, names）。
        """
        if self._img_label is None:
            return

        self._img_label.init()
        if true_label is None:
            self._img_label.update_img_info(img_info)
        else:
            self._img_label.load_image(true_label["im_file"], img_info)

    def update_img_info(self, img_info: dict) -> None:
        """仅更新图像元信息（不重新加载图像）。"""
        if self._img_label:
            self._img_label.update_img_info(img_info)

    def clear(self) -> None:
        """清空画布。"""
        if self._img_label:
            self._img_label.init()

    def update(self) -> None:
        """触发重绘。"""
        if self._img_label:
            self._img_label.update()

    # ── PainterViewModel 信号 → 控件 ──

    def _wire_painter(self) -> None:
        """桥接 PainterViewModel 状态信号到 img_label 控件。"""
        vm = self._painter_vm
        vm.paint_mode_changed.connect(self._on_paint_changed)
        vm.pen_mode_changed.connect(self._on_pen_changed)
        vm.pencil_mode_changed.connect(self._on_pencil_changed)
        vm.show_pred_changed.connect(self._on_show_pred_changed)
        vm.show_true_changed.connect(self._on_show_true_changed)
        vm.pred_to_true_requested.connect(self._on_pred_to_true)

    def _on_paint_changed(self, active: bool) -> None:
        if self._img_label:
            self._img_label.paint = active

    def _on_pen_changed(self, active: bool) -> None:
        if self._img_label and active:
            self._img_label.use_pencil = False
            self._img_label.use_pen = True
            self._img_label.openPen()

    def _on_pencil_changed(self, active: bool) -> None:
        if self._img_label and active:
            self._img_label.use_pencil = True
            self._img_label.use_pen = False
            self._img_label.openPencil()

    def _on_show_pred_changed(self, show: bool) -> None:
        if self._img_label:
            self._img_label.show_pred = show
            self._img_label.update()

    def _on_show_true_changed(self, show: bool) -> None:
        if self._img_label:
            self._img_label.show_true = show
            self._img_label.update()

    def _on_pred_to_true(self, pred_data: dict) -> None:
        if self._img_label and pred_data:
            self._img_label.load_image(self._img_label.im_file, pred_data)
            self._img_label.pred_label = None
            self._img_label.update()

    # ── 工具面板集成 ──

    def bind_tool_panels(
        self,
        levels_view=None,
        fastselect_view=None,
        pencilset_view=None,
    ) -> None:
        """为工具面板提供 img_label 引用。"""
        if levels_view and hasattr(levels_view, 'set_img_label'):
            levels_view.set_img_label(self._img_label)
        if fastselect_view and hasattr(fastselect_view, 'set_img_label'):
            fastselect_view.set_img_label(self._img_label)
        if pencilset_view and hasattr(pencilset_view, 'set_img_label'):
            pencilset_view.set_img_label(self._img_label)
