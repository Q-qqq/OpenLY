"""画笔 ViewModel —— 标注 Tool 管理和标签保存。

**MVVM 原则**：VM 持有 Tool 引用并独占其操作权。
View 层通过调用 VM 方法触发操作，通过绑定 VM 信号更新 UI。
View 绝不直接操作 Tool。

Tool 状态变更通过 Signal 通知 View，标签保存委托给 ``PainterModel``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal

from ultralytics.utils import threaded

from openly.core.observable import Observable
from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.ui.commons.debounce_qt import debounce
from openly.modules.annotation.models.painter_model import PainterModel

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.annotation_tool import AnnotationTool


class PainterViewModel(Observable):
    """标注工具的 ViewModel —— 独占 Tool 操作权，管理标签保存。

    View 层禁止直接操作 Tool，所有 Tool 交互必须通过本 VM 的方法和信号。
    """

    # ── 动作信号（VM → View） ──

    tool_changed = Signal(object)           # new_tool: AnnotationTool
    paint_changed = Signal(bool)            # paint_enabled 变更
    pen_active_changed = Signal(bool)       # pen 模式激活
    pencil_active_changed = Signal(bool)    # pencil 模式激活
    show_pred_changed = Signal(bool)        # show_pred 变更
    show_true_changed = Signal(bool)        # show_true 变更
    class_selected = Signal(int)            # cls 变更
    pred_to_true_requested = Signal(dict)   # pred_label 数据，View 执行 load_image
    label_data_requested = Signal()         # View 应返回 label 数据

    # ── Tool 类注册表 ─────────────────────────────────────────

    _TOOL_MAP: dict[str, type] = {}

    @classmethod
    def register_tool(cls, task: str, tool_cls: type) -> None:
        cls._TOOL_MAP[task] = tool_cls

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        model: PainterModel,
        parent: Observable | None = None,
    ) -> None:
        super().__init__(parent)
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings

        self._tool: AnnotationTool | None = None
        self._dataset = None
        self._painter: PainterModel = model

    # ═══════════════════════════════════════════════════════════
    # Tool 生命周期
    # ═══════════════════════════════════════════════════════════

    @property
    def tool(self) -> AnnotationTool | None:
        return self._tool

    def set_tool(self, tool: AnnotationTool) -> None:
        """替换当前 Tool。断开旧 Tool 信号，连接新 Tool 信号。"""
        if self._tool is not None:
            try:
                self._tool.Change_Label_Signal.disconnect(self._on_label_changed)
            except RuntimeError:
                pass
        self._tool = tool
        tool.Change_Label_Signal.connect(self._on_label_changed)
        self.tool_changed.emit(tool)
        self.notify_prop("tool", tool)

    def create_tool(self, task: str, parent=None) -> AnnotationTool:
        """根据 task 创建对应的 Tool 并设入 VM。"""
        from openly.modules.annotation.viewmodels.detect_tool import DetectTool

        tool_cls = self._TOOL_MAP.get(task, DetectTool)
        new_tool = tool_cls(parent)
        self.set_tool(new_tool)
        return new_tool

    # ── Tool 变更回调 ──

    def _on_label_changed(self, _data: dict, _instances) -> None:
        if self._tool is not None:
            self.class_selected.emit(self._tool.cls)

    # ═══════════════════════════════════════════════════════════
    # Tool 操作方法（View 层通过这些方法间接操作 Tool）
    # ═══════════════════════════════════════════════════════════

    def toggle_paint(self) -> None:
        """切换画笔模式。"""
        if self._tool is None:
            return
        if not self._painter.can_toggle_paint(
            {"instances": self._tool.true_instances}
        ):
            self.paint_changed.emit(False)
            return
        self._tool.paint_enabled = not self._tool.paint_enabled
        self.paint_changed.emit(self._tool.paint_enabled)

    def activate_pen(self) -> None:
        """激活钢笔模式。"""
        if self._tool is None:
            return
        if hasattr(self._tool, 'openPen'):
            self._tool.openPen()
        self.pen_active_changed.emit(True)
        self.pencil_active_changed.emit(False)

    def activate_pencil(self) -> None:
        """激活铅笔模式（仅 segment 任务）。"""
        if self._tool is None:
            return
        if not hasattr(self._tool, 'openPencil'):
            return
        self._tool.openPencil()
        self.pen_active_changed.emit(False)
        self.pencil_active_changed.emit(True)

    def toggle_show_pred(self) -> None:
        """切换预测显示。"""
        if self._tool is None:
            return
        self._tool.show_pred = not self._tool.show_pred
        self.show_pred_changed.emit(self._tool.show_pred)

    def toggle_show_true(self) -> None:
        """切换真实标签显示。"""
        if self._tool is None:
            return
        self._tool.show_true = not self._tool.show_true
        self.show_true_changed.emit(self._tool.show_true)

    # ═══════════════════════════════════════════════════════════
    # 数据操作（Tool 上的 Instances 管理）
    # ═══════════════════════════════════════════════════════════

    def load_instances(
        self,
        true_instances=None,
        pred_instances=None,
        im_file: str = "",
        img=None,
    ) -> None:
        """加载标注实例到 Tool。"""
        if self._tool is not None:
            self._tool.load_instances(true_instances, pred_instances, im_file, img)

    def emit_change(self) -> None:
        """触发 Tool 标注变更信号。"""
        if self._tool is not None:
            self._tool.emit_change()

    def pred_to_true(self, pred_label: dict | None, im_file: str, img_shape: tuple) -> dict | None:
        """构建预测转真实标签数据，发射信号让 View 执行加载。"""
        pred = self._painter.build_pred_to_true_label(pred_label, img_shape)
        if pred is not None:
            self.pred_to_true_requested.emit(pred)
        return pred

    # ═══════════════════════════════════════════════════════════
    # 标签保存
    # ═══════════════════════════════════════════════════════════

    @debounce(50)
    @threaded
    def save_label(
        self,
        img_info: dict,
        label: dict,
        task: str = "detect",
        im_file: str = "",
    ) -> None:
        """保存标注标签到文件。"""
        cls = label.get("cls")
        if cls == -1 or not label:
            return

        cls_name = label["names"][cls] if task == "classify" else ""

        if img_info["train_val"] == "no_label" and self._dataset is not None:
            im_file = self._dataset.changeData([img_info], "train", cls_name, False)[0]
            img_info["image_path"] = im_file

        if task == "classify" and self._dataset is not None:
            img_info["categories"] = cls_name
            im_file = self._dataset.changeData(
                [img_info], img_info["train_val"], cls_name, False
            )[0]
            img_info["image_path"] = im_file

        self._painter.save_label(img_info, label, task=task)

    # ═══════════════════════════════════════════════════════════
    # 数据集 & 状态查询
    # ═══════════════════════════════════════════════════════════

    def bind_dataset(self, dataset, model: PainterModel | None = None) -> None:
        """绑定数据集模型。"""
        self._dataset = dataset
        if model is not None:
            self._painter = model

    @staticmethod
    def get_train_val(img_info: dict | None) -> str:
        return PainterModel.get_train_val(img_info)
