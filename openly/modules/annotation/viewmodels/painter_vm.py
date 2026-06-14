"""画笔 ViewModel —— 标注工具状态管理和标签保存。

从 ``APP.Ops.label_tool.PainterTool(QObject)`` 迁移。

**MVVM 原则**：ViewModel 不持有任何 Qt widget 引用。
所有对 img_label 的操作通过 Signal 通知 View 层执行。
纯数据逻辑委托给 ``PainterModel``。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ultralytics.utils import threaded

from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.ui.commons.debounce_qt import debounce
from openly.modules.annotation.models.painter_model import PainterModel


class PainterViewModel(QObject):
    """标注工具的 ViewModel —— 管理画笔/铅笔/快速选择/色阶等工具状态。

    **不持有 img_label 控件引用**。
    所有控件操作通过 Signal 发射，由 View 层执行。
    """

    # ── 状态变更信号（View 层监听并应用到 img_label） ──
    paint_mode_changed = Signal(bool)       # img_label.paint = value
    pen_mode_changed = Signal(bool)         # img_label.use_pen / openPen()
    pencil_mode_changed = Signal(bool)      # img_label.use_pencil / openPencil()
    show_pred_changed = Signal(bool)
    show_true_changed = Signal(bool)

    # ── 动作触发信号 ──
    fast_select_triggered = Signal()
    levels_augment_triggered = Signal()
    pred_to_true_requested = Signal(dict)   # pred_label 数据，View 执行 load_image

    # ── 状态查询信号（需要从 img_label 读取时） ──
    label_data_requested = Signal()         # View 应返回 label 数据

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        model: PainterModel,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings

        # 工具状态（纯数据，不涉及控件）
        self._paint_active: bool = False
        self._pen_active: bool = True
        self._pencil_active: bool = False
        self._fast_select_active: bool = False

        # 数据集引用（非 Qt widget，是纯数据模型）
        self._dataset = None

        # 画笔模型引用（标签保存和工具辅助）
        self._painter: PainterModel = model

    def bind_dataset(self, dataset, model: PainterModel | None = None) -> None:
        """绑定数据集模型和画笔模型。

        Args:
            dataset: 数据集模型（用于 changeData）。
            model: 画笔模型（用于标签保存）。
        """
        self._dataset = dataset
        if model is not None:
            self._painter = model

    # ── 工具状态切换（返回新状态，不直接操作控件） ──

    @property
    def paint_active(self) -> bool:
        return self._paint_active

    def can_toggle_paint(self, label: dict | None) -> bool:
        """检查是否可以激活画笔模式。委托给 Model。"""
        return self._painter.can_toggle_paint(label)

    def toggle_paint(self) -> bool:
        """切换画笔标注模式。返回新状态。"""
        self._paint_active = not self._paint_active
        self.paint_mode_changed.emit(self._paint_active)
        return self._paint_active

    def toggle_pen(self) -> None:
        """激活钢笔模式。"""
        self._pen_active = True
        self._pencil_active = False
        self.pen_mode_changed.emit(True)
        self.pencil_mode_changed.emit(False)

    def toggle_pencil(self, task: str = "") -> None:
        """激活铅笔模式（仅分割任务）。

        Args:
            task: 当前任务类型（"segment" 等）。
        """
        if task == "segment":
            self._pen_active = False
            self._pencil_active = True
            self.pen_mode_changed.emit(False)
            self.pencil_mode_changed.emit(True)

    @property
    def pen_active(self) -> bool:
        return self._pen_active

    @property
    def pencil_active(self) -> bool:
        return self._pencil_active

    # ── 显示切换 ──

    def toggle_show_pred(self, current_show_pred: bool) -> bool:
        """切换预测结果显示。

        Args:
            current_show_pred: 当前显示状态（由 View 读取传入）。

        Returns:
            新状态。
        """
        new_state = not current_show_pred
        self.show_pred_changed.emit(new_state)
        return new_state

    def toggle_show_true(self, current_show_true: bool) -> bool:
        """切换真实标签显示。

        Args:
            current_show_true: 当前显示状态（由 View 读取传入）。

        Returns:
            新状态。
        """
        new_state = not current_show_true
        self.show_true_changed.emit(new_state)
        return new_state

    # ── 预测转真实标签 ──

    def pred_to_true(self, pred_label: dict | None, im_file: str, img_shape: tuple) -> dict | None:
        """构建预测转真实标签所需的数据。

        Args:
            pred_label: 预测标签数据。
            im_file: 图像文件路径。
            img_shape: 原始图像尺寸 (h, w)。

        Returns:
            load_image 所需的参数，或 None。
        """
        pred = self._painter.build_pred_to_true_label(pred_label, img_shape)
        if pred is not None:
            self.pred_to_true_requested.emit(pred)
        return pred

    # ── 标签保存 ──

    @debounce(50)
    @threaded
    def save_label(
        self,
        img_info: dict,
        label: dict,
        task: str = "detect",
        im_file: str = "",
    ) -> None:
        """保存标注标签到文件。

        先处理数据集操作（no_label 移动、classify 更新），
        再委托 ``PainterModel`` 写入标签文件。

        Args:
            img_info: 图像信息字典。
            label: 标签字典（包含 cls, names, instances）。
            task: 任务类型。
            im_file: 图像文件绝对路径。
        """
        cls = label.get("cls")
        if cls == -1 or not label:
            return

        cls_name = label["names"][cls] if task == "classify" else ""

        # no_label → train：先移动图像再保存标签
        if img_info["train_val"] == "no_label" and self._dataset is not None:
            im_file = self._dataset.changeData([img_info], "train", cls_name, False)[0]
            img_info["image_path"] = im_file

        # 分类任务：更新 DB 中的类别信息
        if task == "classify" and self._dataset is not None:
            img_info["categories"] = cls_name
            im_file = self._dataset.changeData(
                [img_info], img_info["train_val"], cls_name, False
            )[0]
            img_info["image_path"] = im_file

        self._painter.save_label(img_info, label, task=task)

    # ── 训练/验证集状态查询 ──

    @staticmethod
    def get_train_val(img_info: dict | None) -> str:
        """获取当前图像的 train/val 状态。委托给 Model。"""
        return PainterModel.get_train_val(img_info)
