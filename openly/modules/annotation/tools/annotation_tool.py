"""AnnotationTool —— 标注工具基类（QObject + Signal + Instances + 交互状态）。

继承 BaseTool（接口）和 QObject（信号），提供完整的 Instances 管理、
绘制管线、命中检测、事件处理、右键菜单等通用逻辑。

active_index / mode / _drawing 由基类统一管理；
锚点相关的命中细节含义因任务而异，由子类自行定义。

子类约定:
    子类必须覆写 _draw_task 和 hit_test；
    可选覆写 begin_draw、deselect、_build_task_menu、cancel、clear。
"""

from __future__ import annotations

import copy
from abc import abstractmethod
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPoint, QPointF, QRect, QTimer, Signal, Qt
from PySide6.QtGui import QMouseEvent, QKeyEvent, QPainter, QColor, QAction
from PySide6.QtWidgets import QMenu

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Box, Bboxes
from openly.share.datamodel.LYOBB import OBBS
from openly.share.datamodel.LYSegment import Segments
from openly.share.datamodel.LYKeyPoint import KeyPoints
from openly.ui.widgets.geometry import generate_distinct_colors
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.ui.widgets.canvas.tool_base import BaseTool
from openly.modules.annotation.contracts.draw_utils import (
    draw_box, draw_corner_points, draw_class_label,
    draw_convert_button_rect, draw_delete_button,
    draw_pred_label,
)
from openly.modules.annotation.contracts.enums import AnnotationMode
from openly.modules.annotation.models.annotation_history import AnnotationHistory
from openly.modules.annotation.models.annotation_session import AnnotationSession
from openly.modules.annotation.tools.plugins.base import AnnotationPlugin
from openly.modules.annotation.tools.plugins.levels_plugin import LevelsPlugin


class AnnotationTool(BaseTool, QObject):
    """标注工具基类。

    继承 BaseTool + QObject，通过 ``plugins`` 类属性声明插件列表，
    提供：
    - Instances 加载与管理
    - 绘制管线（draw → prepare → _draw_task → 叠加层）
    - 命中检测（hit_test → find_hit）
    - 事件处理（mouse/key）
    - 右键菜单（build_context_menu → handle_context_action）

    === 基类统一管理的状态 ===
    - mode / show_pred / show_true / cls / class_names：绑定 ``AnnotationSession`` 后只读会话
    - _drawing: 内部标志，是否正在绘制新标注
    - active_index: 当前选中/悬停的实例索引，-1 = 无

    === 子类自行管理的状态 ===
    - 控制点/锚点（anchor_1 / anchor_2 等）—— 各任务语义不同，
      子类在 hit_test 中更新、在事件方法中使用。

    属性:
        task (str): 任务类型标识，子类必须覆写。
        label_changed (Signal): 标注变更信号，参数为 AnnotationInstances。
    """

    # ═══════════════════════════════════════════════════════
    # 类属性
    # ═══════════════════════════════════════════════════════

    task: str = ""

    # 插件列表（子类覆写以添加功能）
    plugins: list[type] = [LevelsPlugin]

    # ═══════════════════════════════════════════════════════
    # 信号
    # ═══════════════════════════════════════════════════════

    label_changed = Signal(AnnotationInstances)  # 发射 AnnotationInstances，供 AnnotationViewModel 转发
    overlay_changed = Signal()  # 插件叠加层变更（如选区计算完成），供 View 触发 canvas.update()

    # ═══════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════

    def __init__(self, parent: QObject | None = None) -> None:
        """初始化标注工具。

        创建 plugin 实例并自动绑定。

        Args:
            parent: Qt 父对象，可为 None。
        """
        QObject.__init__(self, parent)
        # 实例数据
        self._true_instances: AnnotationInstances | None = None
        self._pred_instances: AnnotationInstances | None = None
        self._img: np.ndarray | None = None
        self._session: AnnotationSession | None = None
        self._cls: int = 0  # session 未绑定时的回退
        self._colors: list = []
        self._qcolors: list[QColor] = []  # 预缓存的 QColor 列表，避免每帧重复创建

        # 交互状态（mode 绑定 session 后只读会话）
        self._mode: AnnotationMode = AnnotationMode.DISABLED
        self._drawing: bool = False
        self._active_index: int = -1
        self._hit_delete: bool = False     # 鼠标是否命中垃圾桶删除按钮
        self._hit_convert: bool = False    # 鼠标是否命中预测标签的转换按钮
        self._convert_index: int = -1      # 命中的预测实例索引（用于转换）
        self._last_mouse_pos: tuple[float, float] | None = None  # 绘制模式光标指示点位置
        self._suppress_context_menu = False  # 右键完成绘制后临时禁止菜单弹出

        # 显示开关（show_pred / show_true 绑定 session 后只读会话）
        self.bounding_rect: bool = False  # 是否显示包围盒（矩形框）
        self.show_cls: bool = True        # 是否显示类别标签

        # ── 屏幕坐标缓存（draw / find_hit 复用，避免每帧渲染深拷贝）──
        self._screen_cache: AnnotationInstances | None = None
        self._screen_cache_vp: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._pred_screen_cache: AnnotationInstances | None = None
        self._pred_screen_cache_vp: tuple[int, int, int, int] = (0, 0, 0, 0)

        # ── emit 防抖 ──
        self._emit_timer = QTimer(self)
        self._emit_timer.setSingleShot(True)
        self._emit_timer.timeout.connect(self._do_emit_change)

        # ── Undo/Redo（实例级快照）──
        self._history = AnnotationHistory(max_steps=50)
        self._history_pending: bool = False  # 防抖窗口内是否需在 flush 时压栈
        self._edit_dirty: bool = False       # 编辑拖拽中有改动，松手时记一步

        # ── 插件事件消费标志（本轮 mouse/key 是否已被插件处理）──
        self._event_consumed: bool = False

        # ── 插件实例化 ──
        self._plugin_map: dict[str, AnnotationPlugin] = {}
        for plugin_cls in self.plugins:
            plugin = plugin_cls(self, self)
            self._plugin_map[plugin.plugin_id] = plugin
            plugin.refresh_requested.connect(self.overlay_changed)

    # ═══════════════════════════════════════════════════════
    # 插件管理
    # ═══════════════════════════════════════════════════════

    def has_plugin(self, plugin_id: str) -> bool:
        """检查是否注册了指定插件（替代 isinstance 检查）。

        Args:
            plugin_id: 插件标识符（如 ``"fast_select"`` / ``"pencil"``）。

        Returns:
            True 表示已注册该插件。
        """
        return plugin_id in self._plugin_map

    def get_plugin(self, plugin_id: str) -> AnnotationPlugin | None:
        """按标识符获取插件实例。

        Args:
            plugin_id: 插件标识符。

        Returns:
            插件实例，未注册时返回 None。
        """
        return self._plugin_map.get(plugin_id)

    def _dispatch_plugin_event(
        self, event, transform: CoordinateTransform, handler: str,
    ) -> bool:
        """按插件声明顺序遍历，第一个返回 True 的插件消费事件。

        Args:
            event: 鼠标/键盘事件。
            transform: 坐标变换器。
            handler: 事件处理方法名（如 ``"on_mouse_press"``）。

        Returns:
            True 表示事件已被某个插件消费。
        """
        for plugin in self._plugin_map.values():
            if plugin.is_active:
                handler_fn = getattr(plugin, handler, None)
                if handler_fn is not None:
                    if handler_fn(event, transform):
                        return True
        return False

    def _base_event_result(self, base_ok: bool) -> bool:
        """子类是否应继续处理事件。

        插件已消费时返回 False，由子类 ``return self._event_consumed`` 告知画布。

        Args:
            base_ok: 基类 ``on_mouse_*`` / ``on_key_press`` 的返回值。

        Returns:
            True 表示子类可继续；False 表示应停止（可能已被插件消费）。
        """
        if not base_ok:
            return False
        if self._event_consumed:
            return False
        return True

    # ═══════════════════════════════════════════════════════
    # 向后兼容属性
    # ═══════════════════════════════════════════════════════

    @property
    def levels_img(self) -> np.ndarray | None:
        """色阶图像（向后兼容，委托给 LevelsPlugin）。"""
        p = self.get_plugin("levels")
        return p.levels_img if p is not None else None

    @levels_img.setter
    def levels_img(self, value: np.ndarray | None) -> None:
        p = self.get_plugin("levels")
        if p is not None:
            p.levels_img = value

    # ═══════════════════════════════════════════════════════
    # 状态属性
    # ═══════════════════════════════════════════════════════

    def bind_session(self, session: AnnotationSession | None) -> None:
        """绑定或解绑标注会话。

        Args:
            session: 会话对象；``None`` 表示解绑，属性回退到本地字段。
        """
        self._session = session

    def apply_mode(self, mode: AnnotationMode) -> None:
        """会话已写入 mode 后，同步手势状态。

        切换出 CREATE 时取消半成品绘制并清除选中；不关闭插件弹窗
        （由 Panel 监听 ``annotation_mode`` 后关闭）。

        Args:
            mode: 目标标注模式。
        """
        if self._drawing and mode != AnnotationMode.CREATE:
            self.cancel_drawing()
        if mode in (AnnotationMode.DISABLED, AnnotationMode.EDIT, AnnotationMode.CREATE):
            self._active_index = -1
            self._clear_button_hits()
        if self._session is None:
            self._mode = mode
        LOGGER.info(f"Tool 应用标注模式 mode={mode.name} task={self.task}")

    def apply_class_names(self, names: list[str]) -> None:
        """按项目级类别列表重建颜色表，并校正越界的当前类别。

        Args:
            names: 项目级类别名称列表。
        """
        n = len(names)
        self._colors = generate_distinct_colors(n) if n else []
        self._qcolors = [QColor(r, g, b) for r, g, b in self._colors]
        if n and self.cls >= n:
            if self._session is not None:
                self._session.current_cls = n - 1
            else:
                self._cls = n - 1

    @property
    def mode(self) -> AnnotationMode:
        """当前标注操作模式（绑定 session 后只读会话）。"""
        return self._session.mode if self._session is not None else self._mode

    @property
    def show_pred(self) -> bool:
        """是否显示预测标注（绑定 session 后只读会话）。"""
        return self._session.show_pred if self._session is not None else False

    @property
    def show_true(self) -> bool:
        """是否显示真实标注（绑定 session 后只读会话）。"""
        return self._session.show_true if self._session is not None else True

    @property
    def active_index(self) -> int:
        """当前选中/悬停的实例索引，-1 = 无。"""
        return self._active_index

    # ═══════════════════════════════════════════════════════
    # 状态方法
    # ═══════════════════════════════════════════════════════

    def begin_draw(self, index: int) -> None:
        """开始绘制新标注。

        子类可覆写以重置任务相关的锚点状态。

        Args:
            index: 新实例将写入的索引位置。
        """
        self._drawing = True
        self._active_index = index

    def finish_draw(self) -> None:
        """完成绘制。"""
        self._drawing = False

    def cancel_drawing(self) -> None:
        """取消当前正在进行的绘制，删除未完成的标注实例。

        由 apply_mode 和 fast_select 打开前调用，
        防止半成品标注在 mode 切换时变成孤例。
        """
        if self._drawing and self._active_index >= 0:
            self._delete_instance(self._active_index)
        self._drawing = False
        self._active_index = -1
        self._clear_button_hits()

    @property
    def is_drawing(self) -> bool:
        """是否正在绘制新标注。"""
        return self._drawing

    def select(self, index: int) -> None:
        """选中指定实例。

        Args:
            index: 实例索引。
        """
        self._active_index = index

    def deselect(self) -> None:
        """取消选中。

        子类可覆写以重置任务相关的锚点状态。
        """
        self._active_index = -1
        self._clear_button_hits()

    def reset_state(self) -> None:
        """重置交互状态（取消当前绘制或编辑）。"""
        self._drawing = False
        self._active_index = -1
        self._clear_button_hits()

    def _clear_button_hits(self) -> None:
        """清空删除/转换按钮的命中标志。"""
        self._hit_delete = False
        self._hit_convert = False
        self._convert_index = -1

    def _is_fast_select_blocking(self) -> bool:
        """快速选择窗口是否在阻止手动新增标签。

        当快速选择窗口可见、当前模式为 CREATE、且插件未在处理选区时
        返回 True。插件正在处理时（is_active=True）不拦截，
        让子类的事件处理器正常委托给插件。

        Returns:
            True 表示应阻止手动标注操作。
        """
        fast_sel = self.get_plugin("fast_select")
        return (
            fast_sel is not None
            and fast_sel.is_active
            and self.mode == AnnotationMode.CREATE
        )

    # ═══════════════════════════════════════════════════════
    # 公共属性
    # ═══════════════════════════════════════════════════════

    @property
    def cls(self) -> int:
        """当前类别 ID（绑定 session 后只读会话）。"""
        return self._session.current_cls if self._session is not None else self._cls

    def set_cls(self, cls: int) -> None:
        """写入当前类别（session 优先，未绑定则写本地回退）。

        Args:
            cls: 类别索引。
        """
        if self._session is not None:
            self._session.current_cls = cls
        else:
            self._cls = cls

    @property
    def colors(self) -> list:
        """当前类别颜色表 [[r,g,b], ...]。"""
        return self._colors

    @colors.setter
    def colors(self, value: list) -> None:
        self._colors = value

    @property
    def true_instances(self) -> AnnotationInstances | None:
        """真实标注实例。"""
        return self._true_instances

    @property
    def pred_instances(self) -> AnnotationInstances | None:
        """预测标注实例。"""
        return self._pred_instances

    @property
    def img(self) -> np.ndarray | None:
        """当前图像数组。"""
        return self._img

    @property
    def has_instances(self) -> bool:
        """真实标注实例是否已加载（可能为空）。"""
        return self._true_instances is not None

    @property
    def class_names(self) -> list[str]:
        """当前类别列表（优先项目级 session，否则回退到当前图像 Instances）。"""
        if self._session is not None and self._session.class_names:
            return self._session.class_names
        if self._true_instances is not None:
            return self._true_instances.class_names
        return []

    # ═══════════════════════════════════════════════════════
    # Instances 加载
    # ═══════════════════════════════════════════════════════

    def load_instances(
        self,
        true_instances: AnnotationInstances | None = None,
        pred_instances: AnnotationInstances | None = None,
    ) -> None:
        """加载标注实例。

        对非分类任务自动调用 denormalize 将归一化坐标转为像素坐标。
        加载完成后按项目级类别列表重建颜色表并调用 _on_instances_loaded 钩子。

        Args:
            true_instances: 真实标注实例。
            pred_instances: 预测标注实例。
        """
        # 切换图像前先 flush 旧图像的积压修改（防止防抖延迟导致丢失）
        self._flush_emit()

        self._true_instances = true_instances
        self._pred_instances = pred_instances

        # 非分类任务：反归一化坐标 → 绝对像素坐标
        if self._true_instances is not None and self.task != "classify":
            ori_shape = self._true_instances.ori_shape
            if ori_shape:
                self._true_instances.transform_coords(
                    ori_shape[1], ori_shape[0], 0, 0,
                    ori_shape[1], ori_shape[0])

        if self._pred_instances is not None and self.task != "classify":
            ori_shape = self._pred_instances.ori_shape
            if ori_shape:
                self._pred_instances.transform_coords(
                    ori_shape[1], ori_shape[0], 0, 0,
                    ori_shape[1], ori_shape[0])

        # 类别颜色表走项目级 session（无 session / 列表为空时回退到当前图像）
        self.apply_class_names(self.class_names)
        self._screen_cache = None  # 实例变更后失效屏幕坐标缓存
        self._pred_screen_cache = None
        self._on_instances_loaded()
        # 切图后以当前实例为基线，清空 undo/redo
        self._history.reset(self._true_instances)

    def _on_instances_loaded(self) -> None:
        """Instances 加载完成钩子。

        子类可覆写以在图片切换时执行额外操作
        （如铅笔模式下从实例重建掩膜）。
        """

    def on_init(self) -> None:
        """模块初始化时调用。重置状态并初始化插件。"""
        self.reset_state()
        for plugin in self._plugin_map.values():
            plugin.on_init()

    def on_load_image(self, img: np.ndarray | None = None) -> None:
        """加载新图片时调用。更新内部图像引用并重置交互状态。

        Args:
            img: 新加载的图像数组。
        """
        self._img = img
        self.reset_state()
        for plugin in self._plugin_map.values():
            plugin.on_load_image()

    def emit_change(self, *, history: bool = False) -> None:
        """通知标注数据变更，防抖发射 label_changed 信号。

        100ms QTimer 防抖：快速连续操作只触发一次 deepcopy + 信号发射。
        屏幕坐标缓存立即失效，下一帧 paintEvent 重建渲染缓存。

        Args:
            history: True 表示本次为**实例级完成操作**，防抖 flush 时压入
                Undo 栈。绘制中的中间态、拖拽过程应传 False（默认）。
                同一防抖窗口内任一调用为 True 即记一步。
        """
        if self._true_instances is None:
            return
        if history:
            self._history_pending = True
        self._screen_cache = None  # 立即失效屏幕坐标缓存
        self._emit_timer.start(100)

    def _do_emit_change(self) -> None:
        """QTimer 回调 / 手动调用：按需记入历史 + 深拷贝发射信号。

        绘制进行中绝不压栈（半成品不算一个完整实例步骤）。
        """
        if self._true_instances is not None:
            if self._history_pending and not self._drawing:
                self._history.record(self._true_instances)
            self._history_pending = False
            self.label_changed.emit(copy.deepcopy(self._true_instances))

    def _flush_emit(self) -> None:
        """强制发射积压的变更（图像切换前调用）。"""
        if self._emit_timer.isActive():
            self._emit_timer.stop()
            self._do_emit_change()

    def _emit_label_changed(self) -> None:
        """仅发射 label_changed，不写入历史（undo/redo 恢复后用）。"""
        if self._true_instances is not None:
            self.label_changed.emit(copy.deepcopy(self._true_instances))

    # ═══════════════════════════════════════════════════════
    # Undo / Redo
    # ═══════════════════════════════════════════════════════

    @property
    def can_undo(self) -> bool:
        """是否可撤销。"""
        return self._history.can_undo

    @property
    def can_redo(self) -> bool:
        """是否可重做。"""
        return self._history.can_redo

    def undo(self) -> bool:
        """撤销一步并持久化。

        Returns:
            True 表示已撤销并写回实例。
        """
        if self._true_instances is None or not self._history.can_undo:
            return False
        self._flush_emit()
        snap = self._history.undo(self._true_instances)
        if snap is None:
            return False
        self._apply_history_snapshot(snap)
        return True

    def redo(self) -> bool:
        """重做一步并持久化。

        Returns:
            True 表示已重做并写回实例。
        """
        if self._true_instances is None or not self._history.can_redo:
            return False
        self._flush_emit()
        snap = self._history.redo(self._true_instances)
        if snap is None:
            return False
        self._apply_history_snapshot(snap)
        return True

    def _apply_history_snapshot(self, snap: AnnotationInstances) -> None:
        """将历史快照写回 Tool 并刷新铅笔掩膜等派生状态。

        Args:
            snap: 要恢复的实例快照。
        """
        self._emit_timer.stop()
        self._true_instances = copy.deepcopy(snap)
        self.reset_state()
        self._screen_cache = None
        self._on_instances_loaded()
        self._emit_label_changed()

    def undo_drawing_step(self) -> bool:
        """撤回当前绘制中的一步（如多边形最后一个顶点）。

        由面板 Undo 快捷键在 ``is_drawing`` 时调用；默认不支持。

        Returns:
            True 表示已撤回一步。
        """
        return False

    # ═══════════════════════════════════════════════════════
    # Instances 通用处理
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def has_data(inst: AnnotationInstances) -> bool:
        """检查实例是否包含任意类型的标注数据。

        检测 bboxes、segments、keypoints、obbs 中是否有非空数据。

        Args:
            inst: 标注实例。

        Returns:
            True 表示至少有一类标注数据非空。
        """
        return bool(
            (inst.bboxes and len(inst.bboxes) > 0)
            or (inst.segments and len(inst.segments) > 0)
            or (inst.keypoints and len(inst.keypoints) > 0)
            or (inst.obbs and len(inst.obbs) > 0)
        )

    def _has_task_labels(self, inst: AnnotationInstances) -> bool:
        """当前任务对应的主标注是否存在。

        检测看矩形框，分割 / 语义 / YOLOE 看多边形，姿态看关键点，
        旋转框看定向框。

        Args:
            inst: 标注实例。

        Returns:
            True 表示该任务的主标注非空。
        """
        if self.task in ("segment", "semantic", "yoloe"):
            return bool(inst.segments and len(inst.segments) > 0)
        if self.task == "obb":
            return bool(inst.obbs and len(inst.obbs) > 0)
        if self.task == "pose":
            return bool(inst.keypoints and len(inst.keypoints) > 0)
        return bool(inst.bboxes and len(inst.bboxes) > 0)

    def _pred_boxes_need_class(self, inst: AnnotationInstances) -> bool:
        """分割、姿态、旋转框仅有矩形框预测时，种类应画在框上。

        Args:
            inst: 预测实例。

        Returns:
            True 表示任务专属预测缺失，且矩形框预测存在。
        """
        if self.task in ("detect", "classify"):
            return False
        if not inst.bboxes or len(inst.bboxes) == 0:
            return False
        return not self._has_task_labels(inst)

    @staticmethod
    def prepare_for_display(
        inst: AnnotationInstances, pix_w: int, pix_h: int,
    ) -> AnnotationInstances:
        """准备实例用于显示：深拷贝并裁剪到图像边界。

        Args:
            inst: 原始标注实例。
            pix_w: 图像宽度（像素）。
            pix_h: 图像高度（像素）。

        Returns:
            裁剪后的实例深拷贝。
        """
        inst = copy.deepcopy(inst)
        inst.getBoundingRect()
        if pix_w > 0 and pix_h > 0:
            inst.clip(pix_w, pix_h)
        return inst

    # ── 垃圾桶删除按钮 ──────────────────────────────────────

    def _get_instance_bbox(self, instance: AnnotationInstances) -> Box | None:
        """返回单个实例（屏幕坐标）的包围盒。

        调用 getBoundingRect() 自动从 segments/keypoints/obbs 转为 bboxes，
        detect_tool 本身就用 bboxes，不受影响。所有 tool 通用，无需覆写。

        Args:
            instance: 单个标注实例（屏幕坐标）。

        Returns:
            包围盒 Box，无数据时返回 None。
        """
        instance.getBoundingRect()
        if instance.bboxes and len(instance.bboxes) > 0:
            return instance.bboxes[0]
        return None

    @abstractmethod
    def _delete_instance(self, index: int) -> None:
        """删除指定索引的实例。子类必须覆写。

        Args:
            index: 要删除的实例索引。
        """
        ...

    @staticmethod
    def _delete_button_size(transform: CoordinateTransform, box: Box | None = None) -> int:
        """计算垃圾桶按钮边长，取缩放比例与标签尺寸的较小值。

        Args:
            transform: 坐标变换器。
            box: 标签包围盒（屏幕坐标），为 None 时仅按缩放计算。

        Returns:
            按钮边长（像素），范围 12～30。
        """
        scale = transform.scale
        viewport_btn = max(12, min(30, int(12 * scale)))
        if box is not None:
            box_min = int(min(box.x2 - box.x1, box.y2 - box.y1))
            viewport_btn = min(viewport_btn, max(8, box_min))
        return viewport_btn

    @staticmethod
    def _convert_button_size(transform: CoordinateTransform, box: Box | None = None) -> int:
        """计算预测标签转换按钮边长，与删除按钮同一套尺寸规则。

        Args:
            transform: 坐标变换器。
            box: 标签包围盒（屏幕坐标），为 None 时仅按缩放计算。

        Returns:
            按钮边长（像素），范围 12～30。
        """
        return AnnotationTool._delete_button_size(transform, box)

    # ── 预测标签转换按钮 ────────────────────────────────────

    def _pred_screen_instances(self, transform: CoordinateTransform) -> AnnotationInstances | None:
        """返回预测实例的屏幕坐标版本（带 viewport 缓存）。

        Args:
            transform: 坐标变换器。

        Returns:
            屏幕坐标下的预测实例；无预测数据时返回 None。
        """
        if self._pred_instances is None or not self.has_data(self._pred_instances):
            return None
        vp = (transform.viewport.x(), transform.viewport.y(),
              transform.viewport.width(), transform.viewport.height())
        if self._pred_screen_cache is None or self._pred_screen_cache_vp != vp:
            self._pred_screen_cache = transform.instance_pix2screen(self._pred_instances)
            self._pred_screen_cache_vp = vp
        return self._pred_screen_cache

    def _pred_button_rects(
        self, transform: CoordinateTransform,
    ) -> list[tuple[int, QRect]]:
        """计算预测标签转换按钮的矩形列表。

        按实例包围盒定位在左上角外侧，与删除按钮（右上角）对称。

        Args:
            transform: 坐标变换器。

        Returns:
            ``[(实例索引, 按钮矩形), ...]``，无预测数据时为空列表。
        """
        if not self.show_pred:
            return []
        pred = self._pred_screen_instances(transform)
        if pred is None:
            return []
        rects: list[tuple[int, QRect]] = []
        for i in range(len(pred)):
            bbox = self._get_instance_bbox(pred[i])
            if bbox is None:
                continue
            size = self._convert_button_size(transform, bbox)
            rects.append((i, QRect(int(bbox.x1) - size, int(bbox.y1), size, size)))
        return rects

    def _draw_pred_convert_buttons(
        self, painter: QPainter, transform: CoordinateTransform,
    ) -> None:
        """绘制预测标签的转换按钮（含悬停高亮）。

        Args:
            painter: Qt 绘制器。
            transform: 坐标变换器。
        """
        for index, rect in self._pred_button_rects(transform):
            hovered = self._hit_convert and index == self._convert_index
            draw_convert_button_rect(painter, rect, hovered=hovered)

    def _hit_convert_button(
        self, mouse_pos: tuple[float, float], transform: CoordinateTransform,
    ) -> Qt.CursorShape:
        """检测鼠标是否命中预测标签的转换按钮。

        命中时记录 ``_hit_convert`` 与 ``_convert_index``，仅用于点击判定，
        不改变真实实例的 ``active_index``。

        Args:
            mouse_pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            命中返回 PointingHandCursor，否则返回 CrossCursor。
        """
        qpos = QPoint(int(mouse_pos[0]), int(mouse_pos[1]))
        for index, rect in self._pred_button_rects(transform):
            if rect.contains(qpos):
                self._hit_convert = True
                self._convert_index = index
                return Qt.CursorShape.PointingHandCursor
        return Qt.CursorShape.CrossCursor

    def convert_pred_instance(self, index: int) -> bool:
        """把指定预测实例转为真实标签。

        追加到 ``true_instances`` 并清除其置信度（真实标签不保存 conf），
        同时从预测叠加中移除该实例，避免与真实标签重复显示。

        Args:
            index: 预测实例索引。

        Returns:
            True 表示转换成功。
        """
        pred = self._pred_instances
        true = self._true_instances
        if pred is None or true is None:
            LOGGER.warning(f"转换预测标签失败，实例未加载 index={index} task={self.task}")
            return False
        if not (0 <= index < len(pred)):
            LOGGER.warning(f"转换预测标签失败，索引越界 index={index} count={len(pred)}")
            return False

        single = copy.deepcopy(pred[index])
        if not self._append_true_instance(true, single):
            LOGGER.warning(f"转换预测标签失败，实例无有效数据 index={index}")
            return False
        pred.remove_instance(index)
        self._pred_screen_cache = None
        self._screen_cache = None
        self.emit_change(history=True)
        LOGGER.info(
            f"预测标签转真实完成 task={self.task} index={index} "
            f"file={Path(true.im_file).name if true.im_file else '?'}"
        )
        return True

    @staticmethod
    def _append_true_instance(dst: AnnotationInstances, src: AnnotationInstances) -> bool:
        """把单个实例追加到真实实例中，并清除置信度。

        不调用 ``AnnotationInstances.add_instance`` —— 它按 ``isinstance`` 顺序
        判断类型，而 ``OBB`` 继承自 ``Segment``，会被误写入 ``segments``。
        这里直接写入与任务对应的集合，保证数据落在正确的字段上。

        Args:
            dst: 目标真实实例集合。
            src: 源单个预测实例（已深拷贝）。

        Returns:
            True 表示追加了至少一个实例。
        """
        appended = False
        if src.obbs is not None and len(src.obbs) > 0:
            for obb in src.obbs.obbs:
                obb.conf = -1.0
                if dst.obbs is None:
                    dst.obbs = OBBS([obb])
                else:
                    dst.obbs.addOBB(obb)
                appended = True
        if src.segments is not None and len(src.segments) > 0:
            for seg in src.segments.segments:
                seg.conf = -1.0
                if dst.segments is None:
                    dst.segments = Segments([seg])
                else:
                    dst.segments.addSegment(seg)
                appended = True
        if src.keypoints is not None and len(src.keypoints) > 0:
            for kp in src.keypoints.keypoints:
                kp.conf = -1.0
                if dst.keypoints is None:
                    dst.keypoints = KeyPoints(
                        [kp], nkpt=len(kp), ndim=kp.points.shape[1],
                    )
                else:
                    dst.keypoints.addKeyPoint(kp)
                appended = True
        if src.bboxes is not None and len(src.bboxes) > 0:
            for box in src.bboxes.boxes:
                box.conf = -1.0
                if dst.bboxes is None:
                    dst.bboxes = Bboxes([box])
                else:
                    dst.bboxes.addBox(box)
                appended = True
        if appended:
            dst.getBoundingRect()
        return appended

    # ═══════════════════════════════════════════════════════
    # 绘制管线
    # ═══════════════════════════════════════════════════════

    def draw(
        self,
        painter: QPainter,
        transform: CoordinateTransform,
        pix_w: int,
        pix_h: int,
        show_true: bool = True,
        show_pred: bool = False,
        bounding_rect: bool = False,
        show_cls: bool = True,
    ) -> None:
        """主绘制入口。

        管线顺序：
        1. 绘制色阶图像（LevelsPlugin）
        2. 根据任务类型分支：
           - 分类任务：直接绘制标签
           - 其他任务：prepare → 坐标转换 → _draw_task → 可选包围盒

        Args:
            painter: Qt 绘制器。
            transform: 坐标变换器（pix ↔ screen）。
            pix_w: 图像宽度（像素）。
            pix_h: 图像高度（像素）。
            show_true: 是否绘制真实标注。
            show_pred: 是否绘制预测标注。
            bounding_rect: 是否额外绘制包围盒矩形框。
            show_cls: 是否显示类别标签。
        """
        levels = self.get_plugin("levels")
        if levels is not None:
            levels.draw_overlay(painter, None, transform, self._colors)

        # 新增模式光标指示点（快速选择激活时隐藏，禁止手动新增）
        if self.mode == AnnotationMode.CREATE and self._last_mouse_pos is not None and not self._is_fast_select_blocking():
            cls_color = (self._qcolors[self.cls]
                         if self.cls < len(self._qcolors)
                         else QColor(255, 0, 0))
            painter.save()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cls_color)
            painter.drawEllipse(QPointF(self._last_mouse_pos[0], self._last_mouse_pos[1]), 5, 5)
            painter.restore()

        # 分类任务：直接绘制，不走坐标转换
        if self.task == "classify":
            if show_true and self._true_instances is not None:
                self._draw_task(painter, self._true_instances, transform, self._colors, False)
            if show_pred and self._pred_instances is not None:
                self._draw_task(painter, self._pred_instances, transform, self._colors, True)
            return

        # 非分类任务：收集需要绘制的实例对
        items = []
        if show_true and self._true_instances is not None:
            items.append((self._true_instances, False))
        if show_pred and self._pred_instances is not None:
            items.append((self._pred_instances, True))

        for src, is_pred in items:
            if not self.has_data(src):
                continue
            if not is_pred:
                # 真实标注：复用 _screen_cache 避免每帧渲染深拷贝
                # 仅在缓存失效（数据变更 / viewport 变化）时重新构建
                vp = (transform.viewport.x(), transform.viewport.y(),
                      transform.viewport.width(), transform.viewport.height())
                if self._screen_cache is not None and self._screen_cache_vp == vp:
                    inst = self._screen_cache
                else:
                    inst = transform.instance_pix2screen(src)
                    self._screen_cache = inst
                    self._screen_cache_vp = vp
            else:
                inst = transform.instance_pix2screen(src)
            self._draw_task(painter, inst, transform, self._colors, is_pred)
            # 任务专属预测缺失时，矩形框本身就是预测标签，种类画在框上
            fallback_cls = is_pred and self._pred_boxes_need_class(inst)
            if bounding_rect or fallback_cls:
                if bounding_rect and not fallback_cls:
                    inst.getBoundingRect()
                self._draw_bboxes(
                    painter, inst, show_cls, is_pred, force_cls=fallback_cls,
                )
            # 仅在编辑模式下绘制按钮（非编辑模式无意义）
            if self.mode == AnnotationMode.EDIT:
                if not is_pred:
                    # 真实标签：右上角删除按钮
                    for i in range(len(inst)):
                        single = inst[i]
                        bbox = self._get_instance_bbox(single)
                        if bbox:
                            btn_size = self._delete_button_size(transform, bbox)
                            draw_delete_button(painter, bbox, btn_size)
                else:
                    # 预测标签：左上角「转为真实标签」按钮
                    self._draw_pred_convert_buttons(painter, transform)

        self._draw_active_plugin_overlays(painter, transform)

    def _draw_active_plugin_overlays(
        self,
        painter: QPainter,
        transform: CoordinateTransform,
    ) -> None:
        """绘制非色阶类激活插件的叠加层（在标注内容之上）。"""
        for plugin in self._plugin_map.values():
            if plugin.plugin_id == "levels":
                continue
            if plugin.is_active:
                plugin.draw_overlay(painter, None, transform, self._colors)

    @abstractmethod
    def _draw_task(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
        pred: bool = False,
    ) -> None:
        """子类必须覆写。绘制任务专属的标注内容。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例（已转换到屏幕坐标）。
            transform: 坐标变换器。
            colors: 每个类别的 RGB 颜色列表。
            pred: True 表示绘制预测结果（红色）。
        """
        ...

    def _draw_bboxes(
        self,
        painter: QPainter,
        inst: AnnotationInstances,
        show_cls: bool = True,
        pred: bool = False,
        force_cls: bool = False,
    ) -> None:
        """绘制包围盒矩形框叠加层。

        在实例上额外绘制 bboxes 矩形框和类别标签，
        用于在分割等任务中预览边界框。
        ``force_cls`` 为 True 时，非检测任务也把种类画在矩形框上
        （任务专属预测缺失、仅剩矩形框预测的回退）。

        Args:
            painter: Qt 绘制器。
            inst: 标注实例（已转换到屏幕坐标）。
            show_cls: 是否显示类别标签。
            pred: True 表示预测模式（红色）。
            force_cls: True 时即使不是检测任务也绘制种类。
        """
        if not inst.bboxes:
            return
        red = QColor(Qt.GlobalColor.red)
        red.setAlpha(150)
        green = QColor(Qt.GlobalColor.green)
        for i in range(len(inst.bboxes)):
            box = inst.bboxes[i]
            c = box.cls if box.cls >= 0 else 0
            if c < len(self._qcolors):
                color = self._qcolors[c]
            else:
                color = QColor(0, 255, 0)
            draw_box(painter, box, color if not pred else red)
            draw_corner_points(painter, box, green if not pred else red)
            if show_cls and pred and (self.task == "detect" or force_cls):
                name = inst.class_name(box.cls)
                label = f"{name} {box.conf:3.2f}" if box.conf > 0 else name
                draw_pred_label(painter, QPointF(box.x2, box.y2), label)
            elif show_cls and self.task == "detect":
                draw_class_label(
                    painter, box, inst.class_name(box.cls), color=color,
                )

    # ═══════════════════════════════════════════════════════
    # 命中检测
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def hit_test(
        self,
        instance: AnnotationInstances,
        pos: tuple[float, float],
        transform: CoordinateTransform,
    ) -> tuple[int, int, Qt.CursorShape]:
        """子类必须覆写。返回 (anchor_a, anchor_b, cursor_shape)。

        子类应在返回值的同时更新自身锚点属性，供后续事件方法使用。

        Args:
            instance: 当前实例（屏幕坐标）。
            pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            (anchor_a, anchor_b, cursor_shape) 三元组。
        """
        ...

    def find_hit(
        self,
        mouse_pos: tuple[float, float],
        transform: CoordinateTransform,
    ) -> Qt.CursorShape:
        """遍历 true_instances 做命中检测，更新 active_index。

        仅在 EDIT 模式下检测：垃圾桶按钮 > 工具专属锚点（由 hit_test 处理）。
        DISABLED / CREATE / CREATING 模式直接返回 CrossCursor。

        Args:
            mouse_pos: 鼠标位置 (x, y)。
            transform: 坐标变换器。

        Returns:
            对应的光标形状，未命中时返回 CrossCursor。
        """
        # 绘制模式下不改变 active_index，避免拖拽中误触 deselect
        if self._drawing:
            return Qt.CursorShape.CrossCursor
        # 非 EDIT 模式下不做命中检测
        if self.mode != AnnotationMode.EDIT:
            self.deselect()
            return Qt.CursorShape.CrossCursor
        self._hit_delete = False
        self._hit_convert = False
        self._convert_index = -1

        # 1) 预测标签转换按钮（优先于真实标签，命中时无需 active_index）
        cur = self._hit_convert_button(mouse_pos, transform)
        if cur != Qt.CursorShape.CrossCursor:
            # 悬停在预测按钮上不改变真实标注的选中状态，避免拖拽锚点丢失
            return cur

        if not self._true_instances or len(self._true_instances) == 0:
            self.deselect()
            return Qt.CursorShape.CrossCursor

        # 屏幕坐标缓存：仅在 viewport 变化或缓存失效时重建
        vp = (transform.viewport.x(), transform.viewport.y(),
              transform.viewport.width(), transform.viewport.height())
        if self._screen_cache is None or self._screen_cache_vp != vp:
            self._screen_cache = transform.instance_pix2screen(
                self._true_instances)
            self._screen_cache_vp = vp

        qpos = QPoint(int(mouse_pos[0]), int(mouse_pos[1]))
        for i in range(len(self._screen_cache)):
            di = self._screen_cache[i]
            # 1) 垃圾桶按钮命中检测（优先级最高）
            bbox = self._get_instance_bbox(di)
            if bbox:
                btn_size = self._delete_button_size(transform, bbox)
                btn_rect = QRect(int(bbox.x2), int(bbox.y1), btn_size, btn_size)
                if btn_rect.contains(qpos):
                    self._active_index = i
                    self._hit_delete = True
                    return Qt.CursorShape.PointingHandCursor
            # 2) 工具专属锚点命中检测
            a1, a2, cur = self.hit_test(di, mouse_pos, transform)
            if cur != Qt.CursorShape.CrossCursor:
                self._active_index = i
                return cur
        self.deselect()
        return Qt.CursorShape.CrossCursor

    # ═══════════════════════════════════════════════════════
    # 事件处理
    # ═══════════════════════════════════════════════════════

    def on_key_press(
        self, event: QKeyEvent, transform: CoordinateTransform,
    ) -> bool:
        """键盘按下事件。

        子类可覆写以添加任务专属的快捷键。

        Args:
            event: 键盘事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理（基类仅在 has_instances 时返回 True）。
        """
        self._event_consumed = False
        if not self.has_instances:
            return False
        if self._dispatch_plugin_event(event, transform, "on_key_press"):
            self._event_consumed = True
            return True
        return True

    def on_mouse_press(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标按下事件。

        垃圾桶按钮命中时跳过拖拽锚点记录。
        快速选择激活时阻止子类的 CREATE 模式处理。
        子类必须覆写以实现任务专属的鼠标交互。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理（基类仅在 has_instances 时返回 True）。
        """
        self._event_consumed = False
        if self._hit_convert:
            return True  # 转换按钮不记录拖拽锚点（预测标签存在时无真实实例也可用）
        if not self.has_instances:
            return False
        if self._dispatch_plugin_event(event, transform, "on_mouse_press"):
            self._event_consumed = True
            return True
        if self._hit_delete:
            return True  # 垃圾桶按钮不记录拖拽锚点
        if self._is_fast_select_blocking():
            return False
        return True

    def on_mouse_move(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标移动事件。

        垃圾桶按钮命中时跳过拖拽。
        快速选择激活时阻止子类的 CREATE 模式处理。
        子类必须覆写以实现任务专属的鼠标交互。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理（基类仅在 has_instances 时返回 True）。
        """
        self._event_consumed = False
        if not self.has_instances:
            return False
        self._last_mouse_pos = (event.x(), event.y())
        if self._dispatch_plugin_event(event, transform, "on_mouse_move"):
            self._event_consumed = True
            return True
        if self._hit_convert or self._hit_delete:
            return False  # 跳过拖拽，让 canvas 调用 _hit_test
        if self._is_fast_select_blocking():
            return False
        return True

    def on_mouse_release(
        self, event: QMouseEvent, transform: CoordinateTransform,
    ) -> bool:
        """鼠标释放事件。

        垃圾桶按钮命中时执行删除。
        快速选择激活时阻止子类的 CREATE 模式处理。
        子类必须覆写以实现任务专属的鼠标交互。

        Args:
            event: 鼠标事件。
            transform: 坐标变换器。

        Returns:
            True 表示事件已处理（基类仅在 has_instances 时返回 True）。
        """
        self._event_consumed = False
        if self._hit_convert and not self._drawing and self._convert_index >= 0:
            # 预测标签转换按钮：命中即把该预测实例转为真实标签
            self.convert_pred_instance(self._convert_index)
            self._hit_convert = False
            self._convert_index = -1
            self._edit_dirty = False
            return True
        if not self.has_instances:
            return False
        if self._dispatch_plugin_event(event, transform, "on_mouse_release"):
            self._event_consumed = True
            # 铅笔笔触等插件编辑结束后，若标记了 dirty 则记一步
            if self._edit_dirty and not self._drawing:
                self.emit_change(history=True)
                self._edit_dirty = False
            return True
        if self._is_fast_select_blocking():
            return False
        if self._hit_delete and not self._drawing and self.active_index >= 0:
            self._delete_instance(self.active_index)
            self.emit_change(history=True)
            self._hit_delete = False
            self._edit_dirty = False
            return True
        # 编辑拖拽松手：整次拖拽算修改一个实例的一步
        if self._edit_dirty and not self._drawing:
            self.emit_change(history=True)
            self._edit_dirty = False
        return True

    # ═══════════════════════════════════════════════════════
    # 右键菜单
    # ═══════════════════════════════════════════════════════

    def is_context_menu_enabled(self) -> bool:
        """绘制中或刚由右键完成绘制时禁止显示右键菜单。"""
        if self._suppress_context_menu:
            self._suppress_context_menu = False
            return False
        return not self._drawing

    def build_context_menu(self) -> QMenu | None:
        """构建右键菜单。

        菜单结构：
        - 矩形框显示切换
        - 清空
        - 显示种类切换
        - 任务专属菜单项（由 _build_task_menu 提供）

        Returns:
            QMenu 对象，无实例时返回 None。
        """
        if not self.has_instances:
            return None

        menu = QMenu()
        menu.setObjectName("right_menu")

        # 通用菜单项
        a_br = QAction(text=self.tr("矩形框"), parent=menu, checkable=True, checked=self.bounding_rect)
        a_clr = QAction(text=self.tr("清空"), parent=menu)
        menu.addActions([a_br, a_clr])

        if self.task != "classify":
            a_sc = QAction(text=self.tr("显示种类"), parent=menu, checkable=True, checked=self.show_cls)
            menu.addAction(a_sc)

        # 任务专属菜单项（非绘制状态）
        if not self._drawing:
            self._build_task_menu(menu)

        return menu

    def _build_task_menu(self, menu: QMenu) -> None:
        """构建任务专属菜单项。

        子类可覆写以添加特定任务的菜单项（如删除、可见性切换等）。

        Args:
            menu: 父菜单，子菜单项将添加到此。
        """

    def handle_context_action(self, action: QAction) -> bool:
        """处理右键菜单动作。

        通用的菜单动作（矩形框切换、清空、显示种类）在此处理，
        子类可覆写以扩展自定义动作。

        Args:
            action: 被触发的 QAction。

        Returns:
            True 表示动作已被处理。
        """
        if not self.has_instances:
            return False
        if action.text() == "矩形框":
            self.bounding_rect = action.isChecked()
            return True
        if action.text() == "清空":
            self.true_instances.clear_instances()
            self.emit_change(history=True)
            LOGGER.info(f"清空标注 task={self.task} file={Path(self._true_instances.im_file).name if self._true_instances and self._true_instances.im_file else '?'}")
            return True
        if action.text() == "显示种类":
            self.show_cls = action.isChecked()
            return True
        return False

    # ═══════════════════════════════════════════════════════
    # 通用操作
    # ═══════════════════════════════════════════════════════

    def cancel(self) -> None:
        """撤销最近一次操作。

        子类必须覆写以实现任务专属的撤销逻辑。
        """
