"""LevelsPlugin —— 色阶增强插件。

合并 LevelsMixin + LevelsAugmentViewModel + LevelsAugmentDialog：
- 持有色阶调整后的图像（levels_img）
- 管理四通道色阶参数和计算逻辑
- 提供色阶调整弹窗 UI
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QGridLayout
from PySide6.QtGui import QPainter

from openly.modules.annotation.views.annotationtools.plugins.base import AnnotationPlugin
from openly.modules.annotation.views import levels_augmentQT_ui
from openly.ui.widgets.canvas.transform import CoordinateTransform
from openly.ui.charts.plot_widget import HistFigure
from openly.share.datamodel.AnnotationInstances import AnnotationInstances

if TYPE_CHECKING:
    from openly.modules.annotation.views.annotationtools.annotation_tool import AnnotationTool


class LevelsPlugin(AnnotationPlugin):
    """色阶增强插件 —— 色阶图像 + 参数 + 弹窗。

    绑定到 Tool 后，draw_overlay() 自动在标注前绘制色阶图像。
    弹窗提供四通道色阶调整滑块和直方图。
    """

    plugin_id: str = "levels"
    refresh_requested = Signal()  # 色阶预览变更，通知 Tool 刷新标注画布

    _DEFAULT_LEVELS = (0, 1.0, 255, 0, 255)

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化色阶增强插件。

        Args:
            tool: 宿主 Tool 实例。
            parent: Qt 父对象。
        """
        super().__init__(tool, parent)

        # ── Mixin 状态 ──
        self._levels_img: np.ndarray | None = None
        self._levels_pix = None  # 缓存 QPixmap，避免每帧从 numpy 转换
        self._hidden: bool = False  # 勾选「隐藏」后标注窗口显示原图
        self._block_ui: bool = False  # 滑块与数值框互相同步时阻断重入
        self._render_pending: bool = False

        # ── VM 状态 ──
        self._channel: str = "RGB"
        self._rgb_levels = [0, 1.0, 255, 0, 255]
        self._r_levels = [0, 1.0, 255, 0, 255]
        self._g_levels = [0, 1.0, 255, 0, 255]
        self._b_levels = [0, 1.0, 255, 0, 255]

        # 拖动时合并重算：立刻画一帧，之后最多约 60fps，松手后再补最后一帧
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._on_render_tick)

        # ── UI 加载 ──
        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.ui.Hide_augment_cb.setToolTip("隐藏色阶增强，标注窗口恢复显示原图")
        self._hist: HistFigure | None = None
        self._setup_hist()
        self._connect()
        # 设计器里灰场滑块默认是 128，先对齐到模型默认值 1.0，避免第一次拖动带上错误 gamma
        self._load_levels_to_ui()

    # ═══════════════════════════════════════════════════════
    # Plugin 钩子
    # ═══════════════════════════════════════════════════════

    def on_init(self) -> None:
        """Tool 初始化后清空色阶图像。"""
        self._render_timer.stop()
        self._render_pending = False
        self.levels_img = None

    def on_load_image(self) -> None:
        """换图后按当前参数重算预览，避免上一张的色阶图盖到新图上。"""
        self._render_timer.stop()
        self._render_pending = False
        if self.isVisible() and self._hist is not None and self.img is not None:
            self._hist.plot(self.img, self._channel)
        self._render_levels()

    @property
    def levels_img(self) -> np.ndarray | None:
        """色阶结果图。为 None 时标注窗口显示原图。"""
        return self._levels_img

    @levels_img.setter
    def levels_img(self, value: np.ndarray | None) -> None:
        self._levels_img = value
        self._levels_pix = None if value is None else self._to_pixmap(value)

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制色阶图像覆盖层（在标注绘制之前）。

        勾选隐藏或尚未生成预览时不绘制，标注窗口保持原图。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例。
            transform: 坐标变换器。
            colors: 颜色表。
        """
        if self._hidden or self._levels_pix is None:
            return
        viewport = transform.viewport
        if viewport:
            painter.drawPixmap(viewport, self._levels_pix)

    @property
    def is_active(self) -> bool:
        """色阶插件不消费事件，始终返回 False。"""
        return False

    # ═══════════════════════════════════════════════════════
    # 直方图
    # ═══════════════════════════════════════════════════════

    def _setup_hist(self) -> None:
        """创建直方图控件并嵌入 Hist_show_F 容器。"""
        self._hist = HistFigure()
        gl = QGridLayout(self.ui.Hist_show_F)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(self._hist, 0, 0)

    # ═══════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """建立 UI 控件信号 → 槽函数的连接。"""
        self.ui.In_shadow_hs.valueChanged.connect(self._on_slider_changed)
        self.ui.In_gray_hs.valueChanged.connect(self._on_slider_changed)
        self.ui.In_light_hs.valueChanged.connect(self._on_slider_changed)
        self.ui.Out_shadow_hs.valueChanged.connect(self._on_slider_changed)
        self.ui.Out_light_hs.valueChanged.connect(self._on_slider_changed)
        self.ui.In_shadow_sb.valueChanged.connect(self._on_spin_changed)
        self.ui.In_gray_dsb.valueChanged.connect(self._on_spin_changed)
        self.ui.In_light_sb.valueChanged.connect(self._on_spin_changed)
        self.ui.Out_shadow_sb.valueChanged.connect(self._on_spin_changed)
        self.ui.Out_light_sb.valueChanged.connect(self._on_spin_changed)
        self.ui.Channels_cbb.currentTextChanged.connect(self._on_channel_changed)
        self.ui.Hide_augment_cb.toggled.connect(self._on_hide_toggled)
        self.ui.Init_pb.clicked.connect(self._on_reset)

    # ═══════════════════════════════════════════════════════
    # 通道
    # ═══════════════════════════════════════════════════════

    @property
    def channel(self) -> str:
        """当前选中的色阶通道（"RGB" / "R" / "G" / "B"）。"""
        return self._channel

    # ═══════════════════════════════════════════════════════
    # 色阶参数管理
    # ═══════════════════════════════════════════════════════

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道的色阶参数。

        Args:
            channel: 通道名。为 None 时使用当前选中通道。

        Returns:
            [in_black, in_gamma, in_white, out_black, out_white]。
        """
        ch = channel or self.channel
        mapping = {
            "RGB": "_rgb_levels", "R": "_r_levels",
            "G": "_g_levels", "B": "_b_levels",
        }
        attr = mapping.get(ch, "_rgb_levels")
        return getattr(self, attr, [0, 1.0, 255, 0, 255])

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """设置指定通道的色阶参数。

        Args:
            levels: [in_black, in_gamma, in_white, out_black, out_white]。
            channel: 通道名。为 None 时写入当前选中通道。
        """
        ch = channel or self.channel
        mapping = {
            "RGB": "_rgb_levels", "R": "_r_levels",
            "G": "_g_levels", "B": "_b_levels",
        }
        attr = mapping.get(ch, "_rgb_levels")
        setattr(self, attr, list(levels))

    def reset_levels(self) -> None:
        """重置所有通道色阶到默认值 [0, 1.0, 255, 0, 255]（无变化）。"""
        default = [0, 1.0, 255, 0, 255]
        self._rgb_levels = list(default)
        self._r_levels = list(default)
        self._g_levels = list(default)
        self._b_levels = list(default)

    # ═══════════════════════════════════════════════════════
    # 色阶计算
    # ═══════════════════════════════════════════════════════

    def compute_levels(self) -> None:
        """对当前图像应用全部通道色阶，并刷新标注窗口。

        先套用 RGB 主色阶，再分别套用 B/G/R，与当前下拉选中的通道无关。
        勾选隐藏时不生成预览图。
        """
        self._render_timer.stop()
        self._render_pending = False
        self._render_levels()

    @classmethod
    def _is_default(cls, levels: list[float]) -> bool:
        """判断色阶是否为无变化的默认值。"""
        d = cls._DEFAULT_LEVELS
        return (
            int(levels[0]) == d[0]
            and abs(float(levels[1]) - d[1]) < 1e-6
            and int(levels[2]) == d[2]
            and int(levels[3]) == d[3]
            and int(levels[4]) == d[4]
        )

    def _compose_levels(self, img: np.ndarray) -> np.ndarray | None:
        """把 RGB 与单通道色阶合成到一张图上。

        全部为默认值时返回 None，标注窗口直接画原图。

        Args:
            img: 源图像（BGR 或单通道）。

        Returns:
            调整后的 uint8 图像；无需调整时返回 None。
        """
        rgb = self.get_levels("RGB")
        result = img
        if not self._is_default(rgb):
            result = self._apply_levels(img, rgb)

        if result.ndim >= 3 and result.shape[2] >= 3:
            for name, idx in (("B", 0), ("G", 1), ("R", 2)):
                levels = self.get_levels(name)
                if self._is_default(levels):
                    continue
                if result is img:
                    result = img.copy()
                result[:, :, idx] = self._apply_levels(result[:, :, idx], levels)

        if result is img:
            return None
        return result

    @staticmethod
    def _apply_levels(
        img: np.ndarray,
        levels: list[float],
    ) -> np.ndarray:
        """对单通道或 RGB 图像应用色阶映射。

        用 256 项查找表完成映射，拖动滑块时避免逐像素幂运算。

        公式: output = (input - in_black) / (in_white - in_black) ^ (1/gamma)
                     * (out_white - out_black) + out_black。

        Args:
            img: 输入图像（单通道或 RGB）。
            levels: [in_black, in_gamma, in_white, out_black, out_white]。

        Returns:
            色阶调整后的图像，uint8 类型。
        """
        in_black, in_gamma, in_white, out_black, out_white = levels
        if in_white <= in_black:
            in_white = in_black + 1
        gamma = max(float(in_gamma), 0.01)

        xs = np.arange(256, dtype=np.float32)
        xs = np.clip((xs - in_black) / (in_white - in_black), 0.0, 1.0)
        if gamma != 1.0:
            xs = np.power(xs, 1.0 / gamma)
        xs = xs * (out_white - out_black) + out_black
        lut = np.clip(xs, 0, 255).astype(np.uint8)
        return lut[img]

    # ═══════════════════════════════════════════════════════
    # UI：显示 / 刷新
    # ═══════════════════════════════════════════════════════

    def show(self) -> None:
        """显示对话框前刷新直方图、同步参数，并把当前色阶画到标注窗口。"""
        if self.img is not None and self._hist is not None:
            self._hist.plot(self.img, self._channel)
        self._load_levels_to_ui()
        self._render_levels()
        super().show()

    def _load_levels_to_ui(self) -> None:
        """将当前通道的色阶参数同步到滑块和数值框。

        Gamma 值在模型中为 0.01–9.99，滑块为 1–999，因此乘以 100。
        """
        lv = self.get_levels()
        gamma_slider = int(round(float(lv[1]) * 100))
        gamma_slider = min(999, max(1, gamma_slider))
        self._block_ui = True
        try:
            self.ui.In_shadow_hs.setValue(int(lv[0]))
            self.ui.In_gray_hs.setValue(gamma_slider)
            self.ui.In_light_hs.setValue(int(lv[2]))
            self.ui.Out_shadow_hs.setValue(int(lv[3]))
            self.ui.Out_light_hs.setValue(int(lv[4]))
            self.ui.In_shadow_sb.setValue(int(lv[0]))
            self.ui.In_gray_dsb.setValue(float(lv[1]))
            self.ui.In_light_sb.setValue(int(lv[2]))
            self.ui.Out_shadow_sb.setValue(int(lv[3]))
            self.ui.Out_light_sb.setValue(int(lv[4]))
        finally:
            self._block_ui = False

    # ═══════════════════════════════════════════════════════
    # UI：事件响应
    # ═══════════════════════════════════════════════════════

    def _on_slider_changed(self) -> None:
        """滑块拖动 → 同步数值框 → 写参数 → 刷新标注窗口。"""
        if self._block_ui:
            return
        self._block_ui = True
        try:
            self.ui.In_shadow_sb.setValue(self.ui.In_shadow_hs.value())
            self.ui.In_gray_dsb.setValue(self.ui.In_gray_hs.value() / 100)
            self.ui.In_light_sb.setValue(self.ui.In_light_hs.value())
            self.ui.Out_shadow_sb.setValue(self.ui.Out_shadow_hs.value())
            self.ui.Out_light_sb.setValue(self.ui.Out_light_hs.value())
        finally:
            self._block_ui = False
        self._commit_from_sliders()

    def _on_spin_changed(self) -> None:
        """数值框变更 → 同步滑块 → 写参数 → 刷新标注窗口。"""
        if self._block_ui:
            return
        gamma_slider = int(round(self.ui.In_gray_dsb.value() * 100))
        gamma_slider = min(999, max(1, gamma_slider))
        self._block_ui = True
        try:
            self.ui.In_shadow_hs.setValue(self.ui.In_shadow_sb.value())
            self.ui.In_gray_hs.setValue(gamma_slider)
            self.ui.In_light_hs.setValue(self.ui.In_light_sb.value())
            self.ui.Out_shadow_hs.setValue(self.ui.Out_shadow_sb.value())
            self.ui.Out_light_hs.setValue(self.ui.Out_light_sb.value())
        finally:
            self._block_ui = False
        self._commit_from_sliders()

    def _commit_from_sliders(self) -> None:
        """把当前滑块写入色阶参数，并安排一帧预览。"""
        lv = [
            self.ui.In_shadow_hs.value(),
            self.ui.In_gray_hs.value() / 100,
            self.ui.In_light_hs.value(),
            self.ui.Out_shadow_hs.value(),
            self.ui.Out_light_hs.value(),
        ]
        self.set_levels(lv)
        self._schedule_render()

    def _on_hide_toggled(self, checked: bool) -> None:
        """隐藏勾选：标注窗口立刻恢复原图；取消勾选则重新套用色阶。

        Args:
            checked: 勾选为隐藏增强效果。
        """
        self._hidden = checked
        self._render_timer.stop()
        self._render_pending = False
        if checked:
            self.levels_img = None
            self.refresh_requested.emit()
            return
        self._render_levels()

    def _on_channel_changed(self, ch: str) -> None:
        """通道下拉切换 → 更新选中通道 + 滑块 + 直方图。

        图像预览始终由四个通道共同决定，切换通道只更换正在编辑的参数。

        Args:
            ch: 通道名（"RGB" / "R" / "G" / "B"）。
        """
        self._channel = ch
        self._load_levels_to_ui()
        if self.img is not None and self._hist is not None:
            self._hist.plot(self.img, ch)

    def _on_reset(self) -> None:
        """重置按钮 → 恢复默认色阶参数 + 清除色阶图像。"""
        self._render_timer.stop()
        self._render_pending = False
        self.reset_levels()
        self._load_levels_to_ui()
        self._render_levels()

    # ═══════════════════════════════════════════════════════
    # 预览刷新
    # ═══════════════════════════════════════════════════════

    def _schedule_render(self) -> None:
        """拖动过程中刷新预览。

        第一次变更立即绘制；16ms 内的后续变更合并，定时器到点再画最新参数。
        """
        if self._render_timer.isActive():
            self._render_pending = True
            return
        self._render_levels()
        self._render_timer.start(16)

    def _on_render_tick(self) -> None:
        """补画拖动过程中合并掉的最后一帧。"""
        if not self._render_pending:
            return
        self._render_pending = False
        self._render_levels()
        self._render_timer.start(16)

    def _render_levels(self) -> None:
        """按当前参数生成预览图，并通知标注窗口重绘。"""
        if self._hidden or self._tool is None or self._tool.img is None:
            if self._levels_img is not None:
                self.levels_img = None
                self.refresh_requested.emit()
            return

        result = self._compose_levels(self._tool.img)
        if result is None and self._levels_img is None:
            return
        self.levels_img = result
        self.refresh_requested.emit()

    @staticmethod
    def _to_pixmap(img: np.ndarray):
        """把色阶结果转成可绘制的 QPixmap。

        Args:
            img: uint8 图像，BGR 或单通道。

        Returns:
            对应的 QPixmap。
        """
        from openly.ui.widgets.geometry import cvImg2Qpix

        src = img
        if img.ndim == 2:
            src = np.stack((img, img, img), axis=-1)
        elif img.ndim == 3 and img.shape[2] == 4:
            src = img[:, :, :3]
        return cvImg2Qpix(np.ascontiguousarray(src))
