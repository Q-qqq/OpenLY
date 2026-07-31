"""LevelsPlugin —— 色阶增强插件。

合并 LevelsMixin + LevelsAugmentViewModel + LevelsAugmentDialog：
- 持有色阶调整后的图像（levels_img）
- 管理四通道色阶参数和计算逻辑
- 提供色阶调整弹窗 UI
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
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

    def __init__(self, tool: AnnotationTool | None = None, parent=None) -> None:
        """初始化色阶增强插件。

        Args:
            tool: 宿主 Tool 实例。
            parent: Qt 父对象。
        """
        super().__init__(tool, parent)

        # ── Mixin 状态 ──
        self.levels_img: np.ndarray | None = None

        # ── VM 状态 ──
        self._channel: str = "RGB"
        self._rgb_levels = [0, 1.0, 255, 0, 255]
        self._r_levels = [0, 1.0, 255, 0, 255]
        self._g_levels = [0, 1.0, 255, 0, 255]
        self._b_levels = [0, 1.0, 255, 0, 255]

        # ── UI 加载 ──
        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._hist: HistFigure | None = None
        self._setup_hist()
        self._connect()

    # ═══════════════════════════════════════════════════════
    # Plugin 钩子
    # ═══════════════════════════════════════════════════════

    def on_init(self) -> None:
        """Tool 初始化后清空色阶图像。"""
        self.levels_img = None

    def draw_overlay(
        self,
        painter: QPainter,
        instances: AnnotationInstances,
        transform: CoordinateTransform,
        colors: list,
    ) -> None:
        """绘制色阶图像覆盖层（在标注绘制之前）。

        若 levels_img 有效，则覆盖原始图像绘制色阶版本。

        Args:
            painter: Qt 绘制器。
            instances: 标注实例。
            transform: 坐标变换器。
            colors: 颜色表。
        """
        if self.levels_img is None:
            return
        from openly.ui.widgets.geometry import cvImg2Qpix

        viewport = transform.viewport
        if viewport:
            painter.drawPixmap(viewport, cvImg2Qpix(self.levels_img))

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
        self.ui.In_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_gray_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Channels_cbb.currentTextChanged.connect(self._on_channel_changed)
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
        """对当前图像应用色阶调整，直接写回 ``levels_img``。

        源图像从 ``tool.img`` 读取。
        """
        if self._tool is None or self._tool.img is None:
            return

        img = self._tool.img
        levels = self.get_levels()

        if self.channel == "RGB":
            result = self._apply_levels(img, levels)
        else:
            result = img.copy()
            ch_map = {"R": 2, "G": 1, "B": 0}
            ch_idx = ch_map.get(self.channel, -1)
            if ch_idx >= 0 and img.ndim >= 3:
                result[:, :, ch_idx] = self._apply_levels(
                    img[:, :, ch_idx], levels,
                )

        self.levels_img = result

    @staticmethod
    def _apply_levels(
        img: np.ndarray,
        levels: list[float],
    ) -> np.ndarray:
        """对单通道或 RGB 图像应用色阶映射。

        公式: output = (input - in_black) / (in_white - in_black) ^ gamma
                     * (out_white - out_black) + out_black。

        Args:
            img: 输入图像（单通道或 RGB）。
            levels: [in_black, in_gamma, in_white, out_black, out_white]。

        Returns:
            色阶调整后的图像，uint8 类型。
        """
        in_black, in_gamma, in_white, out_black, out_white = levels

        # 防止除零
        if in_white <= in_black:
            in_white = in_black + 1

        # 归一化到 [0, 1]
        img_f = img.astype(np.float32)
        img_f = (img_f - in_black) / (in_white - in_black)
        img_f = np.clip(img_f, 0.0, 1.0)

        # Gamma 校正
        if in_gamma != 1.0:
            img_f = np.power(img_f, 1.0 / in_gamma)

        # 映射到输出范围
        img_f = img_f * (out_white - out_black) + out_black
        return np.clip(img_f, 0, 255).astype(np.uint8)

    # ═══════════════════════════════════════════════════════
    # UI：显示 / 刷新
    # ═══════════════════════════════════════════════════════

    def show(self) -> None:
        """显示对话框前刷新直方图并同步色阶参数到滑块。"""
        if self._tool is not None and self._tool.img is not None:
            self._hist.plot(self._tool.img, self._channel)
        self._load_levels_to_ui()
        super().show()

    def _load_levels_to_ui(self) -> None:
        """将当前通道的色阶参数同步到 UI 滑块。

        Gamma 值在模型中为 0.01–10.0，UI 显示为 1–1000，因此乘以 100。
        """
        lv = self.get_levels()
        self.ui.In_shadow_hs.setValue(int(lv[0]))
        self.ui.In_gray_hs.setValue(int(lv[1] * 100))
        self.ui.In_light_hs.setValue(int(lv[2]))
        self.ui.Out_shadow_hs.setValue(int(lv[3]))
        self.ui.Out_light_hs.setValue(int(lv[4]))

    # ═══════════════════════════════════════════════════════
    # UI：事件响应
    # ═══════════════════════════════════════════════════════

    def _sync_levels(self) -> None:
        """滑块值变更 → 写参数 → 计算色阶。"""
        lv = [
            self.ui.In_shadow_hs.value(),
            self.ui.In_gray_hs.value() / 100,
            self.ui.In_light_hs.value(),
            self.ui.Out_shadow_hs.value(),
            self.ui.Out_light_hs.value(),
        ]
        self.set_levels(lv)
        self.compute_levels()

    def _on_channel_changed(self, ch: str) -> None:
        """通道下拉切换 → 更新选中通道 + 滑块 + 直方图。

        Args:
            ch: 通道名（"RGB" / "R" / "G" / "B"）。
        """
        self._channel = ch
        self._load_levels_to_ui()
        if self._tool is not None and self._tool.img is not None:
            self._hist.plot(self._tool.img, ch)

    def _on_reset(self) -> None:
        """重置按钮 → 恢复默认色阶参数 + 清除色阶图像。"""
        self.reset_levels()
        self._load_levels_to_ui()
        self.levels_img = None
