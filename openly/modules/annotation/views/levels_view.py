"""色阶增强对话框 —— 图像色阶调整。

自包含的 MVVM 对话框：整合了原 ``LevelsModel``（纯数据算法）、
``LevelsAugmentViewModel``（信号/编排）和 ``LevelsAugmentView``（UI 控件树）
为一个 ``LevelsAugmentDialog`` 类。

MVVM 原则：Dialog 持有 img_label 控件引用，负责从控件读取数据传给计算逻辑，
并将计算结果写回控件。计算逻辑不直接触碰任何 widget。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout

from openly.modules.annotation.views import levels_augmentQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.charts.plot_widget import HistFigure


class LevelsAugmentDialog(FramelessDialog):
    """色阶增强对话框。

    自包含数据模型和 UI。持有 ``img_label`` 引用以读取/写入图像数据。
    """

    # ── 信号 ──────────────────────────────────────────────────

    levels_applied = Signal(object)  # 发射处理后的图像 (np.ndarray)

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── 内部数据模型 ──
        self._channel: str = "RGB"
        # 色阶参数 [in_black, in_gamma, in_white, out_black, out_white]
        self.rgb_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.r_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.g_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.b_levels: list[float] = [0, 1.0, 255, 0, 255]

        # ── 外部引用 ──
        self._tool = None
        self._img: np.ndarray | None = None
        self._hist: HistFigure | None = None

        # ── UI 加载 ──
        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self._setup_hist()
        self._connect()

    # ═══════════════════════════════════════════════════════════
    # 通道管理
    # ═══════════════════════════════════════════════════════════

    @property
    def channel(self) -> str:
        return self._channel

    @channel.setter
    def channel(self, value: str) -> None:
        self._channel = value

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道的色阶参数。"""
        ch = channel or self._channel
        mapping = {"RGB": self.rgb_levels, "R": self.r_levels,
                   "G": self.g_levels, "B": self.b_levels}
        return mapping.get(ch, self.rgb_levels)

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """设置指定通道的色阶参数。"""
        ch = channel or self._channel
        mapping = {"RGB": "rgb_levels", "R": "r_levels",
                   "G": "g_levels", "B": "b_levels"}
        if ch in mapping:
            setattr(self, mapping[ch], list(levels))

    def reset_levels(self) -> None:
        """重置所有通道色阶到默认值。"""
        default = [0, 1.0, 255, 0, 255]
        self.rgb_levels = list(default)
        self.r_levels = list(default)
        self.g_levels = list(default)
        self.b_levels = list(default)

    # ═══════════════════════════════════════════════════════════
    # 色阶计算
    # ═══════════════════════════════════════════════════════════

    def compute_levels(self, img) -> object:
        """对图像应用色阶调整，发射 levels_applied 信号。"""
        result = self._compute_levels(img)
        self.levels_applied.emit(result)
        return result

    def _compute_levels(self, img: np.ndarray) -> np.ndarray | None:
        """对图像应用色阶调整（纯数据逻辑）。"""
        if img is None:
            return None

        levels = self.get_levels()

        if self._channel == "RGB":
            return self._apply_levels(img, levels)

        result = img.copy()
        ch_map = {"R": 2, "G": 1, "B": 0}
        ch_idx = ch_map.get(self._channel, -1)
        if ch_idx >= 0 and img.ndim >= 3:
            result[:, :, ch_idx] = self._apply_levels(img[:, :, ch_idx], levels)
        return result

    @staticmethod
    def _apply_levels(img: np.ndarray, levels: list[float]) -> np.ndarray:
        """对单通道或多通道图像应用色阶映射。"""
        in_black, in_gamma, in_white, out_black, out_white = levels
        in_range = in_white - in_black
        out_range = out_white - out_black

        if in_range <= 0:
            return img

        img_f = img.astype(np.float32)
        img_f = np.clip(img_f, in_black, in_white)
        img_f = (img_f - in_black) / in_range
        img_f = np.power(img_f, 1.0 / max(in_gamma, 0.01))
        img_f = img_f * out_range + out_black
        return np.clip(img_f, 0, 255).astype(np.uint8)

    # ═══════════════════════════════════════════════════════════
    # 外部引用绑定
    # ═══════════════════════════════════════════════════════════

    def set_tool(self, tool) -> None:
        """绑定 Tool（LevelsMixin），用于读写 levels_img。"""
        self._tool = tool

    def set_image(self, img: np.ndarray | None) -> None:
        """注入当前图像数据。"""
        self._img = img

    # ═══════════════════════════════════════════════════════════
    # 直方图
    # ═══════════════════════════════════════════════════════════

    def _setup_hist(self) -> None:
        self._hist = HistFigure()
        gl = QGridLayout(self.ui.Hist_show_F)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(self._hist, 0, 0)

    # ═══════════════════════════════════════════════════════════
    # UI 连接
    # ═══════════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → Dialog 逻辑。"""
        self.ui.In_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_gray_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Channels_cbb.currentTextChanged.connect(self._on_channel_changed)
        self.ui.Init_pb.clicked.connect(self._on_reset)

        self.levels_applied.connect(self._on_levels_applied)

    # ═══════════════════════════════════════════════════════════
    # 显示 / 刷新
    # ═══════════════════════════════════════════════════════════

    def show(self) -> None:
        if self._img is not None:
            self._hist.plot(self._img, self._channel)
        self._load_levels_to_ui()
        super().show()

    def _load_levels_to_ui(self) -> None:
        lv = self.get_levels()
        self.ui.In_shadow_hs.setValue(int(lv[0]))
        self.ui.In_gray_hs.setValue(int(lv[1] * 100))
        self.ui.In_light_hs.setValue(int(lv[2]))
        self.ui.Out_shadow_hs.setValue(int(lv[3]))
        self.ui.Out_light_hs.setValue(int(lv[4]))

    def _sync_levels(self) -> None:
        """从 UI 滑块读取色阶 → 计算 → 写回 img_label。"""
        lv = [
            self.ui.In_shadow_hs.value(),
            self.ui.In_gray_hs.value() / 100,
            self.ui.In_light_hs.value(),
            self.ui.Out_shadow_hs.value(),
            self.ui.Out_light_hs.value(),
        ]
        self.set_levels(lv)

        if self._img is not None:
            result = self.compute_levels(self._img)
            if result is not None:
                self._tool.levels_img = result
                

    def _on_channel_changed(self, ch: str) -> None:
        self.channel = ch
        self._load_levels_to_ui()
        if self._img is not None:
            self._hist.plot(self._img, ch)

    def _on_reset(self) -> None:
        self.reset_levels()
        self._load_levels_to_ui()
        if self._tool is not None:
            self._tool.levels_img = None
            

    def _on_levels_applied(self, result) -> None:
        """计算完成 → 应用到控件（供外部触发）。"""
        if self._img_label is not None and result is not None:
            self._tool.levels_img = result
            


