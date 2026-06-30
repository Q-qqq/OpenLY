"""色阶增强对话框 —— 图像色阶调整。

自包含的 MVVM 对话框，将色阶参数、计算逻辑和 UI 控件树整合为单一的
``LevelsAugmentDialog`` 类。

MVVM 数据流
    UI 滑块 → _sync_levels() → set_levels() → compute_levels() → mixin_tool.levels_img
    通道切换 → _on_channel_changed() → _load_levels_to_ui() + 直方图刷新

依赖
    LevelsMixin: 外部注入，通过 ``set_mixin()`` 绑定，计算结果写回其 ``levels_img``，
                 源图像通过 ``mixin_tool.img`` 读取。
    HistFigure:  内嵌直方图控件，随通道和图像变化刷新。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QGridLayout

from openly.modules.annotation.views import levels_augmentQT_ui
from openly.modules.annotation.views.annotationtools.levels import LevelsMixin
from openly.ui.charts.plot_widget import HistFigure
from openly.ui.framework.base_dialog import FramelessDialog


class LevelsAugmentDialog(FramelessDialog):
    """色阶增强对话框。

    自包含色阶参数和图像处理逻辑。通过 ``set_mixin()`` 注入
    ``LevelsMixin`` 实例，计算结果直接写回 ``mixin_tool.levels_img``；
    源图像从 ``mixin_tool.img`` 读取，不通过信号中转。

    色阶参数格式
        [in_black, in_gamma, in_white, out_black, out_white]
        - in_black / in_white:   输入黑/白场 (0–255)
        - in_gamma:              中间调 Gamma (0.01–10.0，UI 显示为 1–1000)
        - out_black / out_white: 输出黑/白场 (0–255)
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        # ── 色阶参数（内部数据模型）──────────────────────────
        self._channel: str = "RGB"
        # 每通道独立参数: [in_black, in_gamma, in_white, out_black, out_white]
        self.rgb_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.r_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.g_levels: list[float] = [0, 1.0, 255, 0, 255]
        self.b_levels: list[float] = [0, 1.0, 255, 0, 255]

        # ── 外部引用 ─────────────────────────────────────────
        self._mixin_tool: LevelsMixin | None = None  # 通过 set_mixin() 注入
        self._hist: HistFigure | None = None         # 内嵌直方图控件

        # ── UI 加载 ─────────────────────────────────────────
        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self._setup_hist()
        self._connect()

    # ═══════════════════════════════════════════════════════════
    # 通道管理
    # ═══════════════════════════════════════════════════════════

    @property
    def channel(self) -> str:
        """当前选中的色阶通道（"RGB" / "R" / "G" / "B"）。"""
        return self._channel

    @channel.setter
    def channel(self, value: str) -> None:
        self._channel = value

    def get_levels(self, channel: str | None = None) -> list[float]:
        """获取指定通道的色阶参数。

        Args:
            channel: 通道名。为 None 时使用当前选中通道。

        Returns:
            [in_black, in_gamma, in_white, out_black, out_white]。
        """
        ch = channel or self._channel
        mapping = {
            "RGB": self.rgb_levels, "R": self.r_levels,
            "G": self.g_levels, "B": self.b_levels,
        }
        return mapping.get(ch, self.rgb_levels)

    def set_levels(self, levels: list[float], channel: str | None = None) -> None:
        """设置指定通道的色阶参数。

        Args:
            levels: [in_black, in_gamma, in_white, out_black, out_white]。
            channel: 通道名。为 None 时写入当前选中通道。
        """
        ch = channel or self._channel
        mapping = {
            "RGB": "rgb_levels", "R": "r_levels",
            "G": "g_levels", "B": "b_levels",
        }
        if ch in mapping:
            setattr(self, mapping[ch], list(levels))

    def reset_levels(self) -> None:
        """重置所有通道色阶到默认值 [0, 1.0, 255, 0, 255]（无变化）。"""
        default = [0, 1.0, 255, 0, 255]
        self.rgb_levels = list(default)
        self.r_levels = list(default)
        self.g_levels = list(default)
        self.b_levels = list(default)

    # ═══════════════════════════════════════════════════════════
    # 色阶计算
    # ═══════════════════════════════════════════════════════════

    def compute_levels(self) -> None:
        """对当前图像应用色阶调整，直接写回 ``mixin_tool.levels_img``。

        源图像从 ``mixin_tool.img`` 读取。
        """
        if self._mixin_tool is None or self._mixin_tool.img is None:
            return

        img = self._mixin_tool.img
        levels = self.get_levels()

        # RGB 通道：全图应用色阶
        if self._channel == "RGB":
            result = self._apply_levels(img, levels)
        # 单通道：仅对指定通道应用，其余通道保持不变
        else:
            result = img.copy()
            # OpenCV 色彩顺序: B=0, G=1, R=2
            ch_map = {"R": 2, "G": 1, "B": 0}
            ch_idx = ch_map.get(self._channel, -1)
            if ch_idx >= 0 and img.ndim >= 3:
                result[:, :, ch_idx] = self._apply_levels(
                    img[:, :, ch_idx], levels,
                )

        self._mixin_tool.levels_img = result

    @staticmethod
    def _apply_levels(img: np.ndarray, levels: list[float]) -> np.ndarray:
        """对单通道图像应用色阶映射（纯数学运算，无副作用）。

        公式
            output = ((input - in_black) / (in_white - in_black)) ^ (1/gamma)
                      * (out_white - out_black) + out_black

        Args:
            img: 单通道 uint8 图像。
            levels: [in_black, in_gamma, in_white, out_black, out_white]。

        Returns:
            处理后的 uint8 图像。
        """
        in_black, in_gamma, in_white, out_black, out_white = levels
        in_range = in_white - in_black
        out_range = out_white - out_black

        # 输入范围无效时不做处理
        if in_range <= 0:
            return img

        img_f = img.astype(np.float32)
        img_f = np.clip(img_f, in_black, in_white)          # 截断到输入范围
        img_f = (img_f - in_black) / in_range               # 归一化到 [0, 1]
        img_f = np.power(img_f, 1.0 / max(in_gamma, 0.01))  # Gamma 校正
        img_f = img_f * out_range + out_black                # 映射到输出范围
        return np.clip(img_f, 0, 255).astype(np.uint8)

    # ═══════════════════════════════════════════════════════════
    # 外部引用注入
    # ═══════════════════════════════════════════════════════════

    def set_mixin(self, mixin: LevelsMixin) -> None:
        """注入 ``LevelsMixin`` 实例，用于读写 ``levels_img``，
        并从 ``mixin_tool.img`` 读取源图像。

        通常传入持有 LevelsMixin 的 Tool（如 ``AnnotationTool``）。

        Args:
            mixin: 实现了 LevelsMixin 的对象实例。
        """
        self._mixin_tool = mixin

    @property
    def mixin_tool(self) -> LevelsMixin | None:
        """当前绑定的 LevelsMixin 实例。"""
        return self._mixin_tool

    # ═══════════════════════════════════════════════════════════
    # 直方图
    # ═══════════════════════════════════════════════════════════

    def _setup_hist(self) -> None:
        """创建直方图控件并嵌入 Hist_show_F 容器。"""
        self._hist = HistFigure()
        gl = QGridLayout(self.ui.Hist_show_F)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(self._hist, 0, 0)

    # ═══════════════════════════════════════════════════════════
    # UI 信号连接
    # ═══════════════════════════════════════════════════════════

    def _connect(self) -> None:
        """建立 UI 控件信号 → 槽函数 的连接。"""
        # 色阶滑块 → 实时计算
        self.ui.In_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_gray_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_light_hs.valueChanged.connect(self._sync_levels)
        # 通道切换 + 重置
        self.ui.Channels_cbb.currentTextChanged.connect(self._on_channel_changed)
        self.ui.Init_pb.clicked.connect(self._on_reset)

    # ═══════════════════════════════════════════════════════════
    # 显示 / UI 刷新
    # ═══════════════════════════════════════════════════════════

    def show(self) -> None:
        """显示对话框前刷新直方图并同步色阶参数到滑块。"""
        if self._mixin_tool is not None and self._mixin_tool.img is not None:
            self._hist.plot(self._mixin_tool.img, self._channel)
        self._load_levels_to_ui()
        super().show()

    def _load_levels_to_ui(self) -> None:
        """将当前通道的色阶参数同步到 UI 滑块。

        Gamma 值在模型中为 0.01–10.0，UI 显示为 1–1000，因此乘以 100。
        """
        lv = self.get_levels()
        self.ui.In_shadow_hs.setValue(int(lv[0]))
        self.ui.In_gray_hs.setValue(int(lv[1] * 100))   # gamma: 内部值 * 100
        self.ui.In_light_hs.setValue(int(lv[2]))
        self.ui.Out_shadow_hs.setValue(int(lv[3]))
        self.ui.Out_light_hs.setValue(int(lv[4]))

    # ═══════════════════════════════════════════════════════════
    # UI 事件响应
    # ═══════════════════════════════════════════════════════════

    def _sync_levels(self) -> None:
        """滑块值变更 → 写参数 → 计算色阶 → 写回 mixin_tool。

        五个滑块任一拖动时触发，实现实时预览效果。
        """
        lv = [
            self.ui.In_shadow_hs.value(),
            self.ui.In_gray_hs.value() / 100,   # gamma: UI 值 / 100
            self.ui.In_light_hs.value(),
            self.ui.Out_shadow_hs.value(),
            self.ui.Out_light_hs.value(),
        ]
        self.set_levels(lv)
        self.compute_levels()

    def _on_channel_changed(self, ch: str) -> None:
        """通道下拉切换 → 更新滑块 + 刷新直方图。"""
        self.channel = ch
        self._load_levels_to_ui()
        if self._mixin_tool is not None and self._mixin_tool.img is not None:
            self._hist.plot(self._mixin_tool.img, ch)

    def _on_reset(self) -> None:
        """重置按钮 → 恢复默认色阶参数 + 清除 mixin_tool 上的色阶图像。"""
        self.reset_levels()
        self._load_levels_to_ui()
        if self._mixin_tool is not None:
            self._mixin_tool.levels_img = None  # 恢复显示原始图像
