"""LevelsDialog —— 色阶增强参数弹窗。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout

from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.charts.plot_widget import HistFigure
from openly.modules.annotation.views import levels_augmentQT_ui

if TYPE_CHECKING:
    from openly.modules.annotation.tools.plugins.levels_plugin import LevelsPlugin


class LevelsDialog(FramelessDialog):
    """色阶增强对话框 —— UI 与 LevelsPlugin 分离。"""

    def __init__(self, plugin: LevelsPlugin, parent=None) -> None:
        """初始化对话框。

        Args:
            plugin: 绑定的 LevelsPlugin。
            parent: Qt 父窗口。
        """
        super().__init__(parent)
        self._plugin = plugin
        self._block_ui: bool = False

        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self._apply_dynamic_text()
        self._hist: HistFigure | None = None
        self._setup_hist()
        self._connect()
        self._plugin.image_reloaded.connect(self._on_image_reloaded)
        self._load_levels_to_ui()

    def retranslate(self) -> None:
        """语言切换后刷新代码里设置的提示。"""
        self._apply_dynamic_text()

    def _apply_dynamic_text(self) -> None:
        """刷新不随 Designer 文案一起切换的提示。"""
        self.ui.Hide_augment_cb.setToolTip(
            self.tr("隐藏色阶增强，标注窗口恢复显示原图")
        )

    def showEvent(self, event) -> None:
        """显示前刷新直方图、同步参数并渲染预览。"""
        self._plugin.activate()
        if self._plugin.img is not None and self._hist is not None:
            self._hist.plot(self._plugin.img, self._plugin.channel)
        self._load_levels_to_ui()
        self._plugin.render_now()
        super().showEvent(event)

    def closeEvent(self, event) -> None:
        """关闭时标记插件弹窗已关。"""
        self._plugin.deactivate()
        super().closeEvent(event)

    def _on_image_reloaded(self) -> None:
        """换图后刷新直方图。"""
        if self.isVisible() and self._hist is not None and self._plugin.img is not None:
            self._hist.plot(self._plugin.img, self._plugin.channel)

    def _setup_hist(self) -> None:
        """创建直方图控件并嵌入 Hist_show_F 容器。"""
        self._hist = HistFigure()
        gl = QGridLayout(self.ui.Hist_show_F)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(self._hist, 0, 0)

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

    def _load_levels_to_ui(self) -> None:
        """将当前通道的色阶参数同步到滑块和数值框。"""
        lv = self._plugin.get_levels()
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

    def _on_slider_changed(self) -> None:
        """滑块拖动 → 同步数值框 → 写参数 → 刷新。"""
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
        """数值框变更 → 同步滑块 → 写参数 → 刷新。"""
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
        self._plugin.set_levels(lv)
        self._plugin.schedule_render()

    def _on_hide_toggled(self, checked: bool) -> None:
        """隐藏勾选。"""
        self._plugin.set_hidden(checked)

    def _on_channel_changed(self, ch: str) -> None:
        """通道下拉切换。"""
        self._plugin.channel = ch
        self._load_levels_to_ui()
        if self._plugin.img is not None and self._hist is not None:
            self._hist.plot(self._plugin.img, ch)

    def _on_reset(self) -> None:
        """重置按钮。"""
        self._plugin.reset_levels()
        self._load_levels_to_ui()
        self._plugin.render_now()
