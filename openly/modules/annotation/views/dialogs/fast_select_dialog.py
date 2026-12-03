"""FastSelectDialog —— 快速选区参数配置弹窗。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QSpinBox, QWidget

from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.widgets.segmented_control import SegmentedControl
from openly.ui.widgets.range_slider import QRangeSlider
from openly.modules.annotation.views import fast_selectQT_ui

if TYPE_CHECKING:
    from openly.modules.annotation.tools.plugins.fast_select_plugin import (
        FastSelectPlugin,
    )


class FastSelectDialog(FramelessDialog):
    """快速选区对话框 —— UI 与插件状态分离，由 Panel 显示。"""

    def __init__(self, plugin: FastSelectPlugin, parent=None) -> None:
        """初始化对话框。

        Args:
            plugin: 绑定的 FastSelectPlugin 实例。
            parent: Qt 父窗口。
        """
        super().__init__(parent)
        self._plugin = plugin

        self.ui = fast_selectQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self._init_range_sliders()
        self.init_ui()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)
        self._segmented_control: SegmentedControl | None = None
        self._threshold_pb = None
        self._flood_pb = None
        self._connect()
        self._connect_plugin_signals()
        self._sync_initial_ui()

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """语言切换后刷新分段按钮文案。"""
        if self._threshold_pb is not None:
            self._threshold_pb.setText(self.tr("阈值分割"))
        if self._flood_pb is not None:
            self._flood_pb.setText(self.tr("漫水填充"))

    def showEvent(self, event) -> None:
        """显示时激活插件选区模式。"""
        self._plugin.activate()
        super().showEvent(event)

    def closeEvent(self, event) -> None:
        """关闭时停用插件并重置预览。"""
        self._plugin.deactivate(reset_preview=True)
        super().closeEvent(event)

    # ═══════════════════════════════════════════════════════
    # UI 构建
    # ═══════════════════════════════════════════════════════

    def _sync_initial_ui(self) -> None:
        """首次打开前将插件参数同步到控件。"""
        p = self._plugin
        self.ui.Thre_auto_cb.blockSignals(True)
        self.ui.Thre_invert_cb.blockSignals(True)
        self.ui.Thre_max_segments_sb.blockSignals(True)
        self.ui.Dilate_px_hs.blockSignals(True)
        self.ui.Dilate_px_sb.blockSignals(True)
        try:
            self.ui.Thre_auto_cb.setChecked(p.auto_threshold)
            self.ui.Thre_invert_cb.setChecked(p.auto_invert)
            self.ui.Thre_max_segments_sb.setValue(p.max_segments)
            self.ui.Dilate_px_hs.setValue(p.dilate_px)
            self.ui.Dilate_px_sb.setValue(p.dilate_px)
            self._on_auto_threshold_ui(p.auto_threshold)
        finally:
            self.ui.Thre_auto_cb.blockSignals(False)
            self.ui.Thre_invert_cb.blockSignals(False)
            self.ui.Thre_max_segments_sb.blockSignals(False)
            self.ui.Dilate_px_hs.blockSignals(False)
            self.ui.Dilate_px_sb.blockSignals(False)
        ch = self.ui.FF_color_ch_cbb.currentText()
        self._on_ff_channel_changed(ch)

    def _init_range_sliders(self) -> None:
        """用 QRangeSlider 替换阈值页 3 个 QWidget 占位符。"""
        grid = self.ui.threshold_grid
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 0)
        grid.setColumnStretch(3, 0)

        p = self._plugin
        self._h_rs = self._create_range_slider(
            self.ui.Thre_H_rs, 0, 179, p.h_lo, p.h_up,
            self.ui.Thre_H_lo_sb, self.ui.Thre_H_up_sb,
        )
        self._s_rs = self._create_range_slider(
            self.ui.Thre_S_rs, 0, 255, p.s_lo, p.s_up,
            self.ui.Thre_S_lo_sb, self.ui.Thre_S_up_sb,
        )
        self._v_rs = self._create_range_slider(
            self.ui.Thre_V_rs, 0, 255, p.v_lo, p.v_up,
            self.ui.Thre_V_lo_sb, self.ui.Thre_V_up_sb,
        )
        self._refresh_track_colors()

    @staticmethod
    def _hsv_to_qcolor(h: int, s: int, v: int) -> QColor:
        """HSV 转 QColor (RGB)，用于生成轨道渐变色阶。"""
        pixel = np.uint8([[[h, s, v]]])
        b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
        return QColor(int(r), int(g), int(b))

    def _refresh_track_colors(self) -> None:
        """更新三个 QRangeSlider 的轨道渐变，反映当前 HSV 参数。"""
        p = self._plugin
        h_stops: list[tuple[float, QColor]] = []
        for h_val in [0, 30, 60, 90, 120, 150, 179]:
            h_stops.append((h_val / 179.0, self._hsv_to_qcolor(h_val, 255, 255)))
        self._h_rs.setTrackStops(h_stops)

        h_mid = (p.h_lo + p.h_up) // 2
        sat_color = self._hsv_to_qcolor(h_mid, 255, 255)
        self._s_rs.setTrackStops([
            (0.0, QColor(170, 170, 170)),
            (1.0, sat_color),
        ])

        self._v_rs.setTrackStops([
            (0.0, QColor(0, 0, 0)),
            (1.0, QColor(255, 255, 255)),
        ])

    def _create_range_slider(
        self,
        placeholder: QWidget,
        min_val: int,
        max_val: int,
        lo: int,
        up: int,
        lo_sb: QSpinBox,
        up_sb: QSpinBox,
    ) -> QRangeSlider:
        """创建 QRangeSlider 替换占位 QWidget。"""
        placeholder_layout = QHBoxLayout(placeholder)
        placeholder_layout.setContentsMargins(0, 0, 0, 0)
        rs = QRangeSlider(placeholder)
        rs.setRange(min_val, max_val)
        rs.setValue((lo, up))
        placeholder_layout.addWidget(rs)

        rs.lowerChanged.connect(lo_sb.setValue)
        rs.upperChanged.connect(up_sb.setValue)
        lo_sb.valueChanged.connect(rs.setLower)
        up_sb.valueChanged.connect(rs.setUpper)

        return rs

    def _sync_hsv_from_plugin(self) -> None:
        """从插件 HSV 参数同步滑块与 SpinBox（blockSignals 防重算）。"""
        p = self._plugin
        self._h_rs.blockSignals(True)
        self._s_rs.blockSignals(True)
        self._v_rs.blockSignals(True)
        self.ui.Thre_H_lo_sb.blockSignals(True)
        self.ui.Thre_H_up_sb.blockSignals(True)
        self.ui.Thre_S_lo_sb.blockSignals(True)
        self.ui.Thre_S_up_sb.blockSignals(True)
        self.ui.Thre_V_lo_sb.blockSignals(True)
        self.ui.Thre_V_up_sb.blockSignals(True)

        self._h_rs.setValue((p.h_lo, p.h_up))
        self._s_rs.setValue((p.s_lo, p.s_up))
        self._v_rs.setValue((p.v_lo, p.v_up))
        self.ui.Thre_H_lo_sb.setValue(p.h_lo)
        self.ui.Thre_H_up_sb.setValue(p.h_up)
        self.ui.Thre_S_lo_sb.setValue(p.s_lo)
        self.ui.Thre_S_up_sb.setValue(p.s_up)
        self.ui.Thre_V_lo_sb.setValue(p.v_lo)
        self.ui.Thre_V_up_sb.setValue(p.v_up)

        self._h_rs.blockSignals(False)
        self._s_rs.blockSignals(False)
        self._v_rs.blockSignals(False)
        self.ui.Thre_H_lo_sb.blockSignals(False)
        self.ui.Thre_H_up_sb.blockSignals(False)
        self.ui.Thre_S_lo_sb.blockSignals(False)
        self.ui.Thre_S_up_sb.blockSignals(False)
        self.ui.Thre_V_lo_sb.blockSignals(False)
        self.ui.Thre_V_up_sb.blockSignals(False)

        self._refresh_track_colors()

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → 插件逻辑。"""
        sc = SegmentedControl(self.ui.segmented_placeholder)
        threshold_pb = sc.add_segment(self.tr("阈值分割"))
        threshold_pb.setMinimumWidth(96)
        threshold_pb.setFixedHeight(28)
        flood_pb = sc.add_segment(self.tr("漫水填充"))
        flood_pb.setMinimumWidth(96)
        flood_pb.setFixedHeight(28)
        sam_pb = sc.add_segment("SAM")
        sam_pb.setFixedSize(72, 28)
        self._threshold_pb = threshold_pb
        self._flood_pb = flood_pb
        sc.currentChanged.connect(self._on_method_clicked)
        self._segmented_control = sc
        placeholder_layout = QHBoxLayout(self.ui.segmented_placeholder)
        placeholder_layout.setContentsMargins(16, 8, 16, 0)
        placeholder_layout.addWidget(sc)

        self.ui.FF_sel_seed_pb.clicked.connect(self._plugin.toggle_seed_search)
        self.ui.Sam_clear_pb.clicked.connect(self._plugin.clear_sam_prompts)
        self.ui.Thre_color_pick_pb.clicked.connect(self._plugin.toggle_color_picking)
        self.ui.Finish_pb.clicked.connect(self._plugin.commit)
        self.ui.Cancel_pb.clicked.connect(self._plugin.cancel)
        self.ui.FF_lo_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.FF_up_diff_hs.valueChanged.connect(self._ff_changed)

        p = self._plugin
        self._h_rs.lowerChanged.connect(
            lambda v: (setattr(p, "h_lo", v), self._on_hsv_changed()),
        )
        self._h_rs.upperChanged.connect(
            lambda v: (setattr(p, "h_up", v), self._on_hsv_changed()),
        )
        self._s_rs.lowerChanged.connect(
            lambda v: (setattr(p, "s_lo", v), p.recompute()),
        )
        self._s_rs.upperChanged.connect(
            lambda v: (setattr(p, "s_up", v), p.recompute()),
        )
        self._v_rs.lowerChanged.connect(
            lambda v: (setattr(p, "v_lo", v), p.recompute()),
        )
        self._v_rs.upperChanged.connect(
            lambda v: (setattr(p, "v_up", v), p.recompute()),
        )

        self.ui.Thre_auto_cb.toggled.connect(self._on_auto_toggled)
        self.ui.Thre_invert_cb.toggled.connect(
            lambda checked: (setattr(p, "auto_invert", checked), p.recompute()),
        )
        self.ui.Thre_max_segments_sb.valueChanged.connect(
            lambda v: (setattr(p, "max_segments", v), p.recompute()),
        )
        self.ui.Dilate_px_hs.valueChanged.connect(
            lambda v: (setattr(p, "dilate_px", v), p.recompute()),
        )
        self.ui.FF_color_ch_cbb.currentTextChanged.connect(self._on_ff_channel_changed)

    def _connect_plugin_signals(self) -> None:
        """插件 → 对话框 UI 同步。"""
        p = self._plugin
        p.action_buttons_requested.connect(self._on_action_buttons)
        p.seed_button_text_changed.connect(self.ui.FF_sel_seed_pb.setText)
        p.color_pick_text_changed.connect(self.ui.Thre_color_pick_pb.setText)
        p.hsv_params_changed.connect(self._sync_hsv_from_plugin)
        p.auto_threshold_ui_changed.connect(self._on_auto_threshold_ui)
        p.sam_status_changed.connect(self.ui.Sam_status_l.setText)
        p.user_warning.connect(self._on_user_warning)

    def _on_action_buttons(self, visible: bool) -> None:
        """显示或隐藏提交/取消按钮。"""
        self.ui.Finish_pb.setVisible(visible)
        self.ui.Cancel_pb.setVisible(visible)

    def _on_auto_threshold_ui(self, auto_on: bool) -> None:
        """自动阈值开关 → 同步 V 通道控件可用状态。"""
        self.ui.Thre_invert_cb.setEnabled(auto_on)
        self._v_rs.setEnabled(not auto_on)
        self.ui.Thre_V_lo_sb.setEnabled(not auto_on)
        self.ui.Thre_V_up_sb.setEnabled(not auto_on)

    def _on_method_clicked(self, index: int) -> None:
        """分段控件点击 → 切换方法 + StackedWidget 页面。"""
        methods = ("threshold", "floodfill", "sam")
        self.ui.Fast_sel_methods_sw.setCurrentIndex(index)
        if 0 <= index < len(methods):
            self._plugin.set_method(methods[index])

    def _on_user_warning(self, payload: dict) -> None:
        """后台失败回到界面线程后再弹窗。"""
        from openly.ui.framework.dialogs import MessageDialog

        MessageDialog.warning(self, payload["title"], payload["message"])

    def _on_auto_toggled(self, checked: bool) -> None:
        """自动计算开关 → 更新插件参数并重算。"""
        self._plugin.auto_threshold = checked
        self._on_auto_threshold_ui(checked)
        self._plugin.recompute()

    def _on_hsv_changed(self) -> None:
        """HSV 参数变更 → 刷新轨道颜色 + 重算选区。"""
        self._refresh_track_colors()
        self._plugin.recompute()

    def _ff_changed(self) -> None:
        """漫水填充参数变更 → 更新插件参数并重新计算。"""
        ch = self.ui.FF_color_ch_cbb.currentText()
        lo = self.ui.FF_lo_diff_hs.value()
        up = self.ui.FF_up_diff_hs.value()
        self._plugin.set_floodfill_channel_diff(ch, lo, up)

    def _on_ff_channel_changed(self, ch: str) -> None:
        """切换颜色通道时，将存储的 per-channel 参数同步到滑块。"""
        lo, up = self._plugin.get_floodfill_channel_diff(ch)
        self.ui.FF_lo_diff_hs.blockSignals(True)
        self.ui.FF_up_diff_hs.blockSignals(True)
        self.ui.FF_lo_diff_sb.blockSignals(True)
        self.ui.FF_up_diff_sb.blockSignals(True)
        try:
            self.ui.FF_lo_diff_hs.setValue(lo)
            self.ui.FF_up_diff_hs.setValue(up)
            self.ui.FF_lo_diff_sb.setValue(lo)
            self.ui.FF_up_diff_sb.setValue(up)
        finally:
            self.ui.FF_lo_diff_hs.blockSignals(False)
            self.ui.FF_up_diff_hs.blockSignals(False)
            self.ui.FF_lo_diff_sb.blockSignals(False)
            self.ui.FF_up_diff_sb.blockSignals(False)
