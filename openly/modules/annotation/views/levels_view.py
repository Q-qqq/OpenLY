"""色阶增强 View。

MVVM 原则：View 持有 img_label 控件引用，负责从控件读取数据传给 ViewModel，
并将 ViewModel 的计算结果写回控件。ViewModel 不直接触碰任何 widget。
"""

from __future__ import annotations

from openly.modules.annotation.views import levels_augmentQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.annotation.viewmodels.levels_vm import LevelsAugmentViewModel
from openly.ui.charts.plot_widget import HistFigure
from PySide6.QtWidgets import QGridLayout


class LevelsAugmentView(FramelessDialog):
    """色阶增强对话框。

    持有 ``img_label`` 引用以读取/写入图像数据。
    ViewModel 仅处理纯数据计算，不接触控件。
    """

    def __init__(self, view_model: LevelsAugmentViewModel, parent=None):
        super().__init__(parent)
        self.vm = view_model
        self._img_label = None  # View 层持有控件引用
        self._hist: HistFigure | None = None

        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._setup_hist()
        self._connect()

    def _setup_hist(self) -> None:
        self._hist = HistFigure()
        gl = QGridLayout(self.ui.Hist_show_F)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.addWidget(self._hist, 0, 0)

    def _connect(self) -> None:
        """连接 UI 控件 → View 逻辑（View 负责桥接控件和 ViewModel）。"""
        self.ui.In_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_gray_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Channels_cbb.currentTextChanged.connect(self._on_channel_changed)
        self.ui.Init_pb.clicked.connect(self._on_reset)

        # ViewModel 信号（供跨模块使用）
        self.vm.levels_applied.connect(self._on_levels_applied)

    # ── img_label 绑定（View 层持有，ViewModel 不触碰） ──

    def set_img_label(self, img_label) -> None:
        """绑定图像标注控件（仅 View 层持有引用）。"""
        self._img_label = img_label

    @property
    def img_label(self):
        return self._img_label

    # ── 显示/刷新 ──

    def show(self) -> None:
        if self._img_label is not None and self._img_label.img is not None:
            self._hist.plot(self._img_label.img, self.vm.channel)
        self._load_levels_to_ui()
        super().show()

    def _load_levels_to_ui(self) -> None:
        lv = self.vm.get_levels()
        self.ui.In_shadow_hs.setValue(int(lv[0]))
        self.ui.In_gray_hs.setValue(int(lv[1] * 100))
        self.ui.In_light_hs.setValue(int(lv[2]))
        self.ui.Out_shadow_hs.setValue(int(lv[3]))
        self.ui.Out_light_hs.setValue(int(lv[4]))

    def _sync_levels(self) -> None:
        """从 UI 滑块读取色阶 → 更新 ViewModel → 计算 → 写回 img_label。"""
        lv = [
            self.ui.In_shadow_hs.value(),
            self.ui.In_gray_hs.value() / 100,
            self.ui.In_light_hs.value(),
            self.ui.Out_shadow_hs.value(),
            self.ui.Out_light_hs.value(),
        ]
        self.vm.set_levels(lv)

        if self._img_label is not None and self._img_label.img is not None:
            result = self.vm.compute_levels(self._img_label.img)
            if result is not None:
                self._img_label.levels_img = result
                self._img_label.update()

    def _on_channel_changed(self, ch: str) -> None:
        self.vm.channel = ch
        self._load_levels_to_ui()
        if self._img_label is not None and self._img_label.img is not None:
            self._hist.plot(self._img_label.img, ch)

    def _on_reset(self) -> None:
        self.vm.reset_levels()
        self._load_levels_to_ui()
        if self._img_label is not None:
            self._img_label.levels_img = None
            self._img_label.update()

    def _on_levels_applied(self, result) -> None:
        """ViewModel 计算完成 → 应用到控件（供外部触发）。"""
        if self._img_label is not None and result is not None:
            self._img_label.levels_img = result
            self._img_label.update()
