"""色阶增强对话框 —— 图像色阶调整。

遵循 MVVM 架构：View 持有 ``LevelsAugmentViewModel``，色阶参数和计算逻辑收归 VM。

数据流:
    UI 滑块 → _sync_levels() → VM.set_levels() → VM.compute_levels() → mixin_tool.levels_img
    通道切换 → _on_channel_changed() → VM.set_channel() + 直方图刷新

依赖:
    LevelsAugmentViewModel: 管理色阶参数和计算。
    HistFigure: 内嵌直方图控件。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QGridLayout

from openly.modules.annotation.views import levels_augmentQT_ui
from openly.ui.charts.plot_widget import HistFigure
from openly.ui.framework.base_dialog import FramelessDialog

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.levels_augment_vm import LevelsAugmentViewModel
    from openly.modules.annotation.views.annotationtools.levels import LevelsMixin


class LevelsAugmentDialog(FramelessDialog):
    """色阶增强对话框。

    通过 ``LevelsAugmentViewModel`` 管理色阶参数和计算逻辑。
    """

    def __init__(self, view_model: LevelsAugmentViewModel, parent=None) -> None:
        """初始化色阶增强对话框。

        Args:
            view_model: 色阶增强 ViewModel。
            parent: 父窗口。
        """
        super().__init__(parent)
        self.vm = view_model
        self._hist: HistFigure | None = None

        # ── UI 加载 ──
        self.ui = levels_augmentQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._setup_hist()
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 外部引用注入
    # ═══════════════════════════════════════════════════════

    def set_mixin(self, mixin: LevelsMixin) -> None:
        """注入 ``LevelsMixin`` 实例，委托给 VM。

        Args:
            mixin: 实现了 LevelsMixin 的对象实例。
        """
        self.vm.set_mixin(mixin)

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
        # 色阶滑块 → 实时计算
        self.ui.In_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_gray_hs.valueChanged.connect(self._sync_levels)
        self.ui.In_light_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_shadow_hs.valueChanged.connect(self._sync_levels)
        self.ui.Out_light_hs.valueChanged.connect(self._sync_levels)
        # 通道切换 + 重置
        self.ui.Channels_cbb.currentTextChanged.connect(self._on_channel_changed)
        self.ui.Init_pb.clicked.connect(self._on_reset)

    # ═══════════════════════════════════════════════════════
    # 显示 / UI 刷新
    # ═══════════════════════════════════════════════════════

    def show(self) -> None:
        """显示对话框前刷新直方图并同步色阶参数到滑块。"""
        mixin = self.vm.mixin_tool
        if mixin is not None and mixin.img is not None:
            self._hist.plot(mixin.img, self.vm.channel)
        self._load_levels_to_ui()
        super().show()

    def _load_levels_to_ui(self) -> None:
        """将当前通道的色阶参数同步到 UI 滑块。

        Gamma 值在模型中为 0.01–10.0，UI 显示为 1–1000，因此乘以 100。
        """
        lv = self.vm.get_levels()
        self.ui.In_shadow_hs.setValue(int(lv[0]))
        self.ui.In_gray_hs.setValue(int(lv[1] * 100))   # gamma: 内部值 * 100
        self.ui.In_light_hs.setValue(int(lv[2]))
        self.ui.Out_shadow_hs.setValue(int(lv[3]))
        self.ui.Out_light_hs.setValue(int(lv[4]))

    # ═══════════════════════════════════════════════════════
    # UI 事件响应
    # ═══════════════════════════════════════════════════════

    def _sync_levels(self) -> None:
        """滑块值变更 → 写参数到 VM → 计算色阶。

        五个滑块任一拖动时触发，实现实时预览效果。
        """
        lv = [
            self.ui.In_shadow_hs.value(),
            self.ui.In_gray_hs.value() / 100,   # gamma: UI 值 / 100
            self.ui.In_light_hs.value(),
            self.ui.Out_shadow_hs.value(),
            self.ui.Out_light_hs.value(),
        ]
        self.vm.set_levels(lv)
        self.vm.compute_levels()

    def _on_channel_changed(self, ch: str) -> None:
        """通道下拉切换 → 更新 VM + 滑块 + 刷新直方图。

        Args:
            ch: 通道名（"RGB" / "R" / "G" / "B"）。
        """
        self.vm.set_channel(ch)
        self._load_levels_to_ui()
        mixin = self.vm.mixin_tool
        if mixin is not None and mixin.img is not None:
            self._hist.plot(mixin.img, ch)

    def _on_reset(self) -> None:
        """重置按钮 → 恢复默认色阶参数 + 清除色阶图像。"""
        self.vm.reset_levels()
        self._load_levels_to_ui()
        mixin = self.vm.mixin_tool
        if mixin is not None:
            mixin.levels_img = None  # 恢复显示原始图像
