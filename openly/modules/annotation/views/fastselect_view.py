"""快速选择对话框 —— 阈值/抓取/漫水填充分割。

遵循 MVVM 架构：View 持有 ``FastSelectViewModel``，分割参数和算法收归 VM。

数据流:
    UI 控件 → VM.set_xxx() → VM.compute() → mixin_tool.FastSelectSegment
    Mixin 选区完成 → _on_mixin_select() → VM.compute()

依赖:
    FastSelectViewModel: 管理分割方法、参数和计算。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Signal

from openly.ui.commons.debounce_qt import debounce
from ultralytics_old.utils import threaded

from openly.modules.annotation.views import fast_selectQT_ui
from openly.ui.framework.base_dialog import FramelessDialog

if TYPE_CHECKING:
    from openly.modules.annotation.viewmodels.fast_select_vm import FastSelectViewModel
    from openly.modules.annotation.views.annotationtools.fast_select import FastSelectMixin


class FastSelectDialog(FramelessDialog):
    """快速选择对话框（阈值/抓取/漫水填充）。

    通过 ``FastSelectViewModel`` 管理分割参数和算法。
    """

    # ── 信号 ──
    cancelled = Signal()

    def __init__(self, view_model: FastSelectViewModel, parent=None) -> None:
        """初始化快速选择对话框。

        Args:
            view_model: 快速选区 ViewModel。
            parent: 父窗口。
        """
        super().__init__(parent)
        self.vm = view_model

        # ── UI 加载 ──
        self.ui = fast_selectQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 外部引用注入
    # ═══════════════════════════════════════════════════════

    def set_mixin(self, mixin: FastSelectMixin) -> None:
        """绑定 FastSelectMixin → VM，并连接 Mixin 选区信号。

        Args:
            mixin: 实现了 FastSelectMixin 的对象实例。
        """
        # 断开旧 Mixin 的信号
        old_mixin = self.vm.mixin_tool
        if old_mixin is not None:
            try:
                old_mixin.select_created.disconnect(self._on_mixin_select)
            except RuntimeError:
                pass
        self.vm.set_mixin(mixin)
        # 连接新 Mixin 的选区完成信号
        mixin.select_created.connect(self._on_mixin_select)

    @property
    def mixin_tool(self) -> FastSelectMixin | None:
        """当前绑定的 FastSelectMixin 实例。"""
        return self.vm.mixin_tool

    # ═══════════════════════════════════════════════════════
    # 生命周期
    # ═══════════════════════════════════════════════════════

    def showEvent(self, event) -> None:
        """显示时连接 Mixin 信号。"""
        super().showEvent(event)

    def closeEvent(self, event) -> None:
        """关闭时取消选择并断开 Mixin 信号。"""
        self._on_cancel()
        super().closeEvent(event)

    # ═══════════════════════════════════════════════════════
    # UI 连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """连接 UI 控件 → Dialog 逻辑。"""
        self.ui.Thre_cre_sel_pb.clicked.connect(lambda: self._start("threshold"))
        self.ui.GC_cre_sel_pb.clicked.connect(lambda: self._start("grabcut"))
        self.ui.FF_cre_sel_pb.clicked.connect(lambda: self._start("floodfill"))
        self.ui.FF_sel_seed_pb.clicked.connect(self._find_seed)
        self.ui.Finish_pb.clicked.connect(self._on_commit)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Fast_sel_methods_tw.currentChanged.connect(self._method_changed)
        self.ui.FF_lo_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.FF_up_diff_hs.valueChanged.connect(self._ff_changed)
        # Dialog_close_pb 由 init_ui() → _init_menu() 连接到 on_exit()，
        # closeEvent() 中已调用 _on_cancel()，无需重复连接。

        # 阈值滑块 → 重新计算
        self.ui.Thre_lo_th_hs.valueChanged.connect(lambda: self._recompute())
        self.ui.Thre_up_th_hs.valueChanged.connect(lambda: self._recompute())
        # GrabCut 反转
        self.ui.GC_invert_cb.stateChanged.connect(lambda: self._recompute())

        # 自身信号 → 控件更新
        self.cancelled.connect(lambda: self.ui.Finish_pb.setVisible(False))
        self.cancelled.connect(lambda: self.ui.Cancel_pb.setVisible(False))

    # ═══════════════════════════════════════════════════════
    # 操作启动
    # ═══════════════════════════════════════════════════════

    def _start(self, method: str) -> None:
        """启动快速选择，激活 Mixin 选区模式。

        Args:
            method: 分割方法名。
        """
        self.vm.start(method)
        self._show_action_buttons()

    def _find_seed(self) -> None:
        """进入种子搜索模式。"""
        self._show_action_buttons()
        mixin = self.vm.mixin_tool
        if mixin is not None:
            mixin.fast_seed_searching = True
            self.vm.set_prop("seed_searching", True)

    def _show_action_buttons(self) -> None:
        """显示提交/取消按钮。"""
        self.ui.Finish_pb.setVisible(True)
        self.ui.Cancel_pb.setVisible(True)

    # ═══════════════════════════════════════════════════════
    # Mixin 信号处理
    # ═══════════════════════════════════════════════════════

    def _on_mixin_select(self) -> None:
        """Mixin 完成选区（鼠标释放）→ 触发分割计算。"""
        mixin = self.vm.mixin_tool
        if mixin is None:
            return
        self.compute(
            rect=mixin.fast_rect,
            img=mixin.img,
            levels_img=mixin.levels_img,
            seed=mixin.seed,
        )

    # ═══════════════════════════════════════════════════════
    # 方法 / 参数切换
    # ═══════════════════════════════════════════════════════

    def _method_changed(self) -> None:
        """标签页切换 → 更新 VM 方法。"""
        tab_text = self.ui.Fast_sel_methods_tw.tabText(
            self.ui.Fast_sel_methods_tw.currentIndex()
        )
        self.vm.set_method(tab_text)
        # 仅在 floodfill 标签页显示通道选择
        self.ui.FF_color_ch_cbb.setVisible(tab_text == "floodfill")
        self._recompute()

    def _ff_changed(self) -> None:
        """漫水填充参数变更 → 更新 VM 参数并重新计算。"""
        ch = self.ui.FF_color_ch_cbb.currentText()
        lo, up = self.ui.FF_lo_diff_hs.value(), self.ui.FF_up_diff_hs.value()
        m = {
            "RGB": ("rgb_lo", "rgb_up"),
            "R": ("r_lo", "r_up"),
            "G": ("g_lo", "g_up"),
            "B": ("b_lo", "b_up"),
        }
        if ch in m:
            getattr(self.vm, f"set_{m[ch][0]}")(lo)
            getattr(self.vm, f"set_{m[ch][1]}")(up)

        mixin = self.vm.mixin_tool
        if mixin is not None:
            self.compute(
                rect=mixin.fast_rect,
                img=mixin.img,
                levels_img=mixin.levels_img,
                seed=mixin.seed,
            )

    # ═══════════════════════════════════════════════════════
    # 分割计算
    # ═══════════════════════════════════════════════════════

    def _recompute(self) -> None:
        """从 Mixin 读取当前选区状态并触发重算。"""
        mixin = self.vm.mixin_tool
        if mixin is None or not mixin.fast_rect:
            return
        self.compute(
            rect=mixin.fast_rect,
            img=mixin.img,
            levels_img=mixin.levels_img,
            seed=mixin.seed,
        )

    @debounce(10)
    @threaded
    def compute(
        self,
        rect: list | None,
        img: np.ndarray | None,
        levels_img: np.ndarray | None = None,
        seed: np.ndarray | None = None,
    ) -> None:
        """根据当前方法计算分割区域，结果写入 Mixin.FastSelectSegment。

        Args:
            rect: 选择矩形。
            img: 源图像。
            levels_img: 色阶调整后的图像。
            seed: 漫水填充种子点。
        """
        # 同步阈值参数到 VM
        self.vm.set_threshold_lo(self.ui.Thre_lo_th_sb.value())
        self.vm.set_threshold_up(self.ui.Thre_up_th_sb.value())
        self.vm.set_grabcut_invert(self.ui.GC_invert_cb.isChecked())
        self.vm.compute(rect, img, levels_img, seed)

    # ═══════════════════════════════════════════════════════
    # 提交 / 取消
    # ═══════════════════════════════════════════════════════

    def _on_commit(self) -> None:
        """提交 → VM.commit() 调用 Mixin 回调。"""
        self._hide_action_buttons()
        self.vm.commit()

    def _on_cancel(self) -> None:
        """取消选择 → 清理 Mixin 和 VM 状态。"""
        self.vm.cancel()
        self.cancelled.emit()

    def _hide_action_buttons(self) -> None:
        """隐藏提交/取消按钮。"""
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)
