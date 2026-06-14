"""快速选择 View。

MVVM 原则：View 持有 img_label 控件引用，负责从控件读取数据传给 ViewModel，
并将 ViewModel 的计算结果写回控件。ViewModel 不直接触碰任何 widget。
"""

from __future__ import annotations

from openly.modules.annotation.views import fast_selectQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.annotation.viewmodels.fastselect_vm import FastSelectViewModel


class FastSelectView(FramelessDialog):
    """快速选择对话框（阈值/抓取/漫水填充）。

    持有 ``img_label`` 引用以读取/写入标注状态。
    ViewModel 仅处理纯数据计算和操作描述。
    """

    def __init__(self, view_model: FastSelectViewModel, parent=None):
        super().__init__(parent)
        self.vm = view_model
        self._img_label = None  # View 层持有控件引用

        self.ui = fast_selectQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._connect()

    def _connect(self) -> None:
        """连接 UI 控件 → View 逻辑。"""
        self.ui.Thre_cre_sel_pb.clicked.connect(lambda: self._start("threshold"))
        self.ui.GC_cre_sel_pb.clicked.connect(lambda: self._start("grabcut"))
        self.ui.FF_cre_sel_pb.clicked.connect(lambda: self._start("floodfill"))
        self.ui.FF_sel_seed_pb.clicked.connect(self._find_seed)
        self.ui.Finish_pb.clicked.connect(self._on_commit)
        self.ui.Cancel_pb.clicked.connect(self._on_cancel)
        self.ui.Fast_sel_methods_tw.currentChanged.connect(self._method_changed)
        self.ui.FF_lo_diff_hs.valueChanged.connect(self._ff_changed)
        self.ui.FF_up_diff_hs.valueChanged.connect(self._ff_changed)

        # ViewModel 信号 → View
        self.vm.segment_computed.connect(self._on_segment_computed)
        self.vm.finished.connect(lambda: self._hide_action_buttons())
        self.vm.cancelled.connect(lambda: self._hide_action_buttons())

    # ── img_label 绑定（仅在 View 层） ──

    def set_img_label(self, lbl) -> None:
        """绑定图像标注控件（仅 View 层持有引用）。"""
        self._img_label = lbl

    @property
    def img_label(self):
        return self._img_label

    # ── 操作启动 ──

    def _start(self, method: str) -> None:
        """启动快速选择（设置方法，标记 img_label 状态）。"""
        self.vm.method = method
        self._show_action_buttons()
        if self._img_label is not None:
            self._img_label.fast_cre_sel = True

    def _find_seed(self) -> None:
        """进入种子搜索模式。"""
        self._show_action_buttons()
        if self._img_label is not None:
            self._img_label.fast_seed_searching = True

    def _show_action_buttons(self) -> None:
        self.ui.Finish_pb.setVisible(True)
        self.ui.Cancel_pb.setVisible(True)

    def _hide_action_buttons(self) -> None:
        self.ui.Finish_pb.setVisible(False)
        self.ui.Cancel_pb.setVisible(False)

    # ── 方法切换 ──

    def _method_changed(self) -> None:
        self.vm.method = self.ui.Fast_sel_methods_tw.tabText(
            self.ui.Fast_sel_methods_tw.currentIndex()
        )

    def _ff_changed(self) -> None:
        """漫水填充参数变更 → 更新 ViewModel 并重新计算。"""
        ch = self.ui.FF_color_ch_cbb.currentText()
        lo, up = self.ui.FF_lo_diff_hs.value(), self.ui.FF_up_diff_hs.value()
        m = {
            "RGB": ("rgb_lo", "rgb_up"),
            "R": ("r_lo", "r_up"),
            "G": ("g_lo", "g_up"),
            "B": ("b_lo", "b_up"),
        }
        if ch in m:
            setattr(self.vm, m[ch][0], lo)
            setattr(self.vm, m[ch][1], up)

        # 从 img_label 读取数据 → 传给 ViewModel 计算
        if self._img_label is not None:
            self.vm.compute(
                rect=self._img_label.fast_rect,
                img=self._img_label.img,
                levels_img=self._img_label.levels_img,
                seed=self._img_label.seed if self._img_label else None,
            )

    # ── ViewModel → 控件 ──

    def _on_segment_computed(self, segment) -> None:
        """ViewModel 计算完成 → 将分割结果写回 img_label。"""
        if self._img_label is not None:
            self._img_label.fast_segment = segment
            self._img_label.update()

    # ── 提交 / 取消 ──

    def _on_commit(self) -> None:
        """确认选择：从 img_label 读取状态 → ViewModel 构建操作 → View 执行。"""
        if self._img_label is None:
            return

        segment = self._img_label.fast_segment
        action = self.vm.build_commit_action(
            segment=segment,
            task=getattr(self._img_label, "task", "detect"),
            use_pencil=getattr(self._img_label, "use_pencil", False),
            pencil_mode=getattr(self._img_label, "pencil_mode", "add"),
            cls=getattr(self._img_label, "cls", ""),
        )

        if action is not None:
            self._apply_action(action)
            self._img_label.Change_Label_Signal.emit()

        self._img_label.fast_segment = None
        self._img_label.update()
        self.vm.finished.emit()

    def _apply_action(self, action: dict) -> None:
        """在 img_label 上执行标注操作。"""
        if self._img_label is None:
            return
        atype = action["type"]
        if atype == "add_box":
            self._img_label.addBox(action["box"], action["cls"], action.get("format", "xywh"))
        elif atype == "add_segment":
            self._img_label.addSegment(action["segment"], action["cls"])
        elif atype == "remove_segment":
            self._img_label.removeSegment(action["segment"])

    def _on_cancel(self) -> None:
        """取消选择 → 清理 img_label 状态。"""
        if self._img_label is not None:
            self._img_label.fast_cre_sel = False
            self._img_label.fast_rect = None
            self._img_label.fast_seed_searching = False
            self._img_label.fast_segment = None
            self._img_label.update()
        self.vm.cancelled.emit()
