"""进度条 View —— ProgressBar 对话框的薄包装。

继承 ``FramelessDialog``，接收 ``ProgressViewModel``。
"""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

from openly.modules.training.views import progressbarQT_ui
from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.training.viewmodels.progress_vm import ProgressViewModel


class ProgressView(FramelessDialog):
    """训练进度条对话框。

    连接 ultralytics PROGRESS_BAR 信号到 ViewModel。
    """

    def __init__(
        self,
        view_model: ProgressViewModel,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model
        self.ui = progressbarQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()

        # 监听 ViewModel 信号 → 更新 UI
        self.vm.progress_started.connect(self._on_start)
        self.vm.progress_updated.connect(self._on_update)
        self.vm.progress_reset.connect(self._on_reset)

        # 桥接 ultralytics PROGRESS_BAR 信号
        from ultralytics.utils import PROGRESS_BAR
        PROGRESS_BAR.Start_Signal.connect(self._on_ultra_start)
        PROGRESS_BAR.Set_Value_Signal.connect(self._on_ultra_update)
        PROGRESS_BAR.Reset_Signal.connect(self._on_reset)
        PROGRESS_BAR.Close_Signal.connect(self._on_close)

    def _on_ultra_start(self, title: str, head_txt: str, range_vals: list) -> None:
        """ultralytics 进度开始 → 更新 ViewModel 和 UI。"""
        self.vm.start(title, head_txt, range_vals)
        if self.vm._show_dialog:
            self.setWindowFlags(self.windowFlags())
            self.setModal(True)
            self.show()

    def _on_ultra_update(self, value: int, text: str) -> None:
        self.vm.set_value(value, text)

    def _on_start(self, title: str, head_text: str, range_vals: list) -> None:
        self.ui.Dialog_title_l.setText(title)
        self.ui.Show_mes_te.setPlainText(head_text)
        self.ui.ProgressBar.setRange(range_vals[0], range_vals[1])
        self.ui.ProgressBar.setValue(range_vals[0])
        self.ui.ProgressBar.setFormat(f"%v/{range_vals[1]}")

    def _on_update(self, value: int, text: str) -> None:
        self.ui.ProgressBar.setValue(value)
        if text:
            if self.ui.Show_mes_te.document().lineCount() > 1000:
                self.ui.Show_mes_te.setPlainText("")
            self.ui.Show_mes_te.append(text)
        QApplication.processEvents()

    def _on_reset(self) -> None:
        self.ui.ProgressBar.reset()

    def _on_close(self) -> None:
        """关闭进度条（检查是否允许中断）。"""
        if self.ui.ProgressBar.value() != self.ui.ProgressBar.maximum():
            from ultralytics.utils import PROGRESS_BAR
            if PROGRESS_BAR.permit_stop and not PROGRESS_BAR.isStop():
                PROGRESS_BAR.stop()
            else:
                return
        else:
            from ultralytics.utils import PROGRESS_BAR
            PROGRESS_BAR.stop()
        super().close()
