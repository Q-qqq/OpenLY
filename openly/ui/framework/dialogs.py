"""无边框对话框组件模块。

提供 ``MessageDialog``、``InputDialog`` 和 ``WaitDialog`` —— 常用对话框，
基于 ``FramelessDialog``，接受 Qt Designer UI 类作为依赖注入。
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPen, QBrush, QPixmap, QFont, QPolygon, QPaintDevice, QCloseEvent, QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QMessageBox,
    QWidget,
)

from openly.ui.framework.base_dialog import FramelessDialog


def _fit_standard_buttons(box: QDialogButtonBox) -> None:
    """按标准按钮角色锁定宽高。

    Args:
        box: 对话框按钮盒。
    """
    sizes = {
        QDialogButtonBox.StandardButton.Ok: (72, 32),
        QDialogButtonBox.StandardButton.Save: (72, 32),
        QDialogButtonBox.StandardButton.Open: (72, 32),
        QDialogButtonBox.StandardButton.Cancel: (72, 32),
        QDialogButtonBox.StandardButton.Close: (72, 32),
        QDialogButtonBox.StandardButton.Apply: (72, 32),
        QDialogButtonBox.StandardButton.Reset: (72, 32),
        QDialogButtonBox.StandardButton.Retry: (72, 32),
        QDialogButtonBox.StandardButton.Ignore: (72, 32),
        QDialogButtonBox.StandardButton.Abort: (72, 32),
        QDialogButtonBox.StandardButton.Yes: (56, 32),
        QDialogButtonBox.StandardButton.No: (56, 32),
        QDialogButtonBox.StandardButton.Discard: (80, 32),
    }
    for button in box.buttons():
        width, height = sizes.get(box.standardButton(button), (72, 32))
        button.setFixedSize(QSize(width, height))


class MessageDialog(FramelessDialog):
    """无边框消息对话框，类似于 ``QMessageBox``。

    UI 类通过构造函数注入，避免硬编码对 openly.design 的依赖。
    """

    def __init__(self, parent=None, ui_class: Any = None) -> None:
        super().__init__(parent)
        self.clicked_button: QDialogButtonBox.StandardButton | None = None

        if ui_class is not None:
            self.ui = ui_class()
            self.ui.setupUi(self)
            self.init_ui()
            self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
            self.setModal(True)

    def init_ui(self) -> None:
        """初始化 UI（被子类重写时调用 super）。"""
        if self.ui is None:
            return
        super().init_ui()

    def init_menu(self) -> None:
        super().init_menu()
        if self.ui:
            self.ui.Close_pb.clicked.connect(self.reject)

    def setup_ui(
        self,
        title: str = "",
        message: str = "",
        icon: QMessageBox.Icon | None = None,
        buttons: QDialogButtonBox.StandardButtons = QDialogButtonBox.Ok,
    ) -> None:
        """配置对话框外观。

        Args:
            title: 标题。
            message: 消息内容。
            icon: 图标类型。
            buttons: 按钮集合。
        """
        if self.ui is None:
            return
        self.setWindowTitle(title)
        self.ui.Dialog_title_l.setText(title)
        self.ui.message_l.setText(message)
        self._set_icon(icon)
        self.ui.buttonBox.setStandardButtons(buttons)
        _fit_standard_buttons(self.ui.buttonBox)
        self.ui.buttonBox.clicked.connect(self._on_button_clicked)
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)

    def _on_button_clicked(self, button) -> None:
        self.clicked_button = self.ui.buttonBox.standardButton(button)
        self.accept()

    def _set_icon(self, icon: QMessageBox.Icon | None) -> None:
        if self.ui is None or icon is None:
            if self.ui:
                self.ui.icon_l.hide()
            return

        color_map = {
            QMessageBox.Information: (Qt.blue, "i"),
            QMessageBox.Warning: (Qt.yellow, "!"),
            QMessageBox.Critical: (Qt.red, "X"),
            QMessageBox.Question: (Qt.green, "?"),
        }
        if icon not in color_map:
            self.ui.icon_l.hide()
            return

        color, text = color_map[icon]
        pixmap = QPixmap(32, 32)
        pixmap.fill(Qt.transparent)  # type: ignore[arg-type]
        painter = QPainter(pixmap)

        if icon == QMessageBox.Warning:
            painter.setPen(QPen(color, 2))  # type: ignore[arg-type]
            painter.setBrush(QBrush(color))  # type: ignore[arg-type]
            from PySide6.QtCore import QPoint

            points = [QPoint(16, 2), QPoint(2, 30), QPoint(30, 30)]
            painter.drawPolygon(QPolygon(points))
            painter.setPen(QPen(Qt.black, 2))
        else:
            painter.setPen(QPen(color, 2))  # type: ignore[arg-type]
            painter.setBrush(QBrush(color))  # type: ignore[arg-type]
            painter.drawEllipse(2, 2, 28, 28)
            painter.setPen(Qt.white)

        painter.setFont(QFont("Arial", 20))
        painter.drawText(pixmap.rect(), Qt.AlignCenter, text)
        painter.end()
        self.ui.icon_l.setPixmap(pixmap)
        self.ui.icon_l.show()

    def set_title(self, title: str) -> None:
        if self.ui:
            self.ui.Dialog_title_l.setText(title)
        self.setWindowTitle(title)

    def set_message(self, message: str) -> None:
        if self.ui:
            self.ui.message_l.setText(message)

    def set_icon(self, icon: QMessageBox.Icon | None) -> None:
        self._set_icon(icon)

    # ── 静态工厂方法 ──

    @staticmethod
    def information(
        parent, title: str, message: str, buttons=QDialogButtonBox.Ok
    ) -> QDialogButtonBox.StandardButton | None:
        from openly.ui.framework import message_dialog_ui

        dialog = MessageDialog(parent, message_dialog_ui.Ui_MessageDialog)
        dialog.setup_ui(title, message, QMessageBox.Information, buttons)
        dialog.exec()
        return dialog.clicked_button

    @staticmethod
    def warning(
        parent, title: str, message: str, buttons=QDialogButtonBox.Ok
    ) -> QDialogButtonBox.StandardButton | None:
        from openly.ui.framework import message_dialog_ui

        dialog = MessageDialog(parent, message_dialog_ui.Ui_MessageDialog)
        dialog.setup_ui(title, message, QMessageBox.Warning, buttons)
        dialog.exec()
        return dialog.clicked_button

    @staticmethod
    def critical(
        parent, title: str, message: str, buttons=QDialogButtonBox.Ok
    ) -> QDialogButtonBox.StandardButton | None:
        from openly.ui.framework import message_dialog_ui

        dialog = MessageDialog(parent, message_dialog_ui.Ui_MessageDialog)
        dialog.setup_ui(title, message, QMessageBox.Critical, buttons)
        dialog.exec()
        return dialog.clicked_button

    @staticmethod
    def question(
        parent,
        title: str,
        message: str,
        buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
    ) -> QDialogButtonBox.StandardButton | None:
        from openly.ui.framework import message_dialog_ui

        dialog = MessageDialog(parent, message_dialog_ui.Ui_MessageDialog)
        dialog.setup_ui(title, message, QMessageBox.Question, buttons)
        dialog.exec()
        return dialog.clicked_button


class InputDialog(FramelessDialog):
    """无边框输入对话框。

    UI 类通过构造函数注入，避免硬编码对 openly.ui.framework 的依赖。
    支持文本/密码/整数/浮点/下拉选择/多行文本输入。
    """

    def __init__(self, parent=None, ui_class: Any = None) -> None:
        super().__init__(parent)
        self.input_text: str = ""
        self._input_widget = None  # 当前活动的输入控件（QLineEdit/QComboBox/QTextEdit）
        self._input_mode: str = "text"  # text / password / int / double / item / multiline

        if ui_class is not None:
            self.ui = ui_class()
            self.ui.setupUi(self)
            self.init_ui()
            self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
            self.setModal(True)

    def init_ui(self) -> None:
        if self.ui is None:
            return
        super().init_ui()
        _fit_standard_buttons(self.ui.buttonBox)

    def init_menu(self) -> None:
        super().init_menu()
        if self.ui:
            self.ui.Close_pb.clicked.connect(self.reject)

    def setup_ui(
        self,
        title: str = "",
        label: str = "",
        default_text: str = "",
    ) -> None:
        """配置标准文本输入对话框。"""
        if self.ui is None:
            return
        self._input_mode = "text"
        self._input_widget = self.ui.input_le
        self.setWindowTitle(title)
        self.ui.Dialog_title_l.setText(title)
        self.ui.input_label.setText(label)
        self.ui.input_le.setText(default_text)
        self.ui.buttonBox.accepted.connect(self._accept)
        self.ui.buttonBox.rejected.connect(self.reject)
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)

    def _accept(self) -> None:
        if self._input_mode == "item":
            self.input_text = self._input_widget.currentText()
        elif self._input_mode == "multiline":
            self.input_text = self._input_widget.toPlainText()
        else:
            self.input_text = self._input_widget.text()
        self.accept()

    # ── 增强输入模式 ──

    def _replace_input_widget(self, new_widget) -> None:
        """在布局中替换原始 QLineEdit 为新的输入控件。"""
        from PySide6.QtWidgets import QLineEdit, QComboBox, QTextEdit

        layout = self.ui.input_le.parent().layout()
        if layout is None:
            return
        # 找到 input_le 在布局中的位置
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item and item.widget() is self.ui.input_le:
                # 隐藏原控件
                self.ui.input_le.hide()
                layout.removeWidget(self.ui.input_le)
                break
        self._input_widget = new_widget
        layout.addWidget(new_widget)

    def setup_password_ui(self, title: str, label: str, default_text: str = "") -> None:
        """配置密码输入（EchoMode=Password）。"""
        self.setup_ui(title, label, default_text)
        self._input_mode = "password"
        self.ui.input_le.setEchoMode(
            self.ui.input_le.__class__().echoMode().__class__.Password
        )
        from PySide6.QtWidgets import QLineEdit
        self.ui.input_le.setEchoMode(QLineEdit.EchoMode.Password)

    def setup_double_ui(
        self, title: str, label: str, value: float = 0.0,
        decimals: int = 2, min_val: float | None = None,
        max_val: float | None = None, step: float = 1.0,
    ) -> None:
        """配置浮点数输入。"""
        from PySide6.QtGui import QDoubleValidator

        self.setup_ui(title, label, str(value))
        self._input_mode = "double"
        validator = QDoubleValidator()
        validator.setDecimals(decimals)
        if min_val is not None:
            validator.setBottom(min_val)
        if max_val is not None:
            validator.setTop(max_val)
        self.ui.input_le.setValidator(validator)

    def setup_int_ui(
        self, title: str, label: str, value: int = 0,
        min_val: int | None = None, max_val: int | None = None,
    ) -> None:
        """配置整数输入。"""
        from PySide6.QtGui import QIntValidator

        self.setup_ui(title, label, str(value))
        self._input_mode = "int"
        validator = QIntValidator()
        if min_val is not None:
            validator.setBottom(min_val)
        if max_val is not None:
            validator.setTop(max_val)
        self.ui.input_le.setValidator(validator)

    def setup_item_ui(
        self, title: str, label: str,
        items: list[str], current: int = 0, editable: bool = False,
    ) -> None:
        """配置下拉选择输入。"""
        from PySide6.QtWidgets import QComboBox

        self.setup_ui(title, label, "")
        self._input_mode = "item"
        combo = QComboBox()
        combo.addItems(items)
        combo.setEditable(editable)
        if 0 <= current < len(items):
            combo.setCurrentIndex(current)
        self._replace_input_widget(combo)

    def setup_multiline_ui(self, title: str, label: str, text: str = "") -> None:
        """配置多行文本输入。"""
        from PySide6.QtWidgets import QTextEdit

        self.setup_ui(title, label, "")
        self._input_mode = "multiline"
        te = QTextEdit()
        te.setPlainText(text)
        te.setMinimumHeight(100)
        self._replace_input_widget(te)

    # ── 取值方法 ──

    def double_value(self) -> float:
        """获取浮点数值。"""
        return float(self.input_text) if self.input_text else 0.0

    def int_value(self) -> int:
        """获取整数值。"""
        return int(self.input_text) if self.input_text else 0

    def item_index(self) -> int:
        """获取下拉选择的索引。"""
        if self._input_mode == "item" and self._input_widget:
            return self._input_widget.currentIndex()
        return -1

    # ── 静态工厂方法 ──

    @staticmethod
    def get_text(
        parent, title: str, label: str, default_text: str = ""
    ) -> tuple[str, bool]:
        """显示文本输入对话框。

        Returns:
            ``(input_text, accepted)`` 元组。
        """
        from openly.ui.framework import input_dialog_ui

        dialog = InputDialog(parent, input_dialog_ui.Ui_InputDialog)
        dialog.setup_ui(title, label, default_text)
        result = dialog.exec()
        return dialog.input_text, result == QDialog.DialogCode.Accepted

    @staticmethod
    def get_password(
        parent, title: str, label: str, text: str = "",
    ) -> tuple[str, bool]:
        """显示密码输入对话框。

        Returns:
            ``(password, accepted)`` 元组。
        """
        from openly.ui.framework import input_dialog_ui

        dialog = InputDialog(parent, input_dialog_ui.Ui_InputDialog)
        dialog.setup_password_ui(title, label, text)
        result = dialog.exec()
        return dialog.input_text, result == QDialog.DialogCode.Accepted

    @staticmethod
    def get_double(
        parent, title: str, label: str, value: float = 0.0,
        decimals: int = 2, min_val: float | None = None,
        max_val: float | None = None, step: float = 1.0,
    ) -> tuple[float, bool]:
        """显示浮点数输入对话框。

        Returns:
            ``(double_value, accepted)`` 元组。
        """
        from openly.ui.framework import input_dialog_ui

        dialog = InputDialog(parent, input_dialog_ui.Ui_InputDialog)
        dialog.setup_double_ui(title, label, value, decimals, min_val, max_val, step)
        result = dialog.exec()
        return dialog.double_value(), result == QDialog.DialogCode.Accepted

    @staticmethod
    def get_int(
        parent, title: str, label: str, value: int = 0,
        min_val: int | None = None, max_val: int | None = None,
    ) -> tuple[int, bool]:
        """显示整数输入对话框。

        Returns:
            ``(int_value, accepted)`` 元组。
        """
        from openly.ui.framework import input_dialog_ui

        dialog = InputDialog(parent, input_dialog_ui.Ui_InputDialog)
        dialog.setup_int_ui(title, label, value, min_val, max_val)
        result = dialog.exec()
        return dialog.int_value(), result == QDialog.DialogCode.Accepted

    @staticmethod
    def get_item(
        parent, title: str, label: str,
        items: list[str], current: int = 0, editable: bool = False,
    ) -> tuple[str, bool]:
        """显示下拉选择对话框。

        Returns:
            ``(selected_text, accepted)`` 元组。
        """
        from openly.ui.framework import input_dialog_ui

        dialog = InputDialog(parent, input_dialog_ui.Ui_InputDialog)
        dialog.setup_item_ui(title, label, items, current, editable)
        result = dialog.exec()
        return dialog.input_text, result == QDialog.DialogCode.Accepted

    @staticmethod
    def get_multiline_text(
        parent, title: str, label: str, text: str = "",
    ) -> tuple[str, bool]:
        """显示多行文本输入对话框。

        Returns:
            ``(multiline_text, accepted)`` 元组。
        """
        from openly.ui.framework import input_dialog_ui

        dialog = InputDialog(parent, input_dialog_ui.Ui_InputDialog)
        dialog.setup_multiline_ui(title, label, text)
        result = dialog.exec()
        return dialog.input_text, result == QDialog.DialogCode.Accepted


class WaitDialog(FramelessDialog):
    """置顶等待对话框，带进度条与「中止 / 撤销」两个按钮。

    用于耗时操作期间提示进度并屏蔽其他界面。
    使用 ``show()`` 而非 ``exec()``，避免嵌套事件循环阻塞异步任务。
    标题栏关闭与 Esc 无效，避免用户误触导致状态不明。

    两个按钮的语义不同：

    - **中止**（``abort_requested``）：停止后续处理，已完成的修改保留。
    - **撤销**（``cancel_requested``）：停止并撤回本次全部修改。

    操作完成后由调用方 ``finish()`` 关闭。
    """

    cancel_requested = Signal()
    abort_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        from openly.ui.framework.wait_dialog_ui import Ui_WaitDialog

        self._allow_close = False
        self.ui = Ui_WaitDialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.ui.Close_pb.hide()
        self.ui.cancel_pb.clicked.connect(self._on_cancel_clicked)
        self.ui.abort_pb.clicked.connect(self._on_abort_clicked)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setFixedSize(QSize(400, 210))

    def init_menu(self) -> None:
        """隐藏关闭按钮，禁止用户主动退出。"""
        super().init_menu()
        if self.ui:
            self.ui.Close_pb.hide()
            self.ui.Close_pb.setEnabled(False)

    def on_exit(self) -> None:
        """忽略标题栏关闭（等待窗不允许用户关闭）。"""
        if self._allow_close:
            super().on_exit()

    def set_message(self, message: str) -> None:
        """更新提示文本。"""
        if self.ui:
            self.ui.message_l.setText(message)

    def set_progress(self, done: int, total: int, detail: str = "") -> None:
        """更新进度条。

        Args:
            done: 已完成数量。
            total: 总数量；<= 0 时切换为不确定进度（忙碌指示）。
            detail: 进度条下方的补充说明，如 ``"128 / 4500"``。
        """
        if not self.ui:
            return
        bar = self.ui.progress_pb
        if total <= 0:
            # 未知总量：用 0-max 区间表达“进行中”
            bar.setRange(0, 0)
            self.ui.progress_detail_l.setText(detail)
            return
        if bar.maximum() == 0:
            bar.setRange(0, 100)
        value = max(0, min(100, int(done * 100 / total)))
        bar.setValue(value)
        self.ui.progress_detail_l.setText(
            detail or f"{done} / {total}（{value}%）"
        )

    def set_buttons_enabled(self, enabled: bool) -> None:
        """启用或禁用两个操作按钮。"""
        if self.ui:
            self.ui.cancel_pb.setEnabled(enabled)
            self.ui.abort_pb.setEnabled(enabled)

    def set_simple_mode(self, simple: bool) -> None:
        """切换为「纯文本提示」模式。

        simple 模式下只保留一行提示文字：隐藏标题栏（Logo + 标题 + 关闭
        按钮）、进度条与两个操作按钮，窗口紧凑。标题栏隐藏后外边框叠层
        自然不可见，无需单独处理。用于准备/查询这类短暂且不可中断的阶段。

        Args:
            simple: True 表示纯文本提示；False 恢复完整模式。
        """
        if not self.ui:
            return
        if simple:
            self.ui.Dialog_head_f.setVisible(False)
            self.ui.progress_pb.setVisible(False)
            self.ui.progress_detail_l.setVisible(False)
            self.ui.abort_pb.setVisible(False)
            self.ui.cancel_pb.setVisible(False)
            # 只约束宽度，高度交给布局决定（固定高度会被布局的最小高度顶掉）
            self.setMinimumHeight(0)
            self.setMaximumHeight(16777215)
            self.setFixedWidth(300)
            self.adjustSize()
        else:
            self.ui.Dialog_head_f.setVisible(True)
            self.ui.progress_pb.setVisible(True)
            self.ui.progress_detail_l.setVisible(True)
            self.ui.abort_pb.setVisible(True)
            self.ui.cancel_pb.setVisible(True)
            self.setFixedSize(QSize(400, 210))

    def set_cancel_enabled(self, enabled: bool) -> None:
        """兼容旧接口：仅切换「撤销」按钮。"""
        if self.ui:
            self.ui.cancel_pb.setEnabled(enabled)

    def _on_cancel_clicked(self) -> None:
        """撤销按钮 → 仅发射信号，不关闭窗口。"""
        self.set_buttons_enabled(False)
        self.cancel_requested.emit()

    def _on_abort_clicked(self) -> None:
        """中止按钮 → 仅发射信号，不关闭窗口。"""
        self.set_buttons_enabled(False)
        self.abort_requested.emit()

    def finish(self) -> None:
        """允许关闭并关闭窗口。"""
        self._allow_close = True
        self.close()
        self.deleteLater()

    def reject(self) -> None:
        """忽略 Esc 触发的 reject，除非已允许关闭。"""
        if self._allow_close:
            super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        """拦截关闭事件，操作未完成时禁止关闭。"""
        if self._allow_close:
            super().closeEvent(event)
            return
        event.ignore()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """忽略 Esc，避免用户中断等待。"""
        if event.key() == Qt.Key.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

    @staticmethod
    def start(parent: QWidget | None, title: str, message: str) -> WaitDialog:
        """创建、显示置顶等待窗，并立即刷新界面。

        Args:
            parent: 父窗口（建议传入当前活动窗口）。
            title: 标题栏文本。
            message: 操作提示文本。

        Returns:
            已显示的 ``WaitDialog`` 实例。
        """
        dialog = WaitDialog(parent)
        dialog.set_title(title)
        dialog.setWindowTitle(title)
        dialog.set_message(message)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        QApplication.processEvents()
        return dialog
