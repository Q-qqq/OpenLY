"""运行日志 View —— 训练/验证/预测日志的显示面板。

从 ``APP/Ops/run.py`` (TextEditTable + RunMes) 迁移。

MVVM 原则：View 自建控件树，监听 ultralytics LOGGER 信号桥接到 Qt 显示。
"""

from __future__ import annotations

import math
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFont, QColor, QTextCharFormat, QTextTableFormat, QTextFrameFormat, QTextCursor
from PySide6.QtWidgets import QWidget, QVBoxLayout, QTextEdit


class _TextEditTable:
    """QTextEdit 内嵌表格的辅助类。

    管理 QTextTable 的创建、行追加和行更新。
    """

    def __init__(self, text_edit: QTextEdit) -> None:
        self.text_edit = text_edit
        self.table = None

    def create_table(self, headers: list[str]) -> None:
        """创建带表头的表格。"""
        table_format = QTextTableFormat()
        table_format.setBorder(1)
        table_format.setBorderStyle(QTextFrameFormat.BorderStyle_Solid)
        table_format.setCellPadding(4)
        table_format.setCellSpacing(0)
        table_format.setAlignment(Qt.AlignLeft)

        cursor = self.text_edit.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.table = cursor.insertTable(1, len(headers), table_format)

        header_fmt = QTextCharFormat()
        header_fmt.setFontWeight(QFont.Weight.Bold)
        header_fmt.setFontPointSize(10)

        for i, header in enumerate(headers):
            cell = self.table.cellAt(0, i)
            cell_cursor = cell.firstCursorPosition()
            cell_cursor.insertText(header, header_fmt)

    def add_row(self, row_data: list[str] | None = None) -> None:
        """追加一行。"""
        if self.table is None:
            return
        self.table.appendRows(1)
        if row_data:
            self._fill_row(self.table.rows() - 1, row_data)

    def change_row(self, row: int, row_data: list[str]) -> None:
        """修改指定行内容。row < 0 表示倒数第几行。"""
        if self.table is None:
            return
        row = self.table.rows() + row if row < 0 else row
        if row >= 0:
            self._fill_row(row, row_data)

    def _fill_row(self, row: int, row_data: list[str]) -> None:
        cols = min(len(row_data), self.table.columns())
        for i in range(cols):
            cell = self.table.cellAt(row, i)
            cursor = cell.firstCursorPosition()
            cursor.movePosition(QTextCursor.StartOfBlock)
            cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            cursor.insertText(row_data[i])


class RunView(QObject):
    """运行日志视图 —— 自包含控件树。

    直接监听 ultralytics LOGGER 信号，格式化后显示在 QTextEdit 中。
    通过 ``.widget`` 暴露根控件供 shell 嵌入。
    """

    progress_updated = Signal(int, str)  # value, format_text

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

        # ── 自有控件树 ──
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self._text_edit = QTextEdit()
        self._text_edit.setReadOnly(True)
        layout.addWidget(self._text_edit)

        self._table = _TextEditTable(self._text_edit)

        # ── 状态 ──
        self._is_training = False
        self._start_epoch = -1
        self._end_epoch = -1
        self._current_epoch = -1
        self._epoch_start_time: float = 0.0
        self._epoch_time: float = 0.0
        self._left_time: str = "-:-:-"
        self._train_batches = 0
        self._val_batches = 0

        self._connect_logger()

    @property
    def widget(self) -> QWidget:
        """返回根控件，供 shell 嵌入主窗口布局。"""
        return self._widget

    # ── LOGGER 信号连接 ──

    def _connect_logger(self) -> None:
        """桥接 ultralytics LOGGER 信号到本 View。"""
        from ultralytics_old.utils import LOGGER

        if hasattr(LOGGER, 'Start_Train_Signal'):
            LOGGER.Start_Train_Signal.connect(self._on_train_start)
        if hasattr(LOGGER, 'Train_Batch_Signal'):
            LOGGER.Train_Batch_Signal.connect(self._on_train_batch)
        if hasattr(LOGGER, 'Train_Epoch_Signal'):
            LOGGER.Train_Epoch_Signal.connect(self._on_train_epoch)
        if hasattr(LOGGER, 'Train_Finish_Signal'):
            LOGGER.Train_Finish_Signal.connect(self._on_train_finish)
        if hasattr(LOGGER, 'Start_Val_Signal'):
            LOGGER.Start_Val_Signal.connect(self._on_val_start)
        if hasattr(LOGGER, 'Val_Batch_Signal'):
            LOGGER.Val_Batch_Signal.connect(self._on_val_batch)
        if hasattr(LOGGER, 'Val_Finish_Signal'):
            LOGGER.Val_Finish_Signal.connect(self._on_val_finish)
        if hasattr(LOGGER, 'Show_Mes_Signal'):
            LOGGER.Show_Mes_Signal.connect(self._on_show_message)
        if hasattr(LOGGER, 'Error_Signal'):
            LOGGER.Error_Signal.connect(self._on_error)

    # ── 消息格式化 ──

    @staticmethod
    def _clean_color(msg: str) -> str:
        """去除 ANSI 转义序列。"""
        if "\033[0m" in msg:
            msg = msg.replace("\033[0m", "")
            msg = msg.split("\033")[-1]
            msg = msg.split("m", 1)[-1]
        return msg

    def _append_text(
        self, text: str, font_size: int = 11,
        color: QColor | None = None, bold: bool = False,
    ) -> None:
        """向日志窗口追加带格式文本。"""
        if not text:
            return
        if self._text_edit.document().lineCount() > 1000:
            self._text_edit.setPlainText("")

        cursor = self._text_edit.textCursor()
        cursor.movePosition(QTextCursor.End)

        fmt = QTextCharFormat()
        fmt.setFont(QFont("Consolas", font_size))
        if color:
            fmt.setForeground(color)
        if bold:
            fmt.setFontWeight(QFont.Weight.Bold)

        prefix = "\n" if self._text_edit.toPlainText() != "" else ""
        cursor.insertText(prefix + text, fmt)
        self._text_edit.setTextCursor(cursor)
        self._text_edit.ensureCursorVisible()

    def _append_info(self, msg: str) -> None:
        self._append_text(msg, 11)

    def _append_warning(self, msg: str) -> None:
        self._append_text(msg, 13, QColor(255, 165, 0))

    def _append_error(self, msg: str) -> None:
        self._append_text(msg, 15, QColor(Qt.GlobalColor.red), True)

    # ── LOGGER 槽 ──

    def _on_show_message(self, level: str, msg: str) -> None:
        msg = self._clean_color(msg)
        if level == "info":
            self._append_info(msg)
        elif level == "warning":
            self._append_warning(msg)
        else:
            self._append_error(msg)

    def _on_train_start(self, msg: str, start_epoch: int, end_epoch: int, batch_num: int) -> None:
        self._start_epoch = start_epoch
        self._end_epoch = end_epoch
        self._current_epoch = start_epoch
        self._is_training = True
        self._train_batches = batch_num
        self._epoch_start_time = time.time()
        self._append_info(msg)
        self.progress_updated.emit(start_epoch, f"训练：{msg}   剩余时间：{self._left_time}   %p%")

    def _on_train_batch(self, batch_i: int, batch_msg: str) -> None:
        if batch_i == self._train_batches:
            self._append_info(batch_msg)
        self.progress_updated.emit(0, f"训练：{batch_msg}   剩余时间：{self._left_time}   %p%")

    def _on_train_epoch(self, epoch_i: int, epoch_msg: str) -> None:
        self._current_epoch = epoch_i
        t = time.time()
        self._epoch_time = t - self._epoch_start_time
        self._epoch_start_time = t
        left_epochs = self._end_epoch - self._current_epoch
        total = left_epochs * self._epoch_time
        h = math.floor(total / 3600)
        m = math.floor((total - h * 3600) / 60)
        s = math.floor(total - h * 3600 - m * 60)
        self._left_time = f"{h}:{m}:{s}"
        self._append_info(epoch_msg)
        self.progress_updated.emit(epoch_i, f"训练：{epoch_msg}   剩余时间：{self._left_time}   %p%")

    def _on_train_finish(self, msg: str) -> None:
        self._is_training = False
        self.progress_updated.emit(self._end_epoch, f"训练：{msg}   剩余时间：{self._left_time}   %p%")

    def _on_val_start(self, msg: str, batch_num: int) -> None:
        self._val_batches = batch_num
        self._append_info(msg)

    def _on_val_batch(self, batch_i: int, batch_msg: str) -> None:
        suffix = f"     剩余时间：{self._left_time}" if self._is_training else ""
        self.progress_updated.emit(0, f"验证：{batch_i}/{self._val_batches}  {batch_msg}{suffix}   %p%")

    def _on_val_finish(self, msg: str) -> None:
        suffix = f"     剩余时间：{self._left_time}" if self._is_training else ""
        self.progress_updated.emit(0, f"验证：{msg}{suffix}   %p%")

    def _on_error(self, msg: str) -> None:
        self._append_error(msg)

    # ── 公共方法 ──

    def clear(self) -> None:
        """清空日志。"""
        self._text_edit.setPlainText("")

    def create_metrics_table(self, headers: list[str]) -> None:
        """创建指标表格。"""
        self._table.create_table(headers)

    def add_metrics_row(self, row_data: list[str]) -> None:
        """追加指标行。"""
        self._table.add_row(row_data)

    def update_metrics_row(self, row: int, row_data: list[str]) -> None:
        """更新指标行。"""
        self._table.change_row(row, row_data)
