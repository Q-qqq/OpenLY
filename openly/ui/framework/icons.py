"""图标工具模块 —— 基于 qtawesome 的图标提供者。"""

from __future__ import annotations

import qtawesome as qta
from PySide6.QtCore import QSize
from PySide6.QtGui import QPixmap


class LogoIcon:
    """应用 Logo 图标。"""

    @staticmethod
    def get_icon():
        return qta.icon("mdi.widgets")

    @staticmethod
    def get_pixmap(size: QSize = QSize(24, 24)) -> QPixmap:
        return LogoIcon.get_icon().pixmap(size)

    @staticmethod
    def get_logo(size: QSize) -> QPixmap:
        return qta.icon("mdi.widgets").pixmap(size)


class MenuIcon:
    """菜单和工具栏图标集。"""

    @staticmethod
    def get_close():
        return qta.icon("mdi.close")

    @staticmethod
    def get_min():
        return qta.icon("mdi.minus")

    @staticmethod
    def get_max():
        return qta.icon("mdi.window-maximize")

    @staticmethod
    def get_restore():
        return qta.icon("mdi.window-restore")

    @staticmethod
    def get_more():
        return qta.icon("ri.more-2-fill")

    @staticmethod
    def get_theme():
        return qta.icon("msc.symbol-color")

    @staticmethod
    def get_language():
        return qta.icon("ri.global-line")

    @staticmethod
    def get_chinese():
        return qta.icon("ri.emphasis-cn")

    @staticmethod
    def get_english():
        return qta.icon("ri.emphasis")

    @staticmethod
    def get_feedback():
        return qta.icon("ri.feedback-line")

    @staticmethod
    def get_about():
        return qta.icon("mdi6.information-outline")

    @staticmethod
    def get_pdf2word():
        return qta.icon("ri.file-word-fill", color="#3949ab")

    @staticmethod
    def get_word2pdf():
        return qta.icon("ri.file-word-2-fill", color="#3949ab")

    @staticmethod
    def get_excel2pdf():
        return qta.icon("ri.file-excel-2-fill", color="#3949ab")

    @staticmethod
    def get_ppt2pdf():
        return qta.icon("ri.file-ppt-2-fill", color="#3949ab")

    @staticmethod
    def get_pdf_split():
        return qta.icon("mdi.call-split", color="#3949ab")

    @staticmethod
    def get_pdf_merge():
        return qta.icon("mdi.call-merge", color="#3949ab")


class LabelIcon:
    """文件标签图标集。"""

    @staticmethod
    def get_pdf(size: QSize) -> QPixmap:
        return qta.icon("mdi.file-pdf").pixmap(size)

    @staticmethod
    def get_word(size: QSize) -> QPixmap:
        return qta.icon("mdi.file-word").pixmap(size)

    @staticmethod
    def get_excel(size: QSize) -> QPixmap:
        return qta.icon("mdi.file-excel").pixmap(size)

    @staticmethod
    def get_ppt(size: QSize) -> QPixmap:
        return qta.icon("mdi.file-powerpoint").pixmap(size)

    @staticmethod
    def get_file(size: QSize) -> QPixmap:
        return qta.icon("mdi.file").pixmap(size)

    @staticmethod
    def get_folder(size: QSize) -> QPixmap:
        return qta.icon("mdi.folder-open-outline").pixmap(size)

    @staticmethod
    def get_close(size: QSize) -> QPixmap:
        return qta.icon("mdi.close").pixmap(size)

    @staticmethod
    def get_add(size: QSize) -> QPixmap:
        return qta.icon("ri.add-fill").pixmap(size)
