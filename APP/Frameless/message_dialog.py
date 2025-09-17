from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Frameless.dialog import FramelessDialog
from APP.Design import message_dialog_ui


class MessageDialog(FramelessDialog):
    """
    无边框消息弹窗类，类似于QMessageBox
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = message_dialog_ui.Ui_MessageDialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.clicked_button = None

    def init_ui(self):
        """
        初始化UI界面
        """
        self.init_window()
        self.init_menu()

    def init_window(self):
        """
        初始化窗口属性
        """
        super().init_window()
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setModal(True)

    def init_menu(self):
        """
        初始化菜单
        """
        super().init_menu()
        self.ui.Dialog_close_pb.clicked.connect(self.reject)

    def setup_ui(self, title="", message="", icon=None, buttons=QDialogButtonBox.Ok):
        """
        设置消息弹窗的UI界面
        
        Args:
            title (str): 弹窗标题
            message (str): 消息内容
            icon (QMessageBox.Icon): 图标类型
            buttons (QDialogButtonBox.StandardButtons): 按钮类型
        """
        # 设置窗口属性
        self.setWindowTitle(title)
        
        # 设置标题
        self.ui.Dialog_title_l.setText(title)
        
        # 设置消息
        self.ui.message_l.setText(message)
        
        # 设置图标
        self._set_icon(icon)
        
        # 设置按钮
        self.ui.buttonBox.setStandardButtons(buttons)
        self.ui.buttonBox.clicked.connect(self.on_button_clicked)
        
        # 设置窗口最小尺寸
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)

    def on_button_clicked(self, button):
        """
        当按钮被点击时的处理函数
        
        Args:
            button (QAbstractButton): 被点击的按钮
        """
        self.clicked_button = self.ui.buttonBox.standardButton(button)
        self.accept()

    def _set_icon(self, icon):
        """
        设置图标
        
        Args:
            icon (QMessageBox.Icon): 图标类型
        """
        if icon == QMessageBox.Information:
            # 信息图标 (使用标准信息图标)
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setPen(QPen(Qt.blue, 2))
            painter.setBrush(QBrush(Qt.blue))
            painter.drawEllipse(2, 2, 28, 28)
            painter.setPen(Qt.white)
            painter.setFont(QFont("Arial", 20))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, "i")
            painter.end()
            self.ui.icon_l.setPixmap(pixmap)
        elif icon == QMessageBox.Warning:
            # 警告图标 (使用标准警告图标)
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setPen(QPen(Qt.yellow, 2))
            painter.setBrush(QBrush(Qt.yellow))
            points = [QPoint(16, 2), QPoint(2, 30), QPoint(30, 30)]
            triangle = QPolygon(points)
            painter.drawPolygon(triangle)
            painter.setPen(QPen(Qt.black, 2))
            painter.setFont(QFont("Arial", 18))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, "!")
            painter.end()
            self.ui.icon_l.setPixmap(pixmap)
        elif icon == QMessageBox.Critical:
            # 错误图标 (使用标准错误图标)
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setPen(QPen(Qt.red, 2))
            painter.setBrush(QBrush(Qt.red))
            painter.drawEllipse(2, 2, 28, 28)
            painter.setPen(Qt.white)
            painter.setFont(QFont("Arial", 20))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, "X")
            painter.end()
            self.ui.icon_l.setPixmap(pixmap)
        elif icon == QMessageBox.Question:
            # 问题图标 (使用标准问题图标)
            pixmap = QPixmap(32, 32)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setPen(QPen(Qt.green, 2))
            painter.setBrush(QBrush(Qt.green))
            painter.drawEllipse(2, 2, 28, 28)
            painter.setPen(Qt.white)
            painter.setFont(QFont("Arial", 20))
            painter.drawText(pixmap.rect(), Qt.AlignCenter, "?")
            painter.end()
            self.ui.icon_l.setPixmap(pixmap)
        else:
            # 无图标
            self.ui.icon_l.hide()

    def set_title(self, title):
        """
        设置标题
        
        Args:
            title (str): 标题文本
        """
        self.ui.Dialog_title_l.setText(title)
        self.setWindowTitle(title)

    def set_message(self, message):
        """
        设置消息内容
        
        Args:
            message (str): 消息文本
        """
        self.ui.message_l.setText(message)

    def set_icon(self, icon):
        """
        设置图标
        
        Args:
            icon (QMessageBox.Icon): 图标类型
        """
        self._set_icon(icon)
        if icon is not None:
            self.ui.icon_l.show()
        else:
            self.ui.icon_l.hide()

    @staticmethod
    def information(parent, title, message, buttons=QDialogButtonBox.Ok):
        """
        显示信息消息框
        
        Args:
            parent: 父窗口
            title (str): 标题
            message (str): 消息内容
            buttons: 按钮类型
            
        Returns:
            QDialogButtonBox.StandardButton: 点击的按钮
        """
        dialog = MessageDialog(parent)
        dialog.setup_ui(title, message, QMessageBox.Information, buttons)
        dialog.exec()
        return dialog.clicked_button

    @staticmethod
    def warning(parent, title, message, buttons=QDialogButtonBox.Ok):
        """
        显示警告消息框
        
        Args:
            parent: 父窗口
            title (str): 标题
            message (str): 消息内容
            buttons: 按钮类型
            
        Returns:
            QDialogButtonBox.StandardButton: 点击的按钮
        """
        dialog = MessageDialog(parent)
        dialog.setup_ui(title, message, QMessageBox.Warning, buttons)
        dialog.exec()
        return dialog.clicked_button

    @staticmethod
    def critical(parent, title, message, buttons=QDialogButtonBox.Ok):
        """
        显示错误消息框
        
        Args:
            parent: 父窗口
            title (str): 标题
            message (str): 消息内容
            buttons: 按钮类型
            
        Returns:
            QDialogButtonBox.StandardButton: 点击的按钮
        """
        dialog = MessageDialog(parent)
        dialog.setup_ui(title, message, QMessageBox.Critical, buttons)
        dialog.exec()
        return dialog.clicked_button

    @staticmethod
    def question(parent, title, message, buttons=QDialogButtonBox.Yes | QDialogButtonBox.No):
        """
        显示问题消息框
        
        Args:
            parent: 父窗口
            title (str): 标题
            message (str): 消息内容
            buttons: 按钮类型
            
        Returns:
            QDialogButtonBox.StandardButton: 点击的按钮
        """
        dialog = MessageDialog(parent)
        dialog.setup_ui(title, message, QMessageBox.Question, buttons)
        dialog.exec()
        return dialog.clicked_button