from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Frameless.dialog import FramelessDialog
from APP.Design import input_dialog_ui


class InputDialog(FramelessDialog):
    """
    无边框输入对话框类，类似于QInputDialog
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = input_dialog_ui.Ui_InputDialog()
        self.ui.setupUi(self)
        self.init_ui()
        self._input_type = "text"  # text, double, int, item, multiline

    def init_ui(self):
        """
        初始化UI界面
        """
        self.init_window()
        self.init_menu()
        # 设置水平布局的stretch
        self.ui.horizontalLayout_2.setStretch(0, 0)  # label占用实际宽度
        self.ui.horizontalLayout_2.setStretch(1, 1)  # 输入控件占据剩余空间
        self.ui.horizontalLayout_2.setStretch(2, 1)
        self.ui.horizontalLayout_2.setStretch(3, 1)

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

    def setup_ui(self, title="", label="", text="", echo_mode=QLineEdit.Normal):
        """
        设置输入对话框的UI界面
        
        Args:
            title (str): 对话框标题
            label (str): 输入标签文本
            text (str): 默认输入文本
            echo_mode (QLineEdit.EchoMode): 文本显示模式
        """
        # 设置窗口属性
        self.setWindowTitle(title)
        
        # 设置标题
        self.ui.Dialog_title_l.setText(title)
        
        # 设置标签
        self.ui.input_label.setText(label)
        
        # 设置默认文本
        self.ui.input_le.setText(text)
        
        # 设置文本显示模式
        self.ui.input_le.setEchoMode(echo_mode)
        
        # 设置窗口最小尺寸
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)

    def setup_double_ui(self, title="", label="", value=0, decimals=2, min_value=-2147483647, max_value=2147483647, step=1.0):
        """
        设置双精度浮点数输入对话框的UI界面
        
        Args:
            title (str): 对话框标题
            label (str): 输入标签文本
            value (float): 默认值
            decimals (int): 小数位数
            min_value (float): 最小值
            max_value (float): 最大值
            step (float): 步长
        """
        # 设置窗口属性
        self.setWindowTitle(title)
        
        # 设置标题
        self.ui.Dialog_title_l.setText(title)
        
        # 设置标签
        self.ui.input_label.setText(label)
        
        # 设置默认值
        self.ui.input_le.setText(str(round(value, decimals)))
        
        # 设置验证器
        validator = QDoubleValidator(min_value, max_value, decimals)
        self.ui.input_le.setValidator(validator)
        
        # 设置窗口最小尺寸
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)
        
        self._input_type = "double"

    def setup_int_ui(self, title="", label="", value=0, min_value=-2147483647, max_value=2147483647, step=1):
        """
        设置整数输入对话框的UI界面
        
        Args:
            title (str): 对话框标题
            label (str): 输入标签文本
            value (int): 默认值
            min_value (int): 最小值
            max_value (int): 最大值
            step (int): 步长
        """
        # 设置窗口属性
        self.setWindowTitle(title)
        
        # 设置标题
        self.ui.Dialog_title_l.setText(title)
        
        # 设置标签
        self.ui.input_label.setText(label)
        
        # 设置默认值
        self.ui.input_le.setText(str(value))
        
        # 设置验证器
        validator = QIntValidator(min_value, max_value)
        self.ui.input_le.setValidator(validator)
        
        # 设置窗口最小尺寸
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)
        
        self._input_type = "int"

    def setup_item_ui(self, title="", label="", items=[], current=0, editable=True):
        """
        设置项目选择对话框的UI界面
        
        Args:
            title (str): 对话框标题
            label (str): 输入标签文本
            items (list): 项目列表
            current (int): 当前选中项索引
            editable (bool): 是否可编辑
        """
        # 设置窗口属性
        self.setWindowTitle(title)
        
        # 设置标题
        self.ui.Dialog_title_l.setText(title)
        
        # 设置标签
        self.ui.input_label.setText(label)
        
        # 移除现有的LineEdit控件
        self.ui.horizontalLayout_2.removeWidget(self.ui.input_le)
        self.ui.input_le.setParent(None)
        self.ui.input_le.deleteLater()
        
        # 添加ComboBox控件
        self.ui.input_cbb = QComboBox()
        self.ui.input_cbb.addItems(items)
        self.ui.input_cbb.setEditable(editable)
        if current < len(items):
            self.ui.input_cbb.setCurrentIndex(current)
        
        self.ui.horizontalLayout_2.addWidget(self.ui.input_cbb)
        # 重新设置stretch
        self.ui.horizontalLayout_2.setStretch(0, 0)
        self.ui.horizontalLayout_2.setStretch(1, 1)
        self.ui.horizontalLayout_2.setStretch(2, 1)
        self.ui.horizontalLayout_2.setStretch(3, 1)
        
        # 设置窗口最小尺寸
        self.setMinimumWidth(300)
        self.setMinimumHeight(150)
        
        self._input_type = "item"

    def setup_multiline_ui(self, title="", label="", text=""):
        """
        设置多行文本输入对话框的UI界面
        
        Args:
            title (str): 对话框标题
            label (str): 输入标签文本
            text (str): 默认文本
        """
        # 设置窗口属性
        self.setWindowTitle(title)
        
        # 设置标题
        self.ui.Dialog_title_l.setText(title)
        
        # 设置标签
        self.ui.input_label.setText(label)
        
        # 移除现有的LineEdit控件
        self.ui.horizontalLayout_2.removeWidget(self.ui.input_le)
        self.ui.input_le.setParent(None)
        self.ui.input_le.deleteLater()
        
        # 添加TextEdit控件
        self.ui.input_te = QTextEdit()
        self.ui.input_te.setText(text)
        self.ui.input_te.setMinimumHeight(100)
        
        self.ui.horizontalLayout_2.addWidget(self.ui.input_te)
        # 重新设置stretch
        self.ui.horizontalLayout_2.setStretch(0, 0)
        self.ui.horizontalLayout_2.setStretch(1, 1)
        self.ui.horizontalLayout_2.setStretch(2, 1)
        self.ui.horizontalLayout_2.setStretch(3, 1)
        
        # 设置窗口最小尺寸
        self.setMinimumWidth(300)
        self.setMinimumHeight(200)
        
        self._input_type = "multiline"

    def text_value(self):
        """
        获取输入框的文本值
        
        Returns:
            str: 输入框中的文本
        """
        if self._input_type == "item":
            return self.ui.input_cbb.currentText()
        elif self._input_type == "multiline":
            return self.ui.input_te.toPlainText()
        else:
            return self.ui.input_le.text()

    def double_value(self):
        """
        获取输入的双精度浮点数值
        
        Returns:
            float: 输入的双精度浮点数
        """
        try:
            return float(self.ui.input_le.text())
        except ValueError:
            return 0.0

    def int_value(self):
        """
        获取输入的整数值
        
        Returns:
            int: 输入的整数
        """
        try:
            return int(self.ui.input_le.text())
        except ValueError:
            return 0

    def item_value(self):
        """
        获取选中的项目文本
        
        Returns:
            str: 选中的项目文本
        """
        return self.ui.input_cbb.currentText()

    def item_index(self):
        """
        获取选中的项目索引
        
        Returns:
            int: 选中的项目索引
        """
        return self.ui.input_cbb.currentIndex()

    def set_text_value(self, text):
        """
        设置输入框的文本值
        
        Args:
            text (str): 要设置的文本
        """
        if self._input_type == "multiline":
            self.ui.input_te.setText(text)
        elif self._input_type == "item":
            index = self.ui.input_cbb.findText(text)
            if index != -1:
                self.ui.input_cbb.setCurrentIndex(index)
        else:
            self.ui.input_le.setText(text)

    @staticmethod
    def get_text(parent, title, label, text="", echo_mode=QLineEdit.Normal):
        """
        显示输入对话框并获取用户输入的文本
        
        Args:
            parent: 父窗口
            title (str): 对话框标题
            label (str): 输入标签文本
            text (str): 默认输入文本
            echo_mode (QLineEdit.EchoMode): 文本显示模式
            
        Returns:
            tuple: (输入的文本, 点击OK按钮返回True，否则返回False)
        """
        dialog = InputDialog(parent)
        dialog.setup_ui(title, label, text, echo_mode)
        
        result = dialog.exec()
        text_value = dialog.text_value()
        
        return (text_value, result == QDialog.Accepted)

    @staticmethod
    def get_password(parent, title, label, text=""):
        """
        显示密码输入对话框并获取用户输入的密码
        
        Args:
            parent: 父窗口
            title (str): 对话框标题
            label (str): 输入标签文本
            text (str): 默认输入文本
            
        Returns:
            tuple: (输入的密码, 点击OK按钮返回True，否则返回False)
        """
        return InputDialog.get_text(parent, title, label, text, QLineEdit.Password)

    @staticmethod
    def get_double(parent, title, label, value=0, decimals=2, min_value=-2147483647, max_value=2147483647, step=1.0):
        """
        显示双精度浮点数输入对话框并获取用户输入的数值
        
        Args:
            parent: 父窗口
            title (str): 对话框标题
            label (str): 输入标签文本
            value (float): 默认值
            decimals (int): 小数位数
            min_value (float): 最小值
            max_value (float): 最大值
            step (float): 步长
            
        Returns:
            tuple: (输入的数值, 点击OK按钮返回True，否则返回False)
        """
        dialog = InputDialog(parent)
        dialog.setup_double_ui(title, label, value, decimals, min_value, max_value, step)
        
        result = dialog.exec()
        double_value = dialog.double_value()
        
        return (double_value, result == QDialog.Accepted)

    @staticmethod
    def get_int(parent, title, label, value=0, min_value=-2147483647, max_value=2147483647, step=1):
        """
        显示整数输入对话框并获取用户输入的数值
        
        Args:
            parent: 父窗口
            title (str): 对话框标题
            label (str): 输入标签文本
            value (int): 默认值
            min_value (int): 最小值
            max_value (int): 最大值
            step (int): 步长
            
        Returns:
            tuple: (输入的数值, 点击OK按钮返回True，否则返回False)
        """
        dialog = InputDialog(parent)
        dialog.setup_int_ui(title, label, value, min_value, max_value, step)
        
        result = dialog.exec()
        int_value = dialog.int_value()
        
        return (int_value, result == QDialog.Accepted)

    @staticmethod
    def get_item(parent, title, label, items, current=0, editable=True):
        """
        显示项目选择对话框并获取用户选择的项目
        
        Args:
            parent: 父窗口
            title (str): 对话框标题
            label (str): 输入标签文本
            items (list): 项目列表
            current (int): 当前选中项索引
            editable (bool): 是否可编辑
            
        Returns:
            tuple: (选中的项目文本, 点击OK按钮返回True，否则返回False)
        """
        dialog = InputDialog(parent)
        dialog.setup_item_ui(title, label, items, current, editable)
        
        result = dialog.exec()
        item_value = dialog.item_value()
        item_index = dialog.item_index()
        
        return (item_value, result == QDialog.Accepted)

    @staticmethod
    def get_multiline_text(parent, title, label, text=""):
        """
        显示多行文本输入对话框并获取用户输入的文本
        
        Args:
            parent: 父窗口
            title (str): 对话框标题
            label (str): 输入标签文本
            text (str): 默认文本
            
        Returns:
            tuple: (输入的文本, 点击OK按钮返回True，否则返回False)
        """
        dialog = InputDialog(parent)
        dialog.setup_multiline_ui(title, label, text)
        
        result = dialog.exec()
        text_value = dialog.text_value()
        
        return (text_value, result == QDialog.Accepted)