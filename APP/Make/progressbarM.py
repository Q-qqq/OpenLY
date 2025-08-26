from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from ultralytics.utils import PROGRESS_BAR
from APP.Design import progressbarQT_ui
from APP.Frameless import FramelessDialog

class ProgressBar(FramelessDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = UI_ProgressBar(self)
        self.init_ui()
        self.eventConnect()
    
    def eventConnect(self):
        """信号槽连接"""
        PROGRESS_BAR.Start_Signal.connect(self.start)
        PROGRESS_BAR.Set_Value_Signal.connect(self.ui.setValue)
        PROGRESS_BAR.Reset_Signal.connect(self.ui.reset)
        PROGRESS_BAR.Close_Signal.connect(self.close)
    
    def close(self):
        """关闭进度条"""
        if self.ui.close():
            super().close()
        else:
            return False
    
    def start(self, title, head_txt, range):
        """显示进度条"""
        if self.ui.start(title, head_txt, range):
            # 设置窗口置顶
            self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
            self.setModal(True)
            self.show()


class UI_ProgressBar(QObject, progressbarQT_ui.Ui_Dialog):
    """
        进度条类
    Attributes:
        is_show(bool):  是否正在显示进度条
        stop(bool):  进度条是否停止
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(parent)
        self.stop = False
    def reset(self):
        """重置进度条"""
        self.ProgressBar.reset()

    def setValue(self, value, text):
        """
        设置进度条的值
        Args:
            value(int):  进度条的值
            text(str):  显示的文本
        """
        self.ProgressBar.setValue(value)
        if text != "":
            self.Show_mes_te.append(text)
        QApplication.processEvents()

    def start(self, title, head_txt, range):
        """开始进度条
        Args:
            range(list):  进度条的范围
            title(str):  进度条的标题
            head_txt(str):  进度条的头部文本
        """
        self.Dialog_title_l.setText(title)
        self.Show_mes_te.setPlainText("")
        self.Show_mes_te.append(head_txt)
        self.ProgressBar.setRange(range[0], range[1])
        self.ProgressBar.setValue(range[0])
        self.ProgressBar.setFormat(f"%v/{range[1]}")
        if range[1]- range[0] > 100 or range[0] == range[1]:
            return True
        return False

    def close(self):
        """关闭进度条"""
        if self.ProgressBar.value() != self.ProgressBar.maximum():
            if PROGRESS_BAR.permit_stop and not PROGRESS_BAR.isStop():  #允许停止且不在停止状态
                req = QMessageBox.information(self, "提示", "是否中断加载", QMessageBox.Yes | QMessageBox.No)
                if req == QMessageBox.Yes:
                    PROGRESS_BAR.stop()
                    return True
                else:
                    return False
            else:
                return False
        else:
            PROGRESS_BAR.stop()
            return True