from pathlib import Path
import math
import time
import threading

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Utils.plotting import PgPlotWidget
from ultralytics_old.utils import LOGGER

from APP.Utils import debounce, getExperimentPath
from APP  import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Data.datasets import Dataset
from APP.Ops import PlotMetrics

class TextEditTable:
    def __init__(self, text_edit: QTextEdit):
        self.text_edit = text_edit
        self.table = None

    def cretaTable(self, table_head):
        # 创建表格格式
        table_format = QTextTableFormat()
        table_format.setBorder(1)
        table_format.setBorderStyle(QTextFrameFormat.BorderStyle_Solid)
        table_format.setCellPadding(4)
        table_format.setCellSpacing(0)
        table_format.setAlignment(Qt.AlignLeft)
        
        # 在文档中插入表格
        cursor = self.text_edit.textCursor()
        cursor.movePosition(QTextCursor.End)
        
        # 根据表头内容创建表格
        self.table = cursor.insertTable(1, len(table_head), table_format)
        
        # 设置表头
        header_char_format = QTextCharFormat()
        header_char_format.setFontWeight(QFont.Weight.Bold)
        header_char_format.setFontPointSize(10)
        
        for i, header in enumerate(table_head):
            cell = self.table.cellAt(0, i)
            cell_cursor = cell.firstCursorPosition()
            cell_cursor.insertText(header, header_char_format)
    
    def addRow(self, row_data=None):
        self.table.appendRows(1)
        if row_data:
            row = self.table.rows() - 1
            
            # 填充数据
            cols = min(len(row_data), self.table.columns())
            for i in range(cols):
                cell = self.table.cellAt(row, i)
                cell_cursor = cell.firstCursorPosition()
                cell_cursor.insertText(row_data[i])
    
    def changeRow(self, row, row_data):
        # 指定行，小于0则倒数第几行
        row = self.table.rows() + row if row < 0 else row
        if row >= 0:  # 确保有行存在
            # 如果列数不匹配，只更新能匹配的列
            cols = min(len(row_data), self.table.columns())
            for i in range(cols):
                cell = self.table.cellAt(row, i)
                # 获取单元格的开始和结束光标位置
                cell_cursor = cell.firstCursorPosition()
                # 选择整个单元格的内容
                cell_cursor.movePosition(QTextCursor.StartOfBlock)
                cell_cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                # 删除选中的内容
                cell_cursor.removeSelectedText()
                # 插入新内容
                cell_cursor.insertText(row_data[i])
    


class RunMes(QObject):
    Update_Loss_Signal = Signal(int, dict)
    def __init__(self, 
                 parent,
                 tip_te: QTextEdit,
                 train_progressbar: QProgressBar,
                 plot_metrics: PlotMetrics,
                 dataset: Dataset,
                 ):
        """paren： trainM"""
        super().__init__(parent)
        self.tip_te = tip_te
        self.train_progressbar = train_progressbar
        self.plot_metrics = plot_metrics
        self.dataset = dataset
        self.start_epoch = -1
        self.end_epoch = -1
        self.current_epoch = -1
        self.epoch_time = 0
        self.epoch_start_time = 0
        self.left_time = "-:-:-"
        self.lock = threading.Lock()
        self.is_training = False
        self.train_batches = 0
        self.val_batches = 0
        self.eventConnect()

    def eventConnect(self):
        LOGGER.Start_Train_Signal.connect(self.startTrainSlot)
        LOGGER.Train_Batch_Signal.connect(self.trainBatchSlot)
        LOGGER.Train_Epoch_Signal.connect(self.trainEpochSlot)
        LOGGER.Train_Finish_Signal.connect(self.trainFinishSlot)
        LOGGER.Start_Val_Signal.connect(self.startValSlot)
        LOGGER.Val_Batch_Signal.connect(self.valBatchSlot)
        LOGGER.Val_Finish_Signal.connect(self.valFinishSlot)
        LOGGER.Show_Mes_Signal.connect(self.showMesSlot)
        LOGGER.Error_Signal.connect(self.errorShowSlot)
        LOGGER.interrupt_error_Signal.connect(self.interruptSlot)
        LOGGER.Metrics_Confusion_Signal.connect(self.plot_metrics.update_confusion)
        LOGGER.Metrics_Loss_Signal.connect(self.plot_metrics.update_loss)
        LOGGER.Metrics_PR_Signal.connect(self.plot_metrics.update_pr)
        LOGGER.Metrics_MAP_Signal.connect(self.plot_metrics.update_map)


    def clean033Color(self, msg):
        if "\033[0m" in msg: #end      \033[54m\033[1mmsg\0330m
            msg = msg.replace("\033[0m", "")  #\033[54m\033[1mmsg
            msg = msg.split("\033")[-1]      #[1mmsg
            msg = msg.split("m", 1)[-1]    #msg
        return msg
            

    def append_formatted_text(self, text_edit:QTextEdit, text, font_size, color=None, bold=False):
        # 获取当前光标并移动到文档末尾
        if not text:
            return
        if text_edit.document().lineCount() > 1000:
            text_edit.setPlainText("")
        cursor = text_edit.textCursor()
        cursor.movePosition(QTextCursor.End)
        
        # 创建格式并设置属性
        fmt = QTextCharFormat()
        fmt.setFont(QFont("Consolas", font_size))  # 字体大小
        if color:
            fmt.setForeground(color)
        if bold:
            fmt.setFontWeight(QFont.Weight.Bold)       # 粗体
        
        # 插入带格式的文本并换行
        cursor.insertText("\n" *(text_edit.toPlainText() != "") + text, fmt)
        
        # 更新光标位置
        text_edit.setTextCursor(cursor)
        text_edit.ensureCursorVisible()

        
        

    def infoAppend(self,msg):
        self.append_formatted_text(self.tip_te, msg, 11)
    
    def warningAppend(self, msg):
        self.append_formatted_text(self.tip_te, msg, 13, QColor(255, 165, 0))
    
    def errorAppend(self, msg):
        self.append_formatted_text(self.tip_te, msg, 15, QColor(Qt.GlobalColor.red), True)

    def showMesSlot(self, level, msg):
        msg = self.clean033Color(msg)
        if level == "info":
            self.infoAppend(msg)
        elif level == "warning":
            self.warningAppend(msg)
        else:
            self.errorAppend(msg)

    def startTrainSlot(self, msg, start_epoch, end_epoch, batch_num):
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.current_epoch = self.start_epoch
        self.is_training = True
        self.train_batches = batch_num
        self.infoAppend(msg)
        self.train_progressbar.setRange(self.start_epoch, self.end_epoch)
        self.train_progressbar.setValue(self.start_epoch)
        self.epoch_start_time = time.time()

    def trainBatchSlot(self,batch_i, batch_msg):
        if batch_i == self.train_batches:
            self.infoAppend(batch_msg)
        self.train_progressbar.setFormat(f"训练：{batch_msg}   剩余时间：{self.left_time}   %p%")
        
    def trainEpochSlot(self, epoch_i, epoch_msg):
        self.current_epoch = epoch_i
        t = time.time()
        self.epoch_time = t - self.epoch_start_time
        self.epoch_start_time = t
        left_epochs = self.end_epoch - self.current_epoch   #剩下的epochs
        T = left_epochs * self.epoch_time
        h = math.floor(T / 3600)
        m = math.floor((T - h * 3600) / 60)
        s = math.floor(T - h * 3600 - m * 60)
        self.left_time = f"{h}:{m}:{s}"    #剩下的时间
        self.train_progressbar.setValue(self.current_epoch)
        self.train_progressbar.setFormat(f"训练：{epoch_msg}   剩余时间：{self.left_time}   %p%")
        self.infoAppend(epoch_msg)
    
    def trainFinishSlot(self, msg):
        self.is_training = False
        self.train_progressbar.setFormat(f"训练：{msg}   剩余时间：{self.left_time}   %p%")

    def startValSlot(self, msg, batch_num):
        self.val_batches = batch_num
        self.infoAppend(msg)
    
    def valBatchSlot(self,batch_i, batch_msg):
        self.train_progressbar.setFormat(f"验证：{batch_i}/{self.val_batches}  {batch_msg}"+f"     剩余时间：{self.left_time}"*self.is_training+ "   %p%")

    def valFinishSlot(self, msg):
        self.train_progressbar.setFormat(f"验证：{msg}"+f"     剩余时间：{self.left_time}"*self.is_training+ "   %p%")
    


    

    def interruptSlot(self, msg):
        """训练、验证、预测、加载等中断信息显示"""
        QMessageBox.information(self.parent(), "Interrupt", msg)
        if msg.startswith("Train"):
            self.trainFinishSlot(msg)


    def errorShowSlot(self, msg):
        if msg.startswith("Interrupt"):
            QMessageBox.information(self.parent(), "Interrupt", msg)
        else:
            QMessageBox.critical(self.parent(), "运行错误", msg)
