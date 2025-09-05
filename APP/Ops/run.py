from pathlib import Path
import math
import time
import threading

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Utils.plotting import PgPlotWidget
from ultralytics.utils import LOGGER, threaded, yaml_save

from APP.Utils import debounce, getExperimentPath
from APP  import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Data.datasets import Dataset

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
        
        # 根据表头内容创建表格（假设表头用空格分隔）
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
                 run_mes_te: QTextEdit,
                 batch_mes_le: QLineEdit,
                 tip_te: QTextEdit,
                 train_progressbar: QProgressBar,
                 confusion_label: QLabel,
                 loss_tab:  QWidget,
                 pr_tab: QWidget,
                 map_tab: QWidget,
                 dataset: Dataset,
                 ):
        """paren： trainM"""
        super().__init__(parent)
        self.run_mes_te = run_mes_te
        self.batch_mes_le = batch_mes_le
        self.tip_te = tip_te
        self.train_progressbar = train_progressbar
        self.confusion_label = confusion_label
        self.loss_plot = PgPlotWidget(loss_tab, background=QColor(255, 255, 243, 0))
        self.pr_plot = PgPlotWidget(pr_tab, background=QColor(255, 255, 243, 0))
        self.map_plot = PgPlotWidget(map_tab, background=QColor(255, 255, 243, 0))
        self.dataset = dataset
        self.start_epoch = -1
        self.end_epoch = -1
        self.current_epoch = -1
        self.epoch_time = 0
        self.epoch_start_time = 0
        self.loss_table = TextEditTable(self.run_mes_te)
        self.lock = threading.Lock()
        self.eventConnect()

    def eventConnect(self):
        LOGGER.Start_Train_Signal.connect(self.startTrainSlot)
        LOGGER.Batch_Finish_Signal.connect(self.batchFinishSlot)
        LOGGER.Epoch_Finish_Signal.connect(self.epochFinishSlot)
        LOGGER.Train_Finish_Signal.connect(self.trainFinishSlot)
        LOGGER.Start_Val_Signal.connect(self.startValSlot)
        LOGGER.Val_Finish_Signal.connect(self.valFinishSlot)
        LOGGER.Show_Mes_Signal.connect(self.showMesSlot)
        LOGGER.Error_Signal.connect(self.errorShowSlot)
        LOGGER.interrupt_error_Signal.connect(self.interruptSlot)
        LOGGER.Metrics_Confusion_Signal.connect(self.updateConfusionSlot)
        LOGGER.Metrics_Loss_Signal.connect(self.updateLossSlot)
        LOGGER.Metrics_PR_Signal.connect(self.updatePRSlot)
        LOGGER.Metrics_MAP_Signal.connect(self.updateMapSlot)


    def clean033Color(self, msg):
        if "\033[0m" in msg: #end      \033[54m\033[1mmsg\0330m
            msg = msg.replace("\033[0m", "")  #\033[54m\033[1mmsg
            msg = msg.split("\033")[-1]      #[1mmsg
            msg = msg.split("m", 1)[-1]    #msg
        return msg
            

    def append_formatted_text(self, text_edit:QTextEdit, text, font_size, color=None, bold=False, keep=False):
        # 获取当前光标并移动到文档末尾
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

    def startTrainSlot(self, table_head, start_epoch, end_epoch):
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.run_mes_te.clear()
        self.loss_table.cretaTable(table_head.split())
        self.loss_table.addRow()
        self.train_progressbar.setRange(self.start_epoch, self.end_epoch)
        self.epoch_start_time = time.time()

    def batchFinishSlot(self, loss_msg):
        self.batch_mes_le.setText(loss_msg)
        self.loss_table.changeRow(-1, loss_msg.split())
        
    def epochFinishSlot(self, epoch):
        self.current_epoch = epoch
        self.batch_mes_le.clear()
        self.updateLoss()
        t = time.time()
        self.epoch_time = t - self.epoch_start_time
        self.epoch_start_time = t
        left_epochs = self.end_epoch - self.current_epoch   #剩下的epochs
        T = left_epochs * self.epoch_time
        h = math.floor(T / 3600)
        m = math.floor((T - h * 3600) / 60)
        s = math.floor(T - h * 3600 - m * 60)
        left_time = f"{h}:{m}:{s}"    #剩下的时间
        self.train_progressbar.setValue(self.current_epoch)
        self.train_progressbar.setFormat(f"%p%   {left_time}")
        self.loss_table.addRow()

    def startValSlot(self, msg):
        self.infoAppend(msg)

    def valFinishSlot(self, msg):
        self.infoAppend(msg)
    


    def trainFinishSlot(self, msg):
        self.run_mes_te.append(msg)
        self.run_mes_te.moveCursor(QTextCursor.End)

    def interruptSlot(self, msg):
        """训练、验证、预测、加载等中断信息显示"""
        QMessageBox.information(self.parent(), "Interrupt", msg)
        if msg.startswith("Train"):
            self.trainFinishSlot(msg)

    def updateMetrics(self):
        loss_path = Path(getExperimentPath()) / "metrics" / "loss.csv"
        pr_path = Path(getExperimentPath()) / "metrics" / "PR.csv"
        map_path = Path(getExperimentPath()) / "metrics" / "map.csv"
        self.updateConfusionSlot(EXPERIMENT_SETTINGS["confusion"])
        self.loss_plot.load_initial_data(loss_path, title="Loss", x_label="epoch", y_label="loss")
        self.pr_plot.load_initial_data(pr_path, title="Precision & Recall", x_label="epoch", y_label="value")
        self.map_plot.load_initial_data(map_path, title="mAP", x_label="epoch", y_label="mAP")
        
        
    @threaded
    def updateConfusionSlot(self, confusion_matrix=None):
        with self.lock:
            classes = self.dataset.classes
            if not self.dataset.use_classify:
                classes.append("null")
            if not confusion_matrix:
                confusion_path = Path(getExperimentPath()) / "metrics" / "Confusion_Matrix_Imfiles.yaml"
                if not confusion_path.exists():
                    matrix_data = []
                else:
                    matrix_data = self.dataset.setConfusion(EXPERIMENT_SETTINGS["name"], confusion_path)
            elif isinstance(confusion_matrix, list):
                matrix_data = confusion_matrix 
            elif isinstance(confusion_matrix, dict):
                confusion_matrix = self.saveConfusion(confusion_matrix)
                matrix_data = self.dataset.setConfusion(EXPERIMENT_SETTINGS["name"], confusion_matrix)
            self.confusion_label.load_confusion_matrix(matrix_data, classes)

    def saveConfusion(self, confusion_matrix):
        confusion_matrix_num = [[[] for _ in range(len(confusion_matrix))] for _ in range(len(confusion_matrix))]
        for pi in range(len(confusion_matrix)):
            for ti in range(len(confusion_matrix)):
                confusion_matrix_num[pi][ti] = len(confusion_matrix[pi][ti])
        EXPERIMENT_SETTINGS.update({"confusion": confusion_matrix_num})
        yaml_save(Path(getExperimentPath()) / "metrics" /"Confusion_Matrix_Imfiles.yaml",confusion_matrix)
        return confusion_matrix_num

    def updateLossSlot(self, epoch, loss):
        loss_path = Path(getExperimentPath()) / "metrics" / "loss.csv"
        self.saveMetrics(epoch, loss, loss_path)
        if epoch == 0:
            self.loss_plot.load_initial_data(loss_path, title="Loss", x_label="epoch", y_label="loss")
        else:
            self.loss_plot.addData(epoch, loss)
    
    def updatePRSlot(self, epoch, pr):
        pr_path = Path(getExperimentPath()) / "metrics" / "PR.csv"
        self.saveMetrics(epoch, pr, pr_path)
        if epoch == 0:
            self.pr_plot.load_initial_data(pr_path, title="Precision & Recall", x_label="epoch", y_label="value")
        else:
            self.loss_plot.addData(epoch, pr)
    
    def updateMapSlot(self, epoch, map):
        map_path = Path(getExperimentPath()) / "metrics" / "map.csv"
        self.saveMetrics(epoch, map, map_path)
        if epoch == 0:
            self.map_plot.load_initial_data(map_path, title="mAP", x_label="epoch", y_label="mAP")
        else:
            self.loss_plot.addData(epoch, map)

    def saveMetrics(self, epoch, metrics, metrics_path):
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 1  # number of cols
        if epoch == 0:
            head =("%s," * n % tuple(["epoch"] + keys)).rstrip(",") + "\n"  # header
            with open(metrics_path, "w") as f:
                f.write(head)
            
        with open(metrics_path, "a") as f:
            f.write(("%.6g," * n % tuple([epoch + 1] + vals)).rstrip(",") + "\n")


    def errorShowSlot(self, msg):
        if msg.startswith("Interrupt"):
            QMessageBox.information(self.parent(), "Interrupt", msg)
        else:
            QMessageBox.critical(self.parent(), "运行错误", msg)
