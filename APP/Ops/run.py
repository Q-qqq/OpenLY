from pathlib import Path
import math
import time


from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from ultralytics.utils import LOGGER

from APP.Utils import append_formatted_text, get_widget,getExperimentPath
from APP  import PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Data.datasets import Dataset


class RunMes(QObject):
    Update_Loss_Signal = Signal()
    Update_confusion_Signal = Signal(list, list)
    def __init__(self, 
                 parent,
                 run_mes_te: QTextEdit,
                 batch_mes_le: QLineEdit,
                 tip_te: QTextEdit,
                 train_progressbar: QProgressBar,
                 confusion_label: QLabel,
                 dataset: Dataset,
                 ):
        """paren： trainM"""
        super().__init__(parent)
        self.run_mes_te = run_mes_te
        self.batch_mes_le = batch_mes_le
        self.tip_te = tip_te
        self.train_progressbar = train_progressbar
        self.confusion_label = confusion_label
        self.dataset = dataset
        #self.train_a = get_widget(parent, "Train_a")
        self.start_epoch = -1
        self.end_epoch = -1
        self.current_epoch = -1
        self.epoch_time = 0
        self.epoch_start_time = 0
        self.training = False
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


    def clean033Color(self, msg):
        if "\033[0m" in msg: #end      \033[54m\033[1mmsg\0330m
            msg = msg.replace("\033[0m", "")  #\033[54m\033[1mmsg
            msg = msg.split("\033")[-1]      #[1mmsg
            msg = msg.split("m", 1)[-1]    #msg
        return msg
            

    
    def infoAppend(self,msg):
        append_formatted_text(self.tip_te, msg, 11)
    
    def warningAppend(self, msg):
        append_formatted_text(self.tip_te, msg, 13, QColor(255, 165, 0))
    
    def errorAppend(self, msg):
        append_formatted_text(self.tip_te, msg, 15, QColor(Qt.GlobalColor.red), True)

    def showMesSlot(self, level, msg):
        msg = self.clean033Color(msg)
        if level == "info":
            self.infoAppend(msg)
        elif level == "warning":
            self.warningAppend(msg)
        else:
            self.errorAppend(msg)

    def startTrainSlot(self, mes_epochs):
        #self.train_a.setEnabled(True)
        mes = mes_epochs[0]
        self.start_epoch = mes_epochs[1]
        self.end_epoch = mes_epochs[2]
        self.run_mes_te.clear()
        append_formatted_text(self.run_mes_te, mes, 10)
        self.train_progressbar.setRange(self.start_epoch, self.end_epoch)
        self.epoch_start_time = time.time()
        self.training = True

    def batchFinishSlot(self, mes):
        self.batch_mes_le.setText(mes)

    def epochFinishSlot(self, mes_epoch):
        mes = mes_epoch[0]
        self.current_epoch = mes_epoch[1]
        self.batch_mes_le.clear()
        append_formatted_text(self.run_mes_te, mes, 10)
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


    def startValSlot(self, msg):
        self.infoAppend(msg)

    def valFinishSlot(self, msg, confusion_matrix_num):
        if not self.training:
            self.updateConfusion(confusion_matrix_num)

    def trainFinishSlot(self, msg, confusion_matrix_files):
        self.training = False
        # self.train_a.setText("训练")
        # self.train_a.setEnabled(True)
        self.run_mes_te.append(msg)
        self.run_mes_te.moveCursor(QTextCursor.End)
        self.updateConfusion(confusion_matrix_files)

    def interruptSlot(self, msg):
        """训练、验证、预测、加载等中断信息显示"""
        QMessageBox.information(self.parent(), "Interrupt", msg)
        if msg.startswith("Train"):
            self.trainFinishSlot(msg)

    def updateConfusion(self, confusion_matrix=None):
        classes = self.dataset.classes if self.dataset.use_classify else self.dataset.classes.append("null")
        if confusion_matrix is None:
            confusion_path = Path(getExperimentPath()) / "Confusion_Matrix_Imfiles.yaml"
            if not confusion_path.exists():
                return
            matrix_data = self.dataset.setConfusion(EXPERIMENT_SETTINGS["name"], confusion_path)
        elif isinstance(confusion_matrix, list):
            matrix_data = confusion_matrix
        elif isinstance(confusion_matrix, dict):
            matrix_data = self.dataset.setConfusion(EXPERIMENT_SETTINGS["name"], confusion_matrix)
        self.Update_confusion_Signal.emit(matrix_data, classes)

            

    def updateLoss(self):
        self.Update_Loss_Signal.emit()

    def errorShowSlot(self, msg):
        if msg.startswith("Interrupt"):
            QMessageBox.information(self.parent(), "Interrupt", msg)
        else:
            QMessageBox.critical(self.parent(), "运行错误", msg)
