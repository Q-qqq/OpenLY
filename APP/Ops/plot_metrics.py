from pathlib import Path
import threading
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
import numpy as np

from APP import EXPERIMENT_SETTINGS
from APP.Label.labels import ConfusionMatrixLabel
from APP.Utils.plotting import PgPlotWidget
from ultralytics_old.utils import threaded, yaml_save


class PlotMetrics(QObject):
    def __init__(self, 
                 parent, 
                 loss_tab, 
                 pr_tab, 
                 map_tab, 
                 confusion_f,
                 dataset):
        super().__init__(parent)
        self.dataset = dataset
        self.lock = threading.Lock()
        
        self.show_loss_gl = QGridLayout(loss_tab)
        self.show_loss_gl.setObjectName(u"show_loss_gl")
        self.show_loss_gl.setSpacing(0)
        self.loss_plot = PgPlotWidget(loss_tab, background=QColor(255, 255, 243, 0))
        self.loss_plot.setObjectName(u"loss_plot")
        self.show_loss_gl.addWidget(self.loss_plot, 0, 0, 1, 1)

        self.show_pr_gl = QGridLayout(pr_tab)
        self.show_pr_gl.setObjectName(u"show_pr_gl")
        self.show_pr_gl.setSpacing(0)
        self.pr_plot = PgPlotWidget(pr_tab, background=QColor(255, 255, 243, 0))
        self.pr_plot.setObjectName(u"pr_plot")
        self.show_pr_gl.addWidget(self.pr_plot, 0, 0, 1, 1)

        self.show_map_gl = QGridLayout(map_tab)
        self.show_map_gl.setObjectName(u"show_map_gl")
        self.show_map_gl.setSpacing(0)
        self.map_plot = PgPlotWidget(map_tab, background=QColor(255, 255, 243, 0))
        self.map_plot.setObjectName(u"map_plot")
        self.show_map_gl.addWidget(self.map_plot, 0, 0, 1, 1)

        self.show_confusion_gl = QGridLayout(confusion_f)
        self.show_confusion_gl.setObjectName(u"show_confusion_gl")
        self.show_confusion_gl.setSpacing(0)
        self.confusion_label = ConfusionMatrixLabel(confusion_f)
        self.confusion_label.setObjectName(u"confusion_label")
        self.show_confusion_gl.addWidget(self.confusion_label, 0, 0, 1, 1)


    def init_metrics(self):
        loss_path = EXPERIMENT_SETTINGS.loss_path
        pr_path = EXPERIMENT_SETTINGS.pr_path
        map_path = EXPERIMENT_SETTINGS.map_path
        self.update_confusion(EXPERIMENT_SETTINGS["confusion"])
        self.loss_plot.load_initial_data(loss_path)
        self.pr_plot.load_initial_data(pr_path)
        self.map_plot.load_initial_data(map_path)

    def update_loss(self, epoch, loss):
        loss_path = EXPERIMENT_SETTINGS.loss_path
        self.saveMetrics(epoch, loss, loss_path)
        if epoch == 1:
            self.loss_plot.load_initial_data(loss_path)
        else:
            self.loss_plot.addData(epoch, loss)
    
    def update_pr(self, epoch, pr):
        pr_path = EXPERIMENT_SETTINGS.pr_path
        self.saveMetrics(epoch, pr, pr_path)
        if epoch == 1:
            self.pr_plot.load_initial_data(pr_path)
        else:
            self.pr_plot.addData(epoch, pr)
    
    def update_map(self, epoch, map):
        map_path = EXPERIMENT_SETTINGS.map_path
        self.saveMetrics(epoch, map, map_path)
        if epoch == 1:
            self.map_plot.load_initial_data(map_path)
        else:
            self.map_plot.addData(epoch, map)
    
    @threaded
    def update_confusion(self, confusion_matrix):
        with self.lock:
            classes = self.dataset.classes
            if not self.dataset.use_classify:
                classes.append("null")
            if not confusion_matrix:
                matrix_data = np.zeros((len(classes), len(classes))).tolist()
            elif isinstance(confusion_matrix, (list, np.ndarray)):
                matrix_data = self.saveConfusion(confusion_matrix)
            self.confusion_label.load_confusion_matrix(matrix_data, classes)


    def saveConfusion(self, confusion_matrix):
        if isinstance(confusion_matrix, np.ndarray):
            confusion_matrix = confusion_matrix.tolist()
        if  isinstance(confusion_matrix[0][0], list):
            confusion_matrix = self.dataset.saveConfusion(EXPERIMENT_SETTINGS["name"], confusion_matrix)
        else:
            EXPERIMENT_SETTINGS.update({"confusion": confusion_matrix})
        return confusion_matrix

    def saveMetrics(self, epoch, metrics, metrics_path):
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 1  # number of cols
        if epoch == 1:
            head =("%s," * n % tuple(["epoch"] + keys)).rstrip(",") + "\n"  # header
            Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)  # make parent dirs
            with open(metrics_path, "w") as f:
                f.write(head)
            
        with open(metrics_path, "a") as f:
            f.write(("%.6g," * n % tuple([epoch] + vals)).rstrip(",") + "\n")

        
        