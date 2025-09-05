
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from pathlib import Path
import numpy as np
import pyqtgraph as pg
import cv2

import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from ultralytics.utils import plt_settings,threaded, TryExcept
from APP import PROJ_SETTINGS
from APP.Utils import getExperimentPath


class QFigure(FigureCanvas):
    def __init__(self, width=5, height=4, dpi=150):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)


class LossFigure(QFigure):
    @threaded
    @plt_settings( backend="QtAgg")
    def plot(self, metrics_csv=f"results.csv"):
        metrics_csv = Path(getExperimentPath()) / metrics_csv
        if not metrics_csv.exists():
            return
        data = pd.read_csv(metrics_csv)
        s = [x.strip() for x in data.columns]
        x = data.values[:, 0]
        train_loss_y = np.zeros(len(x), dtype=np.float32)
        val_loss_y = np.zeros(len(x), dtype=np.float32)
        len_t = 0
        len_v = 0
        for i, s in enumerate(s[1:]):
            if s.endswith("loss"):
                y = np.array(data.values[:, i+1].astype("float"), dtype=np.float32)
                if s.startswith("train"):
                    train_loss_y += y
                    len_t += 1
                elif s.startswith("val"):
                    val_loss_y += y
                    len_v += 1
        #损失均值
        train_loss_y /= len_t
        val_loss_y /= len_v

        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        self.ax.patch.set_facecolor("#eeffee")  # 设置ax区域背景颜色
        #self.ax.patch.set_alpha(0.5)  # 设置ax区域背景颜色透明度
        self.fig.patch.set_facecolor('#fefff2')  # 设置绘图区域颜色
        #self.ax.spines['bottom'].set_color('r')  # 设置下边界颜色
        self.ax.spines['top'].set_visible(False)  # 顶边界不可见
        self.ax.spines['right'].set_visible(False)  # 右边界不可见
        # 设置左、下边界在（0，0）处相交
        self.ax.set_xlim((1,int(x[-1])+2))
        y_max = max(train_loss_y.max(), val_loss_y.max())
        self.ax.set_ylim((0, y_max + y_max/5))
        self.ax.set_xlabel("epoch")
        self.ax.set_ylabel("loss")
        self.ax.set_title("Loss of train&val")
        self.ax.grid()
        lines = []
        for y, label in zip([train_loss_y, val_loss_y],["train", "val"]):
            line1, = self.ax.plot(x, y.tolist(), marker=".", label=label, linewidth=2, markersize=5)  # actual results
            line2, = self.ax.plot(x, gaussian_filter1d(y.tolist(), sigma=3), ":", label=label+"_smooth", linewidth=2)  # smoothing line
            lines += [line1]

        self.ax.legend(handles=lines, loc="best")


        self.fig.canvas.draw()  # 这里注意是画布重绘，self.figs.canvas
        self.fig.canvas.flush_events()  # 画布刷新self.figs.canvas



class PgPlotWidget(pg.PlotWidget):
    def __init__(self, parent=None, background='default', plotItem=None, **kargs):
        super().__init__(parent, background, plotItem, **kargs)
        self.lines = {}  # 存储所有线条的字典
        self.x_data = []  # 存储x轴数据
        self.y_data = {}  # 存储y轴数据，按列名分组
        self.pen_colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255),
                            (255, 165, 0), (128, 0, 128), (0, 255, 255),
                            (255, 192, 203), (128, 128, 128))

        pg.setConfigOption("leftButtonPan", False)
        pg.setConfigOption("antialias", False)
        self.setMouseEnabled(x=False, y=True)
        self.showGrid(x=True, y=True)
        self.addLegend()

    def load_initial_data(self, metrics_csv, title, x_label="x", y_label="y"):
        """初始化时从CSV文件加载数据"""
        # 即使文件不存在也清空绘图
        self.clear()  # 清空当前绘图
        self.lines = {}  # 清空线条字典
        self.x_data = []  # 清空x轴数据
        self.y_data = {}  # 清空y轴数据
        
        if not metrics_csv.exists():
            return
        
        font = QFont("Times", 12)
        self.getAxis("left").setTickFont(font)
        self.getAxis("bottom").setTickFont(font)

        styles = {'color': 'k', 'font-size': '15px'}
        self.setLabel("bottom", x_label, **styles)
        self.setLabel("left", y_label, **styles)
        self.setTitle(title, color="k", size="20px")
            
        data = pd.read_csv(metrics_csv)
        s = [x.strip() for x in data.columns]
        self.x_data = data.values[:, 0].tolist()
        
        # 清空之前的y数据
        self.y_data = {}
        self.lines = {}
        
        # 为每列创建数据和线条
        for i, col_name in enumerate(s[1:]):
            col_name = col_name.lower()
            y = np.array(data.values[:, i+1].astype("float"), dtype=np.float32)
            self.y_data[col_name] = y.tolist()
            
            # 使用随机颜色而不是根据col_name设置
            pen_color = self.pen_colors[i%len(self.pen_colors)] 
            if col_name not in self.lines:
                self.lines[col_name] = self.plot(
                    self.x_data, 
                    self.y_data[col_name], 
                    pen=pg.mkPen(pen_color, width=2), 
                    name=col_name
                )
            else:
                self.lines[col_name].setData(self.x_data, self.y_data[col_name])

    def addData(self, epoch, new_data):
        """
        添加新数据并更新图表
        new_data: dict, 包含新数据点的字典，例如 {"epoch": 5, "train_loss": 0.5, "val_loss": 0.6}
        """
        # 添加新数据点
        self.x_data.append(epoch)
        
        # 更新每条线的数据
        for key, value in new_data.items():
            key = key.lower()
            # 初始化y数据列表（如果不存在）
            if key not in self.y_data:
                self.y_data[key] = [None] * (len(self.x_data) - 1)
            
            # 添加新数据点
            self.y_data[key].append(value)
            
            # 创建新线条（如果不存在）
            if key not in self.lines:
                # 使用随机颜色而不是根据key设置
                pen_color = self.pen_colors[i%len(self.pen_colors)]
                self.lines[key] = self.plot(
                    self.x_data, 
                    self.y_data[key], 
                    pen=pg.mkPen(pen_color, width=2), 
                    name=key
                )
            else:
                # 更新现有线条数据
                self.lines[key].setData(self.x_data, self.y_data[key])



class HistFigure(QFigure):
    """绘制直方图"""
    @threaded
    @plt_settings( backend="QtAgg")
    def plot(self, img, c):
        self.fig.clf()
        self.ax = self.fig.add_subplot(111)
        #self.ax.spines['bottom'].set_color('r')  # 设置下边界颜色
        self.ax.spines['top'].set_visible(False)  # 顶边界不可见
        self.ax.spines['right'].set_visible(False)  # 右边界不可见
        self.ax.spines['left'].set_visible(False)  # 左边界不可见
        self.fig.subplots_adjust(left=0, bottom=0, right=1, top=1,hspace=0.1,wspace=0.1)
        # 设置左、下边界在（0，0）处相交
        self.ax.set_xlim((0,255))
        self.ax.xaxis.set_visible(False)
        self.ax.yaxis.set_visible(False)
        if c == "RGB":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            color = "black"
        elif c == "R":
            img = img[:,:,2]
            color = "red"
        elif c == "G":
            img = img[:,:,1]
            color = "green"
        elif c == "B":
            img = img[:,:,0]
            color = "blue"
        self.ax.hist(img.ravel(),256, [0,256],color=color)

        self.fig.canvas.draw()  # 这里注意是画布重绘，self.figs.canvas
        self.fig.canvas.flush_events()  # 画布刷新self.figs.canvas