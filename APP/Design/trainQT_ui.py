# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'trainQT.ui'
##
## Created by: Qt User Interface Compiler version 6.8.2
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QAction, QBrush, QColor, QConicalGradient,
    QCursor, QFont, QFontDatabase, QGradient,
    QIcon, QImage, QKeySequence, QLinearGradient,
    QPainter, QPalette, QPixmap, QRadialGradient,
    QTransform)
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListView, QMainWindow, QProgressBar, QPushButton,
    QRadioButton, QScrollArea, QSizePolicy, QSpacerItem,
    QSplitter, QStatusBar, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget)

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        if not MainWindow.objectName():
            MainWindow.setObjectName(u"MainWindow")
        MainWindow.resize(1270, 772)
        self.Menu_new_project_a = QAction(MainWindow)
        self.Menu_new_project_a.setObjectName(u"Menu_new_project_a")
        self.Menu_open_project_a = QAction(MainWindow)
        self.Menu_open_project_a.setObjectName(u"Menu_open_project_a")
        self.Menu_save_a = QAction(MainWindow)
        self.Menu_save_a.setObjectName(u"Menu_save_a")
        self.Menu_save_as_a = QAction(MainWindow)
        self.Menu_save_as_a.setObjectName(u"Menu_save_as_a")
        self.Menu_exit_a = QAction(MainWindow)
        self.Menu_exit_a.setObjectName(u"Menu_exit_a")
        self.Menu_back_start_a = QAction(MainWindow)
        self.Menu_back_start_a.setObjectName(u"Menu_back_start_a")
        self.Menu_show_allargs_a = QAction(MainWindow)
        self.Menu_show_allargs_a.setObjectName(u"Menu_show_allargs_a")
        self.Menu_show_allargs_a.setCheckable(True)
        self.Menu_show_output_a = QAction(MainWindow)
        self.Menu_show_output_a.setObjectName(u"Menu_show_output_a")
        self.Menu_new_experiment_a = QAction(MainWindow)
        self.Menu_new_experiment_a.setObjectName(u"Menu_new_experiment_a")
        self.Menu_open_experiment_a = QAction(MainWindow)
        self.Menu_open_experiment_a.setObjectName(u"Menu_open_experiment_a")
        self.Show_sift_image_a = QAction(MainWindow)
        self.Show_sift_image_a.setObjectName(u"Show_sift_image_a")
        self.Cfgs_init_a = QAction(MainWindow)
        self.Cfgs_init_a.setObjectName(u"Cfgs_init_a")
        self.Load_dataset_a = QAction(MainWindow)
        self.Load_dataset_a.setObjectName(u"Load_dataset_a")
        self.Create_dataset_a = QAction(MainWindow)
        self.Create_dataset_a.setObjectName(u"Create_dataset_a")
        self.Load_zip_a = QAction(MainWindow)
        self.Load_zip_a.setObjectName(u"Load_zip_a")
        self.Load_model_a = QAction(MainWindow)
        self.Load_model_a.setObjectName(u"Load_model_a")
        self.Add_no_labels_a = QAction(MainWindow)
        self.Add_no_labels_a.setObjectName(u"Add_no_labels_a")
        self.Voc_to_yolo_a = QAction(MainWindow)
        self.Voc_to_yolo_a.setObjectName(u"Voc_to_yolo_a")
        self.Coco_to_yolo_a = QAction(MainWindow)
        self.Coco_to_yolo_a.setObjectName(u"Coco_to_yolo_a")
        self.Png_to_yolo_a = QAction(MainWindow)
        self.Png_to_yolo_a.setObjectName(u"Png_to_yolo_a")
        self.Style_cute_a = QAction(MainWindow)
        self.Style_cute_a.setObjectName(u"Style_cute_a")
        self.Style_cute_a.setCheckable(True)
        self.Style_technology_a = QAction(MainWindow)
        self.Style_technology_a.setObjectName(u"Style_technology_a")
        self.Style_technology_a.setCheckable(True)
        self.centralwidget = QWidget(MainWindow)
        self.centralwidget.setObjectName(u"centralwidget")
        self.gridLayout_5 = QGridLayout(self.centralwidget)
        self.gridLayout_5.setSpacing(0)
        self.gridLayout_5.setObjectName(u"gridLayout_5")
        self.gridLayout_5.setContentsMargins(0, 0, 0, 0)
        self.Head_f = QFrame(self.centralwidget)
        self.Head_f.setObjectName(u"Head_f")
        self.Head_f.setMinimumSize(QSize(0, 42))
        self.Head_f.setMaximumSize(QSize(16777215, 42))
        self.Head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Head_f)
        self.Head_layout.setSpacing(6)
        self.Head_layout.setObjectName(u"Head_layout")
        self.Head_layout.setContentsMargins(0, 0, 0, 0)
        self.Logo_l = QLabel(self.Head_f)
        self.Logo_l.setObjectName(u"Logo_l")
        self.Logo_l.setEnabled(True)
        self.Logo_l.setMinimumSize(QSize(0, 0))
        self.Logo_l.setMaximumSize(QSize(1999999, 8888888))
        self.Logo_l.setMouseTracking(True)

        self.Head_layout.addWidget(self.Logo_l)

        self.horizontalSpacer_6 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.horizontalSpacer_6)

        self.Title_l = QLabel(self.Head_f)
        self.Title_l.setObjectName(u"Title_l")
        self.Title_l.setMinimumSize(QSize(200, 30))
        self.Title_l.setMaximumSize(QSize(200, 30))
        self.Title_l.setMouseTracking(True)

        self.Head_layout.addWidget(self.Title_l)

        self.horizontalSpacer = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.horizontalSpacer)

        self.More_pb = QPushButton(self.Head_f)
        self.More_pb.setObjectName(u"More_pb")
        self.More_pb.setMinimumSize(QSize(32, 32))
        self.More_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.More_pb)

        self.Min_pb = QPushButton(self.Head_f)
        self.Min_pb.setObjectName(u"Min_pb")
        self.Min_pb.setMinimumSize(QSize(32, 32))
        self.Min_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Min_pb)

        self.Max_pb = QPushButton(self.Head_f)
        self.Max_pb.setObjectName(u"Max_pb")
        self.Max_pb.setMinimumSize(QSize(32, 32))
        self.Max_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Max_pb)

        self.Restore_pb = QPushButton(self.Head_f)
        self.Restore_pb.setObjectName(u"Restore_pb")
        self.Restore_pb.setMinimumSize(QSize(32, 32))
        self.Restore_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Restore_pb)

        self.Close_pb = QPushButton(self.Head_f)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Close_pb)

        self.Head_layout.setStretch(1, 3)
        self.Head_layout.setStretch(3, 4)

        self.gridLayout_5.addWidget(self.Head_f, 0, 0, 1, 1)

        self.Main_f = QFrame(self.centralwidget)
        self.Main_f.setObjectName(u"Main_f")
        self.Main_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Main_f.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout_12 = QGridLayout(self.Main_f)
        self.gridLayout_12.setObjectName(u"gridLayout_12")
        self.Train_progressbar = QProgressBar(self.Main_f)
        self.Train_progressbar.setObjectName(u"Train_progressbar")
        self.Train_progressbar.setStyleSheet(u"")
        self.Train_progressbar.setMaximum(100)
        self.Train_progressbar.setValue(0)

        self.gridLayout_12.addWidget(self.Train_progressbar, 1, 0, 1, 1)

        self.Show_output_splitter = QSplitter(self.Main_f)
        self.Show_output_splitter.setObjectName(u"Show_output_splitter")
        self.Show_output_splitter.setOrientation(Qt.Orientation.Vertical)
        self.Show_f = QFrame(self.Show_output_splitter)
        self.Show_f.setObjectName(u"Show_f")
        self.Show_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Show_f.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout = QGridLayout(self.Show_f)
        self.gridLayout.setSpacing(0)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.Label_results_splitter = QSplitter(self.Show_f)
        self.Label_results_splitter.setObjectName(u"Label_results_splitter")
        self.Label_results_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.Label_expriment_splitter = QSplitter(self.Label_results_splitter)
        self.Label_expriment_splitter.setObjectName(u"Label_expriment_splitter")
        self.Label_expriment_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.Panel_expriments_f = QFrame(self.Label_expriment_splitter)
        self.Panel_expriments_f.setObjectName(u"Panel_expriments_f")
        self.Panel_expriments_f.setFrameShape(QFrame.Shape.Box)
        self.Panel_expriments_f.setFrameShadow(QFrame.Shadow.Raised)
        self.verticalLayout = QVBoxLayout(self.Panel_expriments_f)
        self.verticalLayout.setSpacing(0)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.frame_2 = QFrame(self.Panel_expriments_f)
        self.frame_2.setObjectName(u"frame_2")
        self.frame_2.setMaximumSize(QSize(16777215, 25))
        self.frame_2.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame_2.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout_2 = QHBoxLayout(self.frame_2)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.horizontalLayout_2.setContentsMargins(5, 0, 5, 0)
        self.Panel_title_experiment_l = QLabel(self.frame_2)
        self.Panel_title_experiment_l.setObjectName(u"Panel_title_experiment_l")

        self.horizontalLayout_2.addWidget(self.Panel_title_experiment_l)

        self.horizontalSpacer_5 = QSpacerItem(25, 15, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout_2.addItem(self.horizontalSpacer_5)

        self.Panel_experiments_add_pb = QPushButton(self.frame_2)
        self.Panel_experiments_add_pb.setObjectName(u"Panel_experiments_add_pb")
        self.Panel_experiments_add_pb.setMinimumSize(QSize(20, 20))
        self.Panel_experiments_add_pb.setMaximumSize(QSize(20, 20))

        self.horizontalLayout_2.addWidget(self.Panel_experiments_add_pb)

        self.Panel_experiments_sub_pb = QPushButton(self.frame_2)
        self.Panel_experiments_sub_pb.setObjectName(u"Panel_experiments_sub_pb")
        self.Panel_experiments_sub_pb.setMinimumSize(QSize(20, 20))
        self.Panel_experiments_sub_pb.setMaximumSize(QSize(20, 20))

        self.horizontalLayout_2.addWidget(self.Panel_experiments_sub_pb)

        self.Panel_experiments_close_pb = QPushButton(self.frame_2)
        self.Panel_experiments_close_pb.setObjectName(u"Panel_experiments_close_pb")
        self.Panel_experiments_close_pb.setMinimumSize(QSize(20, 20))
        self.Panel_experiments_close_pb.setMaximumSize(QSize(20, 20))

        self.horizontalLayout_2.addWidget(self.Panel_experiments_close_pb)


        self.verticalLayout.addWidget(self.frame_2)

        self.Experiments_show_lv = QListView(self.Panel_expriments_f)
        self.Experiments_show_lv.setObjectName(u"Experiments_show_lv")

        self.verticalLayout.addWidget(self.Experiments_show_lv)

        self.Experimen_desc_l = QLabel(self.Panel_expriments_f)
        self.Experimen_desc_l.setObjectName(u"Experimen_desc_l")

        self.verticalLayout.addWidget(self.Experimen_desc_l)

        self.Label_expriment_splitter.addWidget(self.Panel_expriments_f)
        self.Label_tool_f = QFrame(self.Label_expriment_splitter)
        self.Label_tool_f.setObjectName(u"Label_tool_f")
        self.Label_tool_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Label_tool_f.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout_2 = QGridLayout(self.Label_tool_f)
        self.gridLayout_2.setSpacing(0)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setContentsMargins(0, 0, 0, 0)
        self.Painter_tool_f = QFrame(self.Label_tool_f)
        self.Painter_tool_f.setObjectName(u"Painter_tool_f")
        self.Painter_tool_f.setMinimumSize(QSize(0, 0))
        self.Painter_tool_f.setMaximumSize(QSize(16777215, 40))
        self.Painter_tool_f.setStyleSheet(u"")
        self.Painter_tool_f.setFrameShape(QFrame.Shape.Box)
        self.Painter_tool_f.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout_4 = QHBoxLayout(self.Painter_tool_f)
        self.horizontalLayout_4.setSpacing(10)
        self.horizontalLayout_4.setObjectName(u"horizontalLayout_4")
        self.horizontalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.Tool_paint_pb = QPushButton(self.Painter_tool_f)
        self.Tool_paint_pb.setObjectName(u"Tool_paint_pb")
        self.Tool_paint_pb.setMinimumSize(QSize(50, 0))
        self.Tool_paint_pb.setMaximumSize(QSize(50, 16777215))
        font = QFont()
        font.setFamilies([u"Segoe UI"])
        font.setPointSize(12)
        self.Tool_paint_pb.setFont(font)
        self.Tool_paint_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_paint_pb)

        self.line_4 = QFrame(self.Painter_tool_f)
        self.line_4.setObjectName(u"line_4")
        self.line_4.setMidLineWidth(10)
        self.line_4.setFrameShape(QFrame.Shape.VLine)
        self.line_4.setFrameShadow(QFrame.Shadow.Sunken)

        self.horizontalLayout_4.addWidget(self.line_4)

        self.Tool_pencil_pb = QPushButton(self.Painter_tool_f)
        self.Tool_pencil_pb.setObjectName(u"Tool_pencil_pb")
        self.Tool_pencil_pb.setMinimumSize(QSize(50, 0))
        self.Tool_pencil_pb.setMaximumSize(QSize(50, 16777215))
        self.Tool_pencil_pb.setFont(font)
        self.Tool_pencil_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_pencil_pb)

        self.Tool_pen_pb = QPushButton(self.Painter_tool_f)
        self.Tool_pen_pb.setObjectName(u"Tool_pen_pb")
        self.Tool_pen_pb.setMinimumSize(QSize(50, 0))
        self.Tool_pen_pb.setMaximumSize(QSize(50, 16777215))
        self.Tool_pen_pb.setFont(font)
        self.Tool_pen_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_pen_pb)

        self.line = QFrame(self.Painter_tool_f)
        self.line.setObjectName(u"line")
        self.line.setMidLineWidth(10)
        self.line.setFrameShape(QFrame.Shape.VLine)
        self.line.setFrameShadow(QFrame.Shadow.Sunken)

        self.horizontalLayout_4.addWidget(self.line)

        self.Tool_fast_select_pb = QPushButton(self.Painter_tool_f)
        self.Tool_fast_select_pb.setObjectName(u"Tool_fast_select_pb")
        self.Tool_fast_select_pb.setMinimumSize(QSize(75, 0))
        self.Tool_fast_select_pb.setMaximumSize(QSize(80, 16777215))
        self.Tool_fast_select_pb.setFont(font)
        self.Tool_fast_select_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_fast_select_pb)

        self.Tool_levels_augment_pb = QPushButton(self.Painter_tool_f)
        self.Tool_levels_augment_pb.setObjectName(u"Tool_levels_augment_pb")
        self.Tool_levels_augment_pb.setMinimumSize(QSize(50, 0))
        self.Tool_levels_augment_pb.setMaximumSize(QSize(50, 16777215))
        self.Tool_levels_augment_pb.setFont(font)
        self.Tool_levels_augment_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_levels_augment_pb)

        self.line_2 = QFrame(self.Painter_tool_f)
        self.line_2.setObjectName(u"line_2")
        self.line_2.setLineWidth(1)
        self.line_2.setMidLineWidth(20)
        self.line_2.setFrameShape(QFrame.Shape.VLine)
        self.line_2.setFrameShadow(QFrame.Shadow.Sunken)

        self.horizontalLayout_4.addWidget(self.line_2)

        self.Tool_show_pred_pb = QPushButton(self.Painter_tool_f)
        self.Tool_show_pred_pb.setObjectName(u"Tool_show_pred_pb")
        self.Tool_show_pred_pb.setMinimumSize(QSize(30, 0))
        self.Tool_show_pred_pb.setMaximumSize(QSize(30, 16777215))
        self.Tool_show_pred_pb.setFont(font)
        self.Tool_show_pred_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_show_pred_pb)

        self.Tool_show_true_pb = QPushButton(self.Painter_tool_f)
        self.Tool_show_true_pb.setObjectName(u"Tool_show_true_pb")
        self.Tool_show_true_pb.setMinimumSize(QSize(30, 0))
        self.Tool_show_true_pb.setMaximumSize(QSize(30, 16777215))
        self.Tool_show_true_pb.setFont(font)
        self.Tool_show_true_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_show_true_pb)

        self.Tool_pred_to_true_pb = QPushButton(self.Painter_tool_f)
        self.Tool_pred_to_true_pb.setObjectName(u"Tool_pred_to_true_pb")
        self.Tool_pred_to_true_pb.setMinimumSize(QSize(50, 0))
        self.Tool_pred_to_true_pb.setMaximumSize(QSize(50, 16777215))
        self.Tool_pred_to_true_pb.setFont(font)
        self.Tool_pred_to_true_pb.setStyleSheet(u"")

        self.horizontalLayout_4.addWidget(self.Tool_pred_to_true_pb)

        self.line_3 = QFrame(self.Painter_tool_f)
        self.line_3.setObjectName(u"line_3")
        self.line_3.setLineWidth(1)
        self.line_3.setMidLineWidth(20)
        self.line_3.setFrameShape(QFrame.Shape.VLine)
        self.line_3.setFrameShadow(QFrame.Shadow.Sunken)

        self.horizontalLayout_4.addWidget(self.line_3)

        self.horizontalSpacer_3 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout_4.addItem(self.horizontalSpacer_3)

        self.widget_4 = QWidget(self.Painter_tool_f)
        self.widget_4.setObjectName(u"widget_4")
        self.widget_4.setEnabled(True)
        self.horizontalLayout_3 = QHBoxLayout(self.widget_4)
        self.horizontalLayout_3.setSpacing(1)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.horizontalLayout_3.setContentsMargins(1, 1, 1, 1)
        self.Tool_train_rb = QRadioButton(self.widget_4)
        self.Tool_train_rb.setObjectName(u"Tool_train_rb")
        self.Tool_train_rb.setEnabled(False)
        self.Tool_train_rb.setStyleSheet(u"")
        self.Tool_train_rb.setCheckable(True)
        self.Tool_train_rb.setChecked(True)

        self.horizontalLayout_3.addWidget(self.Tool_train_rb)

        self.Tool_val_rb = QRadioButton(self.widget_4)
        self.Tool_val_rb.setObjectName(u"Tool_val_rb")
        self.Tool_val_rb.setEnabled(False)
        self.Tool_val_rb.setStyleSheet(u"")
        self.Tool_val_rb.setCheckable(True)

        self.horizontalLayout_3.addWidget(self.Tool_val_rb)

        self.Tool_no_label_rb = QRadioButton(self.widget_4)
        self.Tool_no_label_rb.setObjectName(u"Tool_no_label_rb")
        self.Tool_no_label_rb.setEnabled(False)
        self.Tool_no_label_rb.setStyleSheet(u"")
        self.Tool_no_label_rb.setCheckable(True)

        self.horizontalLayout_3.addWidget(self.Tool_no_label_rb)


        self.horizontalLayout_4.addWidget(self.widget_4)


        self.gridLayout_2.addWidget(self.Painter_tool_f, 0, 0, 1, 2)

        self.Classes_lv = QListView(self.Label_tool_f)
        self.Classes_lv.setObjectName(u"Classes_lv")
        self.Classes_lv.setFrameShape(QFrame.Shape.Box)

        self.gridLayout_2.addWidget(self.Classes_lv, 1, 1, 1, 1)

        self.Source_show_f = QFrame(self.Label_tool_f)
        self.Source_show_f.setObjectName(u"Source_show_f")
        self.Source_show_f.setStyleSheet(u"")
        self.Source_show_f.setFrameShape(QFrame.Shape.Box)
        self.Source_show_f.setFrameShadow(QFrame.Shadow.Plain)

        self.gridLayout_2.addWidget(self.Source_show_f, 1, 0, 1, 1)

        self.gridLayout_2.setColumnStretch(0, 3)
        self.Label_expriment_splitter.addWidget(self.Label_tool_f)
        self.Label_results_splitter.addWidget(self.Label_expriment_splitter)
        self.Panel_results_f = QFrame(self.Label_results_splitter)
        self.Panel_results_f.setObjectName(u"Panel_results_f")
        self.Panel_results_f.setMinimumSize(QSize(200, 0))
        self.Panel_results_f.setFrameShape(QFrame.Shape.Box)
        self.Panel_results_f.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout_7 = QGridLayout(self.Panel_results_f)
        self.gridLayout_7.setObjectName(u"gridLayout_7")
        self.frame_4 = QFrame(self.Panel_results_f)
        self.frame_4.setObjectName(u"frame_4")
        self.frame_4.setMaximumSize(QSize(16777215, 25))
        self.frame_4.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame_4.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout_6 = QHBoxLayout(self.frame_4)
        self.horizontalLayout_6.setObjectName(u"horizontalLayout_6")
        self.horizontalLayout_6.setContentsMargins(5, 0, 5, 0)
        self.Panel_title_results_l = QLabel(self.frame_4)
        self.Panel_title_results_l.setObjectName(u"Panel_title_results_l")

        self.horizontalLayout_6.addWidget(self.Panel_title_results_l)

        self.horizontalSpacer_7 = QSpacerItem(22, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout_6.addItem(self.horizontalSpacer_7)

        self.Panel_results_close_pb = QPushButton(self.frame_4)
        self.Panel_results_close_pb.setObjectName(u"Panel_results_close_pb")
        self.Panel_results_close_pb.setMinimumSize(QSize(20, 20))
        self.Panel_results_close_pb.setMaximumSize(QSize(20, 20))

        self.horizontalLayout_6.addWidget(self.Panel_results_close_pb)


        self.gridLayout_7.addWidget(self.frame_4, 0, 0, 1, 1)

        self.Results_splitter = QSplitter(self.Panel_results_f)
        self.Results_splitter.setObjectName(u"Results_splitter")
        self.Results_splitter.setOrientation(Qt.Orientation.Vertical)
        self.tabWidget = QTabWidget(self.Results_splitter)
        self.tabWidget.setObjectName(u"tabWidget")
        self.Loss_tab = QWidget()
        self.Loss_tab.setObjectName(u"Loss_tab")
        self.tabWidget.addTab(self.Loss_tab, "")
        self.PR_tab = QWidget()
        self.PR_tab.setObjectName(u"PR_tab")
        self.tabWidget.addTab(self.PR_tab, "")
        self.Map_tab = QWidget()
        self.Map_tab.setObjectName(u"Map_tab")
        self.tabWidget.addTab(self.Map_tab, "")
        self.Results_splitter.addWidget(self.tabWidget)
        self.Show_confusion_f = QFrame(self.Results_splitter)
        self.Show_confusion_f.setObjectName(u"Show_confusion_f")
        self.Show_confusion_f.setFrameShape(QFrame.Shape.Box)
        self.Show_confusion_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Results_splitter.addWidget(self.Show_confusion_f)

        self.gridLayout_7.addWidget(self.Results_splitter, 1, 0, 1, 1)

        self.Label_results_splitter.addWidget(self.Panel_results_f)

        self.gridLayout.addWidget(self.Label_results_splitter, 0, 0, 1, 1)

        self.Show_output_splitter.addWidget(self.Show_f)
        self.Output_tw = QTabWidget(self.Show_output_splitter)
        self.Output_tw.setObjectName(u"Output_tw")
        self.Output_tw.setMovable(True)
        self.sift_images_t = QWidget()
        self.sift_images_t.setObjectName(u"sift_images_t")
        self.gridLayout_11 = QGridLayout(self.sift_images_t)
        self.gridLayout_11.setObjectName(u"gridLayout_11")
        self.gridLayout_11.setContentsMargins(0, 0, 0, 0)
        self.Sift_f = QFrame(self.sift_images_t)
        self.Sift_f.setObjectName(u"Sift_f")
        self.Sift_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Sift_f.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout_4 = QGridLayout(self.Sift_f)
        self.gridLayout_4.setObjectName(u"gridLayout_4")
        self.Select_image_splitter = QSplitter(self.Sift_f)
        self.Select_image_splitter.setObjectName(u"Select_image_splitter")
        self.Select_image_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.Sift_images_f = QFrame(self.Select_image_splitter)
        self.Sift_images_f.setObjectName(u"Sift_images_f")
        self.Sift_images_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Sift_images_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Select_image_splitter.addWidget(self.Sift_images_f)
        self.Sift_gb = QGroupBox(self.Select_image_splitter)
        self.Sift_gb.setObjectName(u"Sift_gb")
        self.Sift_gb.setMaximumSize(QSize(1677215, 16777215))
        self.Sift_gb.setFont(font)
        self.Sift_gb.setStyleSheet(u"")
        self.Sift_gb.setFlat(True)
        self.Sift_gb.setCheckable(False)
        self.gridLayout_8 = QGridLayout(self.Sift_gb)
        self.gridLayout_8.setSpacing(0)
        self.gridLayout_8.setObjectName(u"gridLayout_8")
        self.gridLayout_8.setContentsMargins(0, 0, 0, 0)
        self.scrollArea = QScrollArea(self.Sift_gb)
        self.scrollArea.setObjectName(u"scrollArea")
        self.scrollArea.setFrameShape(QFrame.Shape.NoFrame)
        self.scrollArea.setWidgetResizable(True)
        self.scrollAreaWidgetContents = QWidget()
        self.scrollAreaWidgetContents.setObjectName(u"scrollAreaWidgetContents")
        self.scrollAreaWidgetContents.setGeometry(QRect(0, 0, 951, 333))
        self.gridLayout_3 = QGridLayout(self.scrollAreaWidgetContents)
        self.gridLayout_3.setSpacing(2)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(self.scrollAreaWidgetContents)
        self.widget.setObjectName(u"widget")
        self.widget.setMinimumSize(QSize(0, 35))
        self.widget.setMaximumSize(QSize(16777215, 35))
        self.horizontalLayout = QHBoxLayout(self.widget)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.horizontalLayout.setContentsMargins(2, 2, 2, 2)
        self.label_3 = QLabel(self.widget)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setFont(font)

        self.horizontalLayout.addWidget(self.label_3)

        self.Image_num_cbb = QComboBox(self.widget)
        self.Image_num_cbb.setObjectName(u"Image_num_cbb")
        self.Image_num_cbb.setFont(font)
        self.Image_num_cbb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.Image_num_cbb.setStyleSheet(u"")
        self.Image_num_cbb.setEditable(True)

        self.horizontalLayout.addWidget(self.Image_num_cbb)

        self.label = QLabel(self.widget)
        self.label.setObjectName(u"label")
        self.label.setFont(font)

        self.horizontalLayout.addWidget(self.label)

        self.Image_total_l = QLabel(self.widget)
        self.Image_total_l.setObjectName(u"Image_total_l")
        self.Image_total_l.setFont(font)

        self.horizontalLayout.addWidget(self.Image_total_l)

        self.Select_reset_pb = QPushButton(self.widget)
        self.Select_reset_pb.setObjectName(u"Select_reset_pb")

        self.horizontalLayout.addWidget(self.Select_reset_pb)

        self.Select_update_pb = QPushButton(self.widget)
        self.Select_update_pb.setObjectName(u"Select_update_pb")
        self.Select_update_pb.setMinimumSize(QSize(30, 30))
        self.Select_update_pb.setMaximumSize(QSize(30, 30))

        self.horizontalLayout.addWidget(self.Select_update_pb)

        self.horizontalSpacer_4 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer_4)

        self.horizontalLayout.setStretch(2, 1)
        self.horizontalLayout.setStretch(3, 1)
        self.horizontalLayout.setStretch(6, 2)

        self.gridLayout_3.addWidget(self.widget, 0, 0, 1, 2)

        self.widget_2 = QWidget(self.scrollAreaWidgetContents)
        self.widget_2.setObjectName(u"widget_2")
        self.gridLayout_6 = QGridLayout(self.widget_2)
        self.gridLayout_6.setObjectName(u"gridLayout_6")
        self.label_5 = QLabel(self.widget_2)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setFont(font)

        self.gridLayout_6.addWidget(self.label_5, 2, 0, 1, 1)

        self.label_7 = QLabel(self.widget_2)
        self.label_7.setObjectName(u"label_7")
        self.label_7.setFont(font)

        self.gridLayout_6.addWidget(self.label_7, 1, 0, 1, 1)

        self.label_9 = QLabel(self.widget_2)
        self.label_9.setObjectName(u"label_9")
        self.label_9.setFont(font)

        self.gridLayout_6.addWidget(self.label_9, 0, 0, 1, 1)

        self.Select_search_le = QLineEdit(self.widget_2)
        self.Select_search_le.setObjectName(u"Select_search_le")
        self.Select_search_le.setFont(font)
        self.Select_search_le.setFrame(True)

        self.gridLayout_6.addWidget(self.Select_search_le, 6, 1, 1, 1)

        self.Select_tags_cbb = QComboBox(self.widget_2)
        self.Select_tags_cbb.setObjectName(u"Select_tags_cbb")
        self.Select_tags_cbb.setFont(font)
        self.Select_tags_cbb.setStyleSheet(u"")
        self.Select_tags_cbb.setEditable(True)

        self.gridLayout_6.addWidget(self.Select_tags_cbb, 5, 1, 1, 1)

        self.label_4 = QLabel(self.widget_2)
        self.label_4.setObjectName(u"label_4")
        self.label_4.setFont(font)

        self.gridLayout_6.addWidget(self.label_4, 3, 0, 1, 1)

        self.label_10 = QLabel(self.widget_2)
        self.label_10.setObjectName(u"label_10")
        self.label_10.setFont(font)

        self.gridLayout_6.addWidget(self.label_10, 5, 0, 1, 1)

        self.horizontalLayout_7 = QHBoxLayout()
        self.horizontalLayout_7.setSpacing(2)
        self.horizontalLayout_7.setObjectName(u"horizontalLayout_7")
        self.Select_date_cbb = QComboBox(self.widget_2)
        self.Select_date_cbb.addItem("")
        self.Select_date_cbb.addItem("")
        self.Select_date_cbb.addItem("")
        self.Select_date_cbb.addItem("")
        self.Select_date_cbb.addItem("")
        self.Select_date_cbb.setObjectName(u"Select_date_cbb")
        self.Select_date_cbb.setFont(font)
        self.Select_date_cbb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.Select_date_cbb.setStyleSheet(u"")
        self.Select_date_cbb.setEditable(False)

        self.horizontalLayout_7.addWidget(self.Select_date_cbb)

        self.Select_date_pb = QPushButton(self.widget_2)
        self.Select_date_pb.setObjectName(u"Select_date_pb")
        self.Select_date_pb.setFont(font)

        self.horizontalLayout_7.addWidget(self.Select_date_pb)

        self.horizontalLayout_7.setStretch(0, 1)

        self.gridLayout_6.addLayout(self.horizontalLayout_7, 1, 1, 1, 1)

        self.Select_id_cbb = QComboBox(self.widget_2)
        self.Select_id_cbb.setObjectName(u"Select_id_cbb")
        self.Select_id_cbb.setFont(font)
        self.Select_id_cbb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.Select_id_cbb.setStyleSheet(u"")
        self.Select_id_cbb.setEditable(True)

        self.gridLayout_6.addWidget(self.Select_id_cbb, 0, 1, 1, 1)

        self.Select_class_cbb = QComboBox(self.widget_2)
        self.Select_class_cbb.addItem("")
        self.Select_class_cbb.setObjectName(u"Select_class_cbb")
        self.Select_class_cbb.setFont(font)
        self.Select_class_cbb.setStyleSheet(u"")

        self.gridLayout_6.addWidget(self.Select_class_cbb, 3, 1, 1, 1)

        self.Select_dataset_cbb = QComboBox(self.widget_2)
        self.Select_dataset_cbb.addItem("")
        self.Select_dataset_cbb.addItem("")
        self.Select_dataset_cbb.addItem("")
        self.Select_dataset_cbb.addItem("")
        self.Select_dataset_cbb.setObjectName(u"Select_dataset_cbb")
        self.Select_dataset_cbb.setFont(font)
        self.Select_dataset_cbb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.Select_dataset_cbb.setStyleSheet(u"")

        self.gridLayout_6.addWidget(self.Select_dataset_cbb, 2, 1, 1, 1)

        self.label_6 = QLabel(self.widget_2)
        self.label_6.setObjectName(u"label_6")
        self.label_6.setFont(font)

        self.gridLayout_6.addWidget(self.label_6, 6, 0, 1, 1)

        self.label_8 = QLabel(self.widget_2)
        self.label_8.setObjectName(u"label_8")
        self.label_8.setFont(font)

        self.gridLayout_6.addWidget(self.label_8, 4, 0, 1, 1)

        self.Select_confusion_cbb = QComboBox(self.widget_2)
        self.Select_confusion_cbb.addItem("")
        self.Select_confusion_cbb.setObjectName(u"Select_confusion_cbb")
        self.Select_confusion_cbb.setFont(font)
        self.Select_confusion_cbb.setStyleSheet(u"")

        self.gridLayout_6.addWidget(self.Select_confusion_cbb, 4, 1, 1, 1)


        self.gridLayout_3.addWidget(self.widget_2, 1, 0, 1, 2)

        self.verticalSpacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout_3.addItem(self.verticalSpacer, 3, 0, 1, 2)

        self.widget_5 = QWidget(self.scrollAreaWidgetContents)
        self.widget_5.setObjectName(u"widget_5")
        self.horizontalLayout_5 = QHBoxLayout(self.widget_5)
        self.horizontalLayout_5.setSpacing(5)
        self.horizontalLayout_5.setObjectName(u"horizontalLayout_5")
        self.horizontalLayout_5.setContentsMargins(2, 2, 2, 2)
        self.Select_ops_cbb = QComboBox(self.widget_5)
        self.Select_ops_cbb.addItem("")
        self.Select_ops_cbb.addItem("")
        self.Select_ops_cbb.addItem("")
        self.Select_ops_cbb.addItem("")
        self.Select_ops_cbb.addItem("")
        self.Select_ops_cbb.setObjectName(u"Select_ops_cbb")
        self.Select_ops_cbb.setFont(font)
        self.Select_ops_cbb.setStyleSheet(u"")

        self.horizontalLayout_5.addWidget(self.Select_ops_cbb)

        self.Select_all_pb = QPushButton(self.widget_5)
        self.Select_all_pb.setObjectName(u"Select_all_pb")
        self.Select_all_pb.setMaximumSize(QSize(50, 16777215))
        self.Select_all_pb.setFont(font)

        self.horizontalLayout_5.addWidget(self.Select_all_pb)

        self.Select_batch_ops_pb = QPushButton(self.widget_5)
        self.Select_batch_ops_pb.setObjectName(u"Select_batch_ops_pb")
        self.Select_batch_ops_pb.setFont(font)

        self.horizontalLayout_5.addWidget(self.Select_batch_ops_pb)

        self.horizontalLayout_5.setStretch(0, 1)

        self.gridLayout_3.addWidget(self.widget_5, 2, 0, 1, 2)

        self.scrollArea.setWidget(self.scrollAreaWidgetContents)

        self.gridLayout_8.addWidget(self.scrollArea, 0, 0, 1, 1)

        self.Select_image_splitter.addWidget(self.Sift_gb)

        self.gridLayout_4.addWidget(self.Select_image_splitter, 0, 0, 1, 1)


        self.gridLayout_11.addWidget(self.Sift_f, 0, 0, 1, 1)

        self.Output_tw.addTab(self.sift_images_t, "")
        self.Output_t = QWidget()
        self.Output_t.setObjectName(u"Output_t")
        self.gridLayout_9 = QGridLayout(self.Output_t)
        self.gridLayout_9.setObjectName(u"gridLayout_9")
        self.gridLayout_9.setContentsMargins(0, 0, 0, 0)
        self.frame = QFrame(self.Output_t)
        self.frame.setObjectName(u"frame")
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout_14 = QGridLayout(self.frame)
        self.gridLayout_14.setSpacing(0)
        self.gridLayout_14.setObjectName(u"gridLayout_14")
        self.gridLayout_14.setContentsMargins(0, 0, 0, 0)
        self.Tip_te = QTextEdit(self.frame)
        self.Tip_te.setObjectName(u"Tip_te")
        font1 = QFont()
        font1.setFamilies([u"Arial"])
        font1.setPointSize(9)
        self.Tip_te.setFont(font1)
        self.Tip_te.setStyleSheet(u"")
        self.Tip_te.setReadOnly(True)

        self.gridLayout_14.addWidget(self.Tip_te, 0, 0, 1, 1)


        self.gridLayout_9.addWidget(self.frame, 0, 0, 1, 1)

        self.Output_tw.addTab(self.Output_t, "")
        self.Train_output_t = QWidget()
        self.Train_output_t.setObjectName(u"Train_output_t")
        self.gridLayout_10 = QGridLayout(self.Train_output_t)
        self.gridLayout_10.setObjectName(u"gridLayout_10")
        self.gridLayout_10.setHorizontalSpacing(0)
        self.gridLayout_10.setContentsMargins(0, 0, 0, 0)
        self.frame_3 = QFrame(self.Train_output_t)
        self.frame_3.setObjectName(u"frame_3")
        self.frame_3.setStyleSheet(u"")
        self.frame_3.setFrameShape(QFrame.Shape.Panel)
        self.frame_3.setFrameShadow(QFrame.Shadow.Raised)
        self.verticalLayout_2 = QVBoxLayout(self.frame_3)
        self.verticalLayout_2.setSpacing(0)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(2, 2, 2, 2)
        self.Run_mes_te = QTextEdit(self.frame_3)
        self.Run_mes_te.setObjectName(u"Run_mes_te")
        self.Run_mes_te.setFont(font1)
        self.Run_mes_te.setStyleSheet(u"")
        self.Run_mes_te.setReadOnly(True)

        self.verticalLayout_2.addWidget(self.Run_mes_te)

        self.Batch_mes_le = QLineEdit(self.frame_3)
        self.Batch_mes_le.setObjectName(u"Batch_mes_le")
        self.Batch_mes_le.setFont(font)
        self.Batch_mes_le.setStyleSheet(u"")
        self.Batch_mes_le.setReadOnly(True)

        self.verticalLayout_2.addWidget(self.Batch_mes_le)


        self.gridLayout_10.addWidget(self.frame_3, 0, 0, 1, 1)

        self.Output_tw.addTab(self.Train_output_t, "")
        self.Show_output_splitter.addWidget(self.Output_tw)

        self.gridLayout_12.addWidget(self.Show_output_splitter, 0, 0, 1, 1)


        self.gridLayout_5.addWidget(self.Main_f, 2, 0, 1, 1)

        self.Handle_buttons_f = QFrame(self.centralwidget)
        self.Handle_buttons_f.setObjectName(u"Handle_buttons_f")
        self.Handle_buttons_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Handle_buttons_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Handle_buttons_layout = QHBoxLayout(self.Handle_buttons_f)
        self.Handle_buttons_layout.setSpacing(2)
        self.Handle_buttons_layout.setObjectName(u"Handle_buttons_layout")
        self.Handle_buttons_layout.setContentsMargins(0, 0, 0, 0)
        self.Train_pb = QPushButton(self.Handle_buttons_f)
        self.Train_pb.setObjectName(u"Train_pb")
        self.Train_pb.setMinimumSize(QSize(50, 35))
        self.Train_pb.setMaximumSize(QSize(50, 35))

        self.Handle_buttons_layout.addWidget(self.Train_pb)

        self.Val_pb = QPushButton(self.Handle_buttons_f)
        self.Val_pb.setObjectName(u"Val_pb")
        self.Val_pb.setMinimumSize(QSize(50, 35))
        self.Val_pb.setMaximumSize(QSize(50, 35))

        self.Handle_buttons_layout.addWidget(self.Val_pb)

        self.Predict_pb = QPushButton(self.Handle_buttons_f)
        self.Predict_pb.setObjectName(u"Predict_pb")
        self.Predict_pb.setMinimumSize(QSize(50, 35))
        self.Predict_pb.setMaximumSize(QSize(50, 35))

        self.Handle_buttons_layout.addWidget(self.Predict_pb)

        self.Export_pb = QPushButton(self.Handle_buttons_f)
        self.Export_pb.setObjectName(u"Export_pb")
        self.Export_pb.setMinimumSize(QSize(50, 35))
        self.Export_pb.setMaximumSize(QSize(50, 35))

        self.Handle_buttons_layout.addWidget(self.Export_pb)

        self.horizontalSpacer_2 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Handle_buttons_layout.addItem(self.horizontalSpacer_2)


        self.gridLayout_5.addWidget(self.Handle_buttons_f, 1, 0, 1, 1)

        MainWindow.setCentralWidget(self.centralwidget)
        self.statusbar = QStatusBar(MainWindow)
        self.statusbar.setObjectName(u"statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)

        self.tabWidget.setCurrentIndex(2)
        self.Output_tw.setCurrentIndex(1)


        QMetaObject.connectSlotsByName(MainWindow)
    # setupUi

    def retranslateUi(self, MainWindow):
        MainWindow.setWindowTitle(QCoreApplication.translate("MainWindow", u"MainWindow", None))
        self.Menu_new_project_a.setText(QCoreApplication.translate("MainWindow", u"\u9879\u76ee", None))
#if QT_CONFIG(shortcut)
        self.Menu_new_project_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+N", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_open_project_a.setText(QCoreApplication.translate("MainWindow", u"\u9879\u76ee", None))
#if QT_CONFIG(shortcut)
        self.Menu_open_project_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+O", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_save_a.setText(QCoreApplication.translate("MainWindow", u"\u4fdd\u5b58", None))
#if QT_CONFIG(shortcut)
        self.Menu_save_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+S", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_save_as_a.setText(QCoreApplication.translate("MainWindow", u"\u53e6\u5b58\u4e3a", None))
#if QT_CONFIG(shortcut)
        self.Menu_save_as_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+Alt+S", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_exit_a.setText(QCoreApplication.translate("MainWindow", u"\u9000\u51fa", None))
#if QT_CONFIG(shortcut)
        self.Menu_exit_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+T", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_back_start_a.setText(QCoreApplication.translate("MainWindow", u"\u8fd4\u56de\u5f00\u59cb\u754c\u9762", None))
#if QT_CONFIG(shortcut)
        self.Menu_back_start_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+M", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_show_allargs_a.setText(QCoreApplication.translate("MainWindow", u"\u66f4\u591a\u53c2\u6570", None))
#if QT_CONFIG(tooltip)
        self.Menu_show_allargs_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u66f4\u591a\u53c2\u6570", None))
#endif // QT_CONFIG(tooltip)
        self.Menu_show_output_a.setText(QCoreApplication.translate("MainWindow", u"\u8f93\u51fa\u4fe1\u606f\u663e\u793a\u5668", None))
        self.Menu_show_output_a.setIconText(QCoreApplication.translate("MainWindow", u"\u6742\u9879\u663e\u793a\u5668", None))
#if QT_CONFIG(tooltip)
        self.Menu_show_output_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u663e\u793a", None))
#endif // QT_CONFIG(tooltip)
        self.Menu_new_experiment_a.setText(QCoreApplication.translate("MainWindow", u"\u5b9e\u9a8c", None))
#if QT_CONFIG(tooltip)
        self.Menu_new_experiment_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u65b0\u5efa\u5b9e\u9a8c", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(shortcut)
        self.Menu_new_experiment_a.setShortcut(QCoreApplication.translate("MainWindow", u"Ctrl+E", None))
#endif // QT_CONFIG(shortcut)
        self.Menu_open_experiment_a.setText(QCoreApplication.translate("MainWindow", u"\u5b9e\u9a8c", None))
#if QT_CONFIG(tooltip)
        self.Menu_open_experiment_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u6253\u5f00\u5b9e\u9a8c", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(shortcut)
        self.Menu_open_experiment_a.setShortcut(QCoreApplication.translate("MainWindow", u"Shift+E", None))
#endif // QT_CONFIG(shortcut)
        self.Show_sift_image_a.setText(QCoreApplication.translate("MainWindow", u"\u56fe\u50cf\u7b5b\u9009\u5668", None))
#if QT_CONFIG(tooltip)
        self.Show_sift_image_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u663e\u793a", None))
#endif // QT_CONFIG(tooltip)
        self.Cfgs_init_a.setText(QCoreApplication.translate("MainWindow", u"\u53c2\u6570\u521d\u59cb\u5316", None))
#if QT_CONFIG(tooltip)
        self.Cfgs_init_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u521d\u59cb\u5316", None))
#endif // QT_CONFIG(tooltip)
        self.Load_dataset_a.setText(QCoreApplication.translate("MainWindow", u"\u52a0\u8f7d", None))
#if QT_CONFIG(tooltip)
        self.Load_dataset_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u52a0\u8f7d", None))
#endif // QT_CONFIG(tooltip)
        self.Create_dataset_a.setText(QCoreApplication.translate("MainWindow", u"\u751f\u6210", None))
#if QT_CONFIG(tooltip)
        self.Create_dataset_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u751f\u6210", None))
#endif // QT_CONFIG(tooltip)
        self.Load_zip_a.setText(QCoreApplication.translate("MainWindow", u"\u5bfc\u5165\u538b\u7f29\u5305", None))
#if QT_CONFIG(tooltip)
        self.Load_zip_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u5bfc\u5165\u538b\u7f29\u5305", None))
#endif // QT_CONFIG(tooltip)
        self.Load_model_a.setText(QCoreApplication.translate("MainWindow", u"\u8bad\u7ec3\u6a21\u578b", None))
#if QT_CONFIG(tooltip)
        self.Load_model_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u52a0\u8f7d\u8bad\u7ec3\u6a21\u578b", None))
#endif // QT_CONFIG(tooltip)
        self.Add_no_labels_a.setText(QCoreApplication.translate("MainWindow", u"\u6dfb\u52a0", None))
#if QT_CONFIG(tooltip)
        self.Add_no_labels_a.setToolTip(QCoreApplication.translate("MainWindow", u"\u6dfb\u52a0\u672a\u6807\u6ce8\u6570\u636e", None))
#endif // QT_CONFIG(tooltip)
        self.Voc_to_yolo_a.setText(QCoreApplication.translate("MainWindow", u"VOC\u8f6cYOLO", None))
#if QT_CONFIG(tooltip)
        self.Voc_to_yolo_a.setToolTip(QCoreApplication.translate("MainWindow", u"voc to yolo", None))
#endif // QT_CONFIG(tooltip)
        self.Coco_to_yolo_a.setText(QCoreApplication.translate("MainWindow", u"COCO\u8f6cYOLO", None))
#if QT_CONFIG(tooltip)
        self.Coco_to_yolo_a.setToolTip(QCoreApplication.translate("MainWindow", u"coco to yolo", None))
#endif // QT_CONFIG(tooltip)
        self.Png_to_yolo_a.setText(QCoreApplication.translate("MainWindow", u"PNG\u8f6cYOLO", None))
        self.Style_cute_a.setText(QCoreApplication.translate("MainWindow", u"cute", None))
        self.Style_technology_a.setText(QCoreApplication.translate("MainWindow", u"technology", None))
        self.Logo_l.setText("")
        self.Title_l.setText(QCoreApplication.translate("MainWindow", u"title_this_app", None))
        self.More_pb.setText("")
        self.Min_pb.setText("")
        self.Max_pb.setText("")
        self.Restore_pb.setText("")
        self.Close_pb.setText("")
        self.Panel_title_experiment_l.setText(QCoreApplication.translate("MainWindow", u"\u5b9e\u9a8c\u9762\u677f", None))
        self.Panel_experiments_add_pb.setText(QCoreApplication.translate("MainWindow", u"+", None))
        self.Panel_experiments_sub_pb.setText(QCoreApplication.translate("MainWindow", u"-", None))
        self.Panel_experiments_close_pb.setText(QCoreApplication.translate("MainWindow", u"x", None))
        self.Experimen_desc_l.setText("")
#if QT_CONFIG(tooltip)
        self.Tool_paint_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u5141\u8bb8\u6807\u6ce8", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_paint_pb.setText(QCoreApplication.translate("MainWindow", u"\u6807\u6ce8", None))
#if QT_CONFIG(tooltip)
        self.Tool_pencil_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u6d82\u62b9\u7ed8\u5236\uff08\u5206\u5272\uff09", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_pencil_pb.setText(QCoreApplication.translate("MainWindow", u"\u94c5\u7b14", None))
#if QT_CONFIG(tooltip)
        self.Tool_pen_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u70b9\u7ebf\u7ed8\u5236", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_pen_pb.setText(QCoreApplication.translate("MainWindow", u"\u94a2\u7b14", None))
#if QT_CONFIG(tooltip)
        self.Tool_fast_select_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u5feb\u901f\u6807\u6ce8\u7b97\u6cd5", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_fast_select_pb.setText(QCoreApplication.translate("MainWindow", u"\u5feb\u901f\u9009\u62e9", None))
#if QT_CONFIG(tooltip)
        self.Tool_levels_augment_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u8272\u9636\u589e\u5f3a\u56fe\u50cf", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_levels_augment_pb.setText(QCoreApplication.translate("MainWindow", u"\u8272\u9636", None))
#if QT_CONFIG(tooltip)
        self.Tool_show_pred_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u663e\u793a\u9884\u6d4b\u6807\u7b7e", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_show_pred_pb.setText(QCoreApplication.translate("MainWindow", u"P", None))
#if QT_CONFIG(tooltip)
        self.Tool_show_true_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u663e\u793a\u771f\u5b9e\u6807\u7b7e", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_show_true_pb.setText(QCoreApplication.translate("MainWindow", u"T", None))
#if QT_CONFIG(tooltip)
        self.Tool_pred_to_true_pb.setToolTip(QCoreApplication.translate("MainWindow", u"\u9884\u6d4b\u6807\u7b7e\u8f6c\u771f\u5b9e\u6807\u7b7e", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_pred_to_true_pb.setText(QCoreApplication.translate("MainWindow", u"P->T", None))
        self.Tool_train_rb.setText(QCoreApplication.translate("MainWindow", u"train", None))
        self.Tool_val_rb.setText(QCoreApplication.translate("MainWindow", u"val", None))
        self.Tool_no_label_rb.setText(QCoreApplication.translate("MainWindow", u"no_label", None))
        self.Panel_title_results_l.setText(QCoreApplication.translate("MainWindow", u"\u6307\u6807\u9762\u677f", None))
        self.Panel_results_close_pb.setText(QCoreApplication.translate("MainWindow", u"x", None))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.Loss_tab), QCoreApplication.translate("MainWindow", u"loss", None))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.PR_tab), QCoreApplication.translate("MainWindow", u"PR", None))
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.Map_tab), QCoreApplication.translate("MainWindow", u"map", None))
        self.Sift_gb.setTitle(QCoreApplication.translate("MainWindow", u"\u7b5b\u9009", None))
        self.label_3.setText(QCoreApplication.translate("MainWindow", u"\u5e8f\u53f7\uff1a", None))
#if QT_CONFIG(tooltip)
        self.Image_num_cbb.setToolTip(QCoreApplication.translate("MainWindow", u"<html><head/><body><p>\u6307\u5b9a\u65e5\u671f\u683c\u5f0f\uff1aYYYY-MM-DD</p></body></html>", None))
#endif // QT_CONFIG(tooltip)
        self.label.setText(QCoreApplication.translate("MainWindow", u"   /", None))
#if QT_CONFIG(tooltip)
        self.Image_total_l.setToolTip("")
#endif // QT_CONFIG(tooltip)
        self.Image_total_l.setText(QCoreApplication.translate("MainWindow", u"nn", None))
        self.Select_reset_pb.setText(QCoreApplication.translate("MainWindow", u"\u91cd\u7f6e", None))
        self.Select_update_pb.setText(QCoreApplication.translate("MainWindow", u"\u21ba", None))
        self.label_5.setText(QCoreApplication.translate("MainWindow", u"\u6570\u636e\u96c6\uff1a", None))
        self.label_7.setText(QCoreApplication.translate("MainWindow", u"\u65f6\u95f4\uff1a", None))
        self.label_9.setText(QCoreApplication.translate("MainWindow", u"id\uff1a", None))
        self.Select_search_le.setInputMask("")
        self.label_4.setText(QCoreApplication.translate("MainWindow", u"\u79cd\u7c7b\uff1a", None))
        self.label_10.setText(QCoreApplication.translate("MainWindow", u"\u6807\u7b7e\uff1a", None))
        self.Select_date_cbb.setItemText(0, QCoreApplication.translate("MainWindow", u"\u6240\u6709\u65e5\u671f", None))
        self.Select_date_cbb.setItemText(1, QCoreApplication.translate("MainWindow", u"\u4eca\u65e5", None))
        self.Select_date_cbb.setItemText(2, QCoreApplication.translate("MainWindow", u"\u672c\u5468", None))
        self.Select_date_cbb.setItemText(3, QCoreApplication.translate("MainWindow", u"\u672c\u6708", None))
        self.Select_date_cbb.setItemText(4, QCoreApplication.translate("MainWindow", u"\u4eca\u5e74", None))

#if QT_CONFIG(tooltip)
        self.Select_date_cbb.setToolTip(QCoreApplication.translate("MainWindow", u"<html><head/><body><p>\u6307\u5b9a\u65e5\u671f\u683c\u5f0f\uff1aYYYY-MM-DD</p></body></html>", None))
#endif // QT_CONFIG(tooltip)
        self.Select_date_pb.setText(QCoreApplication.translate("MainWindow", u"\u6307\u5b9a\u65e5\u671f", None))
#if QT_CONFIG(tooltip)
        self.Select_id_cbb.setToolTip(QCoreApplication.translate("MainWindow", u"<html><head/><body><p>\u6307\u5b9a\u65e5\u671f\u683c\u5f0f\uff1aYYYY-MM-DD</p></body></html>", None))
#endif // QT_CONFIG(tooltip)
        self.Select_class_cbb.setItemText(0, QCoreApplication.translate("MainWindow", u"all", None))

        self.Select_dataset_cbb.setItemText(0, QCoreApplication.translate("MainWindow", u"\u603b\u6837\u672c\u96c6", None))
        self.Select_dataset_cbb.setItemText(1, QCoreApplication.translate("MainWindow", u"\u8bad\u7ec3\u96c6", None))
        self.Select_dataset_cbb.setItemText(2, QCoreApplication.translate("MainWindow", u"\u9a8c\u8bc1\u96c6", None))
        self.Select_dataset_cbb.setItemText(3, QCoreApplication.translate("MainWindow", u"\u672a\u6807\u6ce8\u96c6", None))

        self.label_6.setText(QCoreApplication.translate("MainWindow", u"\u641c\u7d22\uff1a", None))
        self.label_8.setText(QCoreApplication.translate("MainWindow", u"\u6df7\u6dc6\u77e9\u9635\uff1a", None))
        self.Select_confusion_cbb.setItemText(0, QCoreApplication.translate("MainWindow", u"all", None))

        self.Select_ops_cbb.setItemText(0, QCoreApplication.translate("MainWindow", u"\u5220\u9664", None))
        self.Select_ops_cbb.setItemText(1, QCoreApplication.translate("MainWindow", u"\u8f6c\u8bad\u7ec3\u96c6", None))
        self.Select_ops_cbb.setItemText(2, QCoreApplication.translate("MainWindow", u"\u8f6c\u9a8c\u8bc1\u96c6", None))
        self.Select_ops_cbb.setItemText(3, QCoreApplication.translate("MainWindow", u"\u8f6c\u672a\u6807\u6ce8\u96c6", None))
        self.Select_ops_cbb.setItemText(4, QCoreApplication.translate("MainWindow", u"\u8bbe\u7f6e\u6807\u7b7e", None))

        self.Select_all_pb.setText(QCoreApplication.translate("MainWindow", u"\u5168\u9009", None))
        self.Select_batch_ops_pb.setText(QCoreApplication.translate("MainWindow", u"\u6279\u91cf\u6267\u884c", None))
        self.Output_tw.setTabText(self.Output_tw.indexOf(self.sift_images_t), QCoreApplication.translate("MainWindow", u"\u56fe\u50cf", None))
        self.Output_tw.setTabText(self.Output_tw.indexOf(self.Output_t), QCoreApplication.translate("MainWindow", u"\u8f93\u51fa", None))
        self.Output_tw.setTabText(self.Output_tw.indexOf(self.Train_output_t), QCoreApplication.translate("MainWindow", u"\u8bad\u7ec3\u4fe1\u606f", None))
        self.Train_pb.setText(QCoreApplication.translate("MainWindow", u"\u8bad\u7ec3", None))
        self.Val_pb.setText(QCoreApplication.translate("MainWindow", u"\u9a8c\u8bc1", None))
        self.Predict_pb.setText(QCoreApplication.translate("MainWindow", u"\u9884\u6d4b", None))
        self.Export_pb.setText(QCoreApplication.translate("MainWindow", u"\u5bfc\u51fa", None))
    # retranslateUi

