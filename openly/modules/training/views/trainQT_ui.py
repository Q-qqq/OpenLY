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
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QPushButton,
    QSizePolicy, QSpacerItem, QSplitter, QTabWidget,
    QVBoxLayout, QWidget)

class Ui_TrainPanel(object):
    def setupUi(self, TrainPanel):
        if not TrainPanel.objectName():
            TrainPanel.setObjectName(u"TrainPanel")
        TrainPanel.resize(338, 617)
        self.verticalLayout = QVBoxLayout(TrainPanel)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.Train_title_f = QFrame(TrainPanel)
        self.Train_title_f.setObjectName(u"Train_title_f")
        self.Train_title_f.setMaximumSize(QSize(16777215, 25))
        self.Train_title_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Train_title_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Train_title_layout = QHBoxLayout(self.Train_title_f)
        self.Train_title_layout.setObjectName(u"Train_title_layout")
        self.Train_title_layout.setContentsMargins(5, 0, 0, 0)
        self.Train_title_spacer = QSpacerItem(22, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Train_title_layout.addItem(self.Train_title_spacer)

        self.Train_close_pb = QPushButton(self.Train_title_f)
        self.Train_close_pb.setObjectName(u"Train_close_pb")
        self.Train_close_pb.setMinimumSize(QSize(25, 25))
        self.Train_close_pb.setMaximumSize(QSize(25, 25))

        self.Train_title_layout.addWidget(self.Train_close_pb)


        self.verticalLayout.addWidget(self.Train_title_f)

        self.frame = QFrame(TrainPanel)
        self.frame.setObjectName(u"frame")
        self.frame.setMinimumSize(QSize(0, 40))
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout = QHBoxLayout(self.frame)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.Train_pb = QPushButton(self.frame)
        self.Train_pb.setObjectName(u"Train_pb")
        self.Train_pb.setMinimumSize(QSize(0, 30))

        self.horizontalLayout.addWidget(self.Train_pb)

        self.Val_pb = QPushButton(self.frame)
        self.Val_pb.setObjectName(u"Val_pb")
        self.Val_pb.setMinimumSize(QSize(0, 30))

        self.horizontalLayout.addWidget(self.Val_pb)

        self.Predict_pb = QPushButton(self.frame)
        self.Predict_pb.setObjectName(u"Predict_pb")
        self.Predict_pb.setMinimumSize(QSize(0, 30))

        self.horizontalLayout.addWidget(self.Predict_pb)

        self.Export_pb = QPushButton(self.frame)
        self.Export_pb.setObjectName(u"Export_pb")
        self.Export_pb.setMinimumSize(QSize(0, 30))

        self.horizontalLayout.addWidget(self.Export_pb)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer)


        self.verticalLayout.addWidget(self.frame)

        self.splitter = QSplitter(TrainPanel)
        self.splitter.setObjectName(u"splitter")
        self.splitter.setOrientation(Qt.Orientation.Vertical)
        self.Metrics_tw = QTabWidget(self.splitter)
        self.Metrics_tw.setObjectName(u"Metrics_tw")
        self.Loss_tab = QWidget()
        self.Loss_tab.setObjectName(u"Loss_tab")
        self.Metrics_tw.addTab(self.Loss_tab, "")
        self.Precision_tab = QWidget()
        self.Precision_tab.setObjectName(u"Precision_tab")
        self.Metrics_tw.addTab(self.Precision_tab, "")
        self.Recall_tab = QWidget()
        self.Recall_tab.setObjectName(u"Recall_tab")
        self.Metrics_tw.addTab(self.Recall_tab, "")
        self.Map_tab = QWidget()
        self.Map_tab.setObjectName(u"Map_tab")
        self.Metrics_tw.addTab(self.Map_tab, "")
        self.splitter.addWidget(self.Metrics_tw)
        self.Show_confusion_f = QFrame(self.splitter)
        self.Show_confusion_f.setObjectName(u"Show_confusion_f")
        self.Show_confusion_f.setFrameShape(QFrame.Shape.Box)
        self.Show_confusion_f.setFrameShadow(QFrame.Shadow.Raised)
        self.splitter.addWidget(self.Show_confusion_f)

        self.verticalLayout.addWidget(self.splitter)


        self.retranslateUi(TrainPanel)

        self.Metrics_tw.setCurrentIndex(0)


        QMetaObject.connectSlotsByName(TrainPanel)
    # setupUi

    def retranslateUi(self, TrainPanel):
        self.Train_close_pb.setText(QCoreApplication.translate("TrainPanel", u"x", None))
        self.Train_pb.setText(QCoreApplication.translate("TrainPanel", u"\u8bad\u7ec3", None))
        self.Val_pb.setText(QCoreApplication.translate("TrainPanel", u"\u9a8c\u8bc1", None))
        self.Predict_pb.setText(QCoreApplication.translate("TrainPanel", u"\u9884\u6d4b", None))
        self.Export_pb.setText(QCoreApplication.translate("TrainPanel", u"\u5bfc\u51fa", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.Loss_tab), QCoreApplication.translate("TrainPanel", u"loss", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.Precision_tab), QCoreApplication.translate("TrainPanel", u"precision", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.Recall_tab), QCoreApplication.translate("TrainPanel", u"recall", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.Map_tab), QCoreApplication.translate("TrainPanel", u"map", None))
        pass
    # retranslateUi

