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
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QSpacerItem, QSplitter,
    QTabWidget, QVBoxLayout, QWidget)

class Ui_TrainPanel(object):
    def setupUi(self, TrainPanel):
        if not TrainPanel.objectName():
            TrainPanel.setObjectName(u"TrainPanel")
        TrainPanel.resize(300, 400)
        self.TrainPanel_layout = QVBoxLayout(TrainPanel)
        self.TrainPanel_layout.setSpacing(0)
        self.TrainPanel_layout.setObjectName(u"TrainPanel_layout")
        self.TrainPanel_layout.setContentsMargins(0, 0, 0, 0)
        self.Train_title_f = QFrame(TrainPanel)
        self.Train_title_f.setObjectName(u"Train_title_f")
        self.Train_title_f.setMaximumSize(QSize(16777215, 25))
        self.Train_title_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Train_title_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Train_title_layout = QHBoxLayout(self.Train_title_f)
        self.Train_title_layout.setObjectName(u"Train_title_layout")
        self.Train_title_layout.setContentsMargins(5, 0, 0, 0)
        self.Train_title_l = QLabel(self.Train_title_f)
        self.Train_title_l.setObjectName(u"Train_title_l")

        self.Train_title_layout.addWidget(self.Train_title_l)

        self.Train_title_spacer = QSpacerItem(22, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Train_title_layout.addItem(self.Train_title_spacer)

        self.Train_close_pb = QPushButton(self.Train_title_f)
        self.Train_close_pb.setObjectName(u"Train_close_pb")
        self.Train_close_pb.setMinimumSize(QSize(25, 25))
        self.Train_close_pb.setMaximumSize(QSize(25, 25))

        self.Train_title_layout.addWidget(self.Train_close_pb)


        self.TrainPanel_layout.addWidget(self.Train_title_f)

        self.Train_splitter = QSplitter(TrainPanel)
        self.Train_splitter.setObjectName(u"Train_splitter")
        self.Train_splitter.setOrientation(Qt.Orientation.Vertical)
        self.Metrics_tw = QTabWidget(self.Train_splitter)
        self.Metrics_tw.setObjectName(u"Metrics_tw")
        self.Loss_tab = QWidget()
        self.Loss_tab.setObjectName(u"Loss_tab")
        self.Metrics_tw.addTab(self.Loss_tab, "")
        self.PR_tab = QWidget()
        self.PR_tab.setObjectName(u"PR_tab")
        self.Metrics_tw.addTab(self.PR_tab, "")
        self.Map_tab = QWidget()
        self.Map_tab.setObjectName(u"Map_tab")
        self.Metrics_tw.addTab(self.Map_tab, "")
        self.Train_splitter.addWidget(self.Metrics_tw)
        self.Show_confusion_f = QFrame(self.Train_splitter)
        self.Show_confusion_f.setObjectName(u"Show_confusion_f")
        self.Show_confusion_f.setFrameShape(QFrame.Shape.Box)
        self.Show_confusion_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Train_splitter.addWidget(self.Show_confusion_f)

        self.TrainPanel_layout.addWidget(self.Train_splitter)


        self.retranslateUi(TrainPanel)

        self.Metrics_tw.setCurrentIndex(0)


        QMetaObject.connectSlotsByName(TrainPanel)
    # setupUi

    def retranslateUi(self, TrainPanel):
        self.Train_title_l.setText(QCoreApplication.translate("TrainPanel", u"\u6307\u6807\u9762\u677f", None))
        self.Train_close_pb.setText(QCoreApplication.translate("TrainPanel", u"x", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.Loss_tab), QCoreApplication.translate("TrainPanel", u"loss", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.PR_tab), QCoreApplication.translate("TrainPanel", u"PR", None))
        self.Metrics_tw.setTabText(self.Metrics_tw.indexOf(self.Map_tab), QCoreApplication.translate("TrainPanel", u"map", None))
        pass
    # retranslateUi

