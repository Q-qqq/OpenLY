# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'experimentQT.ui'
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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QHBoxLayout, QLabel,
    QListView, QPushButton, QSizePolicy, QVBoxLayout,
    QWidget)

class Ui_Experiment(object):
    def setupUi(self, Experiment):
        if not Experiment.objectName():
            Experiment.setObjectName(u"Experiment")
        Experiment.resize(300, 400)
        self.root_layout = QVBoxLayout(Experiment)
        self.root_layout.setSpacing(5)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.experiments_lv = QListView(Experiment)
        self.experiments_lv.setObjectName(u"experiments_lv")
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(10)
        self.experiments_lv.setFont(font)
        self.experiments_lv.setSpacing(5)
        self.experiments_lv.setEditTriggers(QAbstractItemView.DoubleClicked)
        self.experiments_lv.setContextMenuPolicy(Qt.CustomContextMenu)

        self.root_layout.addWidget(self.experiments_lv)

        self.desc_l = QLabel(Experiment)
        self.desc_l.setObjectName(u"desc_l")
        self.desc_l.setFont(font)
        self.desc_l.setWordWrap(True)
        self.desc_l.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.desc_l.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.root_layout.addWidget(self.desc_l)

        self.btn_layout = QHBoxLayout()
        self.btn_layout.setObjectName(u"btn_layout")
        self.add_pb = QPushButton(Experiment)
        self.add_pb.setObjectName(u"add_pb")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sizePolicy.setHorizontalStretch(1)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.add_pb.sizePolicy().hasHeightForWidth())
        self.add_pb.setSizePolicy(sizePolicy)
        self.add_pb.setMinimumSize(QSize(0, 28))
        self.add_pb.setMaximumSize(QSize(16777215, 28))
        self.add_pb.setFont(font)

        self.btn_layout.addWidget(self.add_pb)


        self.root_layout.addLayout(self.btn_layout)


        self.retranslateUi(Experiment)

        QMetaObject.connectSlotsByName(Experiment)
    # setupUi

    def retranslateUi(self, Experiment):
        Experiment.setWindowTitle(QCoreApplication.translate("Experiment", u"\u5b9e\u9a8c\u5217\u8868", None))
        self.desc_l.setText(QCoreApplication.translate("Experiment", u"\u9009\u62e9\u5b9e\u9a8c\u67e5\u770b\u8be6\u60c5", None))
#if QT_CONFIG(tooltip)
        self.desc_l.setToolTip(QCoreApplication.translate("Experiment", u"\u53cc\u51fb\u7f16\u8f91\u63cf\u8ff0", None))
#endif // QT_CONFIG(tooltip)
        self.add_pb.setText(QCoreApplication.translate("Experiment", u"\uff0b \u65b0\u5efa", None))
    # retranslateUi

