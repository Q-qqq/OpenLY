# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'startQT.ui'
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
from PySide6.QtWidgets import (QApplication, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPushButton, QSizePolicy, QSpacerItem, QSplitter,
    QWidget)

class Ui_Form(object):
    def setupUi(self, Form):
        if not Form.objectName():
            Form.setObjectName(u"Form")
        Form.setWindowModality(Qt.WindowModality.WindowModal)
        Form.resize(943, 555)
        Form.setStyleSheet(u"")
        self.gridLayout_3 = QGridLayout(Form)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.splitter = QSplitter(Form)
        self.splitter.setObjectName(u"splitter")
        self.splitter.setOrientation(Qt.Orientation.Horizontal)
        self.Projs_lw = QListWidget(self.splitter)
        self.Projs_lw.setObjectName(u"Projs_lw")
        font = QFont()
        font.setFamilies([u"\u5b8b\u4f53"])
        font.setPointSize(14)
        self.Projs_lw.setFont(font)
        self.Projs_lw.setStyleSheet(u"")
        self.Projs_lw.setFrameShape(QFrame.Shape.StyledPanel)
        self.splitter.addWidget(self.Projs_lw)
        self.frame = QFrame(self.splitter)
        self.frame.setObjectName(u"frame")
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout = QGridLayout(self.frame)
        self.gridLayout.setSpacing(20)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(20, 100, -1, 40)
        self.label_2 = QLabel(self.frame)
        self.label_2.setObjectName(u"label_2")
        font1 = QFont()
        font1.setFamilies([u"\u9ed1\u4f53"])
        font1.setPointSize(36)
        self.label_2.setFont(font1)

        self.gridLayout.addWidget(self.label_2, 0, 0, 1, 1)

        self.verticalSpacer_2 = QSpacerItem(20, 5, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer_2, 1, 0, 1, 1)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setSpacing(0)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.label_3 = QLabel(self.frame)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setMaximumSize(QSize(16777215, 16777215))
        font2 = QFont()
        font2.setFamilies([u"\u5b8b\u4f53"])
        font2.setPointSize(12)
        self.label_3.setFont(font2)

        self.horizontalLayout_2.addWidget(self.label_3)

        self.Proj_dir_le = QLineEdit(self.frame)
        self.Proj_dir_le.setObjectName(u"Proj_dir_le")
        self.Proj_dir_le.setFont(font2)
        self.Proj_dir_le.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.Proj_dir_le)

        self.Browse_proj_dir_pb = QPushButton(self.frame)
        self.Browse_proj_dir_pb.setObjectName(u"Browse_proj_dir_pb")
        self.Browse_proj_dir_pb.setMaximumSize(QSize(40, 16777215))
        font3 = QFont()
        font3.setFamilies([u"\u5b8b\u4f53"])
        font3.setPointSize(9)
        self.Browse_proj_dir_pb.setFont(font3)
        self.Browse_proj_dir_pb.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.Browse_proj_dir_pb)

        self.horizontalLayout_2.setStretch(1, 7)
        self.horizontalLayout_2.setStretch(2, 3)

        self.gridLayout.addLayout(self.horizontalLayout_2, 2, 0, 1, 1)

        self.horizontalLayout_3 = QHBoxLayout()
        self.horizontalLayout_3.setSpacing(0)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.label = QLabel(self.frame)
        self.label.setObjectName(u"label")
        self.label.setFont(font2)

        self.horizontalLayout_3.addWidget(self.label)

        self.Proj_name_le = QLineEdit(self.frame)
        self.Proj_name_le.setObjectName(u"Proj_name_le")
        self.Proj_name_le.setFont(font2)
        self.Proj_name_le.setStyleSheet(u"")

        self.horizontalLayout_3.addWidget(self.Proj_name_le)


        self.gridLayout.addLayout(self.horizontalLayout_3, 3, 0, 1, 1)

        self.verticalSpacer = QSpacerItem(504, 171, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer, 4, 0, 1, 3)

        self.horizontalSpacer = QSpacerItem(397, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 5, 0, 1, 1)

        self.Create_proj_pb = QPushButton(self.frame)
        self.Create_proj_pb.setObjectName(u"Create_proj_pb")
        self.Create_proj_pb.setMaximumSize(QSize(600, 16777215))
        self.Create_proj_pb.setFont(font2)
        self.Create_proj_pb.setStyleSheet(u"")

        self.gridLayout.addWidget(self.Create_proj_pb, 5, 1, 1, 1)

        self.Add_proj_pb = QPushButton(self.frame)
        self.Add_proj_pb.setObjectName(u"Add_proj_pb")
        self.Add_proj_pb.setMaximumSize(QSize(600, 16777215))
        self.Add_proj_pb.setFont(font2)
        self.Add_proj_pb.setStyleSheet(u"")

        self.gridLayout.addWidget(self.Add_proj_pb, 5, 2, 1, 1)

        self.splitter.addWidget(self.frame)

        self.gridLayout_3.addWidget(self.splitter, 0, 0, 1, 1)


        self.retranslateUi(Form)

        QMetaObject.connectSlotsByName(Form)
    # setupUi

    def retranslateUi(self, Form):
        Form.setWindowTitle(QCoreApplication.translate("Form", u"DL\u542f\u52a8\u754c\u9762", None))
        self.label_2.setText(QCoreApplication.translate("Form", u"OpenLY", None))
        self.label_3.setText(QCoreApplication.translate("Form", u"\u9879\u76ee\u8def\u5f84\uff1a", None))
        self.Browse_proj_dir_pb.setText(QCoreApplication.translate("Form", u"...", None))
        self.label.setText(QCoreApplication.translate("Form", u"\u9879\u76ee\u540d\u79f0\uff1a", None))
        self.Create_proj_pb.setText(QCoreApplication.translate("Form", u"\u521b\u5efa", None))
        self.Add_proj_pb.setText(QCoreApplication.translate("Form", u"\u6253\u5f00", None))
    # retranslateUi

