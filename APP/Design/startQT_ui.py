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
from PySide6.QtWidgets import (QApplication, QDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLayout, QLineEdit,
    QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
    QSpacerItem, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(1103, 560)
        self.gridLayout_3 = QGridLayout(Dialog)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_2 = QGridLayout(self.widget)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.layout_head = QHBoxLayout()
        self.layout_head.setSpacing(0)
        self.layout_head.setObjectName(u"layout_head")
        self.layout_head.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
        self.logo_l = QLabel(self.widget)
        self.logo_l.setObjectName(u"logo_l")
        self.logo_l.setEnabled(True)
        self.logo_l.setMinimumSize(QSize(32, 32))
        self.logo_l.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.logo_l)

        self.Title_l = QLabel(self.widget)
        self.Title_l.setObjectName(u"Title_l")
        self.Title_l.setMinimumSize(QSize(0, 0))
        self.Title_l.setMaximumSize(QSize(16777215, 32))

        self.layout_head.addWidget(self.Title_l)

        self.horizontalSpacer_7 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.layout_head.addItem(self.horizontalSpacer_7)

        self.Close_pb = QPushButton(self.widget)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.Close_pb)


        self.gridLayout_2.addLayout(self.layout_head, 0, 0, 1, 2)

        self.Projs_lw = QListWidget(self.widget)
        self.Projs_lw.setObjectName(u"Projs_lw")
        self.Projs_lw.setMinimumSize(QSize(400, 0))
        font = QFont()
        font.setFamilies([u"\u5b8b\u4f53"])
        font.setPointSize(14)
        self.Projs_lw.setFont(font)
        self.Projs_lw.setStyleSheet(u"")
        self.Projs_lw.setFrameShape(QFrame.Shape.StyledPanel)

        self.gridLayout_2.addWidget(self.Projs_lw, 1, 0, 1, 1)

        self.frame = QFrame(self.widget)
        self.frame.setObjectName(u"frame")
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout = QGridLayout(self.frame)
        self.gridLayout.setSpacing(20)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(20, 100, -1, 40)
        self.OpenLY_l = QLabel(self.frame)
        self.OpenLY_l.setObjectName(u"OpenLY_l")
        font1 = QFont()
        font1.setFamilies([u"\u9ed1\u4f53"])
        font1.setPointSize(36)
        self.OpenLY_l.setFont(font1)

        self.gridLayout.addWidget(self.OpenLY_l, 0, 0, 1, 1)

        self.verticalSpacer_2 = QSpacerItem(20, 5, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer_2, 1, 0, 1, 1)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setSpacing(0)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.Plain_proj_dir_l = QLabel(self.frame)
        self.Plain_proj_dir_l.setObjectName(u"Plain_proj_dir_l")
        self.Plain_proj_dir_l.setMaximumSize(QSize(16777215, 16777215))
        font2 = QFont()
        font2.setFamilies([u"\u5b8b\u4f53"])
        font2.setPointSize(10)
        self.Plain_proj_dir_l.setFont(font2)

        self.horizontalLayout_2.addWidget(self.Plain_proj_dir_l)

        self.Proj_dir_le = QLineEdit(self.frame)
        self.Proj_dir_le.setObjectName(u"Proj_dir_le")
        font3 = QFont()
        font3.setFamilies([u"\u5b8b\u4f53"])
        font3.setPointSize(12)
        self.Proj_dir_le.setFont(font3)
        self.Proj_dir_le.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.Proj_dir_le)

        self.Browse_proj_dir_pb = QPushButton(self.frame)
        self.Browse_proj_dir_pb.setObjectName(u"Browse_proj_dir_pb")
        self.Browse_proj_dir_pb.setMaximumSize(QSize(40, 16777215))
        font4 = QFont()
        font4.setFamilies([u"\u5b8b\u4f53"])
        font4.setPointSize(9)
        self.Browse_proj_dir_pb.setFont(font4)
        self.Browse_proj_dir_pb.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.Browse_proj_dir_pb)

        self.horizontalLayout_2.setStretch(1, 7)
        self.horizontalLayout_2.setStretch(2, 3)

        self.gridLayout.addLayout(self.horizontalLayout_2, 2, 0, 1, 1)

        self.horizontalLayout_3 = QHBoxLayout()
        self.horizontalLayout_3.setSpacing(0)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.Plain_proj_name_l = QLabel(self.frame)
        self.Plain_proj_name_l.setObjectName(u"Plain_proj_name_l")
        self.Plain_proj_name_l.setFont(font2)

        self.horizontalLayout_3.addWidget(self.Plain_proj_name_l)

        self.Proj_name_le = QLineEdit(self.frame)
        self.Proj_name_le.setObjectName(u"Proj_name_le")
        self.Proj_name_le.setFont(font3)
        self.Proj_name_le.setStyleSheet(u"")

        self.horizontalLayout_3.addWidget(self.Proj_name_le)


        self.gridLayout.addLayout(self.horizontalLayout_3, 3, 0, 1, 1)

        self.verticalSpacer = QSpacerItem(504, 171, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer, 4, 0, 1, 3)

        self.horizontalSpacer = QSpacerItem(397, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 5, 0, 1, 1)

        self.Create_proj_pb = QPushButton(self.frame)
        self.Create_proj_pb.setObjectName(u"Create_proj_pb")
        self.Create_proj_pb.setMinimumSize(QSize(70, 30))
        self.Create_proj_pb.setMaximumSize(QSize(600, 16777215))
        self.Create_proj_pb.setFont(font3)
        self.Create_proj_pb.setStyleSheet(u"")

        self.gridLayout.addWidget(self.Create_proj_pb, 5, 1, 1, 1)

        self.Open_proj_pb = QPushButton(self.frame)
        self.Open_proj_pb.setObjectName(u"Open_proj_pb")
        self.Open_proj_pb.setMinimumSize(QSize(70, 30))
        self.Open_proj_pb.setMaximumSize(QSize(600, 16777215))
        self.Open_proj_pb.setFont(font3)
        self.Open_proj_pb.setStyleSheet(u"")

        self.gridLayout.addWidget(self.Open_proj_pb, 5, 2, 1, 1)


        self.gridLayout_2.addWidget(self.frame, 1, 1, 1, 1)


        self.gridLayout_3.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.logo_l.setText("")
        self.Title_l.setText(QCoreApplication.translate("Dialog", u"\u5f00\u59cb", None))
        self.Close_pb.setText("")
        self.OpenLY_l.setText(QCoreApplication.translate("Dialog", u"OpenLY", None))
        self.Plain_proj_dir_l.setText(QCoreApplication.translate("Dialog", u"\u9879\u76ee\u8def\u5f84\uff1a", None))
        self.Browse_proj_dir_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.Plain_proj_name_l.setText(QCoreApplication.translate("Dialog", u"\u9879\u76ee\u540d\u79f0\uff1a", None))
        self.Create_proj_pb.setText(QCoreApplication.translate("Dialog", u"\u521b\u5efa", None))
        self.Open_proj_pb.setText(QCoreApplication.translate("Dialog", u"\u6253\u5f00", None))
    # retranslateUi

