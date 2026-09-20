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
    QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPushButton, QSizePolicy, QSpacerItem,
    QSplitter, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(940, 475)
        self.gridLayout_3 = QGridLayout(Dialog)
        self.gridLayout_3.setSpacing(0)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_2 = QGridLayout(self.widget)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setMinimumSize(QSize(0, 35))
        self.Dialog_head_f.setMaximumSize(QSize(16777215, 35))
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
        self.Head_layout.setSpacing(0)
        self.Head_layout.setObjectName(u"Head_layout")
        self.Head_layout.setContentsMargins(0, 0, 0, 0)
        self.Dialog_logo_l = QLabel(self.Dialog_head_f)
        self.Dialog_logo_l.setObjectName(u"Dialog_logo_l")
        self.Dialog_logo_l.setEnabled(True)
        self.Dialog_logo_l.setMinimumSize(QSize(32, 32))
        self.Dialog_logo_l.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_logo_l)

        self.Dialog_title_l = QLabel(self.Dialog_head_f)
        self.Dialog_title_l.setObjectName(u"Dialog_title_l")
        self.Dialog_title_l.setMinimumSize(QSize(0, 0))
        self.Dialog_title_l.setMaximumSize(QSize(16777215, 32))
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(10)
        font.setBold(True)
        self.Dialog_title_l.setFont(font)

        self.Head_layout.addWidget(self.Dialog_title_l)

        self.horizontalSpacer_7 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.horizontalSpacer_7)

        self.Dialog_close_pb = QPushButton(self.Dialog_head_f)
        self.Dialog_close_pb.setObjectName(u"Dialog_close_pb")
        self.Dialog_close_pb.setMinimumSize(QSize(32, 32))
        self.Dialog_close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_close_pb)


        self.gridLayout_2.addWidget(self.Dialog_head_f, 0, 0, 1, 1)

        self.Proj_splitter = QSplitter(self.widget)
        self.Proj_splitter.setObjectName(u"Proj_splitter")
        self.Proj_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.Projs_lw = QListWidget(self.Proj_splitter)
        self.Projs_lw.setObjectName(u"Projs_lw")
        self.Projs_lw.setMinimumSize(QSize(250, 0))
        font1 = QFont()
        font1.setFamilies([u"\u5b8b\u4f53"])
        font1.setPointSize(14)
        self.Projs_lw.setFont(font1)
        self.Projs_lw.setStyleSheet(u"")
        self.Projs_lw.setFrameShape(QFrame.Shape.StyledPanel)
        self.Proj_splitter.addWidget(self.Projs_lw)
        self.frame = QFrame(self.Proj_splitter)
        self.frame.setObjectName(u"frame")
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout = QGridLayout(self.frame)
        self.gridLayout.setSpacing(20)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(20, 100, -1, 40)
        self.OpenLY_l = QLabel(self.frame)
        self.OpenLY_l.setObjectName(u"OpenLY_l")
        font2 = QFont()
        font2.setFamilies([u"\u9ed1\u4f53"])
        font2.setPointSize(20)
        font2.setBold(True)
        self.OpenLY_l.setFont(font2)

        self.gridLayout.addWidget(self.OpenLY_l, 0, 0, 1, 1)

        self.verticalSpacer_2 = QSpacerItem(20, 5, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer_2, 1, 0, 1, 1)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setSpacing(0)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.Plain_proj_dir_l = QLabel(self.frame)
        self.Plain_proj_dir_l.setObjectName(u"Plain_proj_dir_l")
        self.Plain_proj_dir_l.setMaximumSize(QSize(16777215, 16777215))
        font3 = QFont()
        font3.setFamilies([u"\u5b8b\u4f53"])
        font3.setPointSize(12)
        font3.setBold(True)
        self.Plain_proj_dir_l.setFont(font3)

        self.horizontalLayout_2.addWidget(self.Plain_proj_dir_l)

        self.Proj_dir_le = QLineEdit(self.frame)
        self.Proj_dir_le.setObjectName(u"Proj_dir_le")
        font4 = QFont()
        font4.setFamilies([u"\u5b8b\u4f53"])
        font4.setPointSize(12)
        self.Proj_dir_le.setFont(font4)
        self.Proj_dir_le.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.Proj_dir_le)

        self.Browse_proj_dir_pb = QPushButton(self.frame)
        self.Browse_proj_dir_pb.setObjectName(u"Browse_proj_dir_pb")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.Browse_proj_dir_pb.sizePolicy().hasHeightForWidth())
        self.Browse_proj_dir_pb.setSizePolicy(sizePolicy)
        self.Browse_proj_dir_pb.setMinimumSize(QSize(40, 0))
        self.Browse_proj_dir_pb.setMaximumSize(QSize(40, 16777215))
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
        self.Plain_proj_name_l.setFont(font3)

        self.horizontalLayout_3.addWidget(self.Plain_proj_name_l)

        self.Proj_name_le = QLineEdit(self.frame)
        self.Proj_name_le.setObjectName(u"Proj_name_le")
        self.Proj_name_le.setFont(font4)
        self.Proj_name_le.setStyleSheet(u"")

        self.horizontalLayout_3.addWidget(self.Proj_name_le)


        self.gridLayout.addLayout(self.horizontalLayout_3, 3, 0, 1, 1)

        self.verticalSpacer = QSpacerItem(504, 171, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer, 4, 0, 1, 3)

        self.horizontalSpacer = QSpacerItem(397, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 5, 0, 1, 1)

        self.Create_proj_pb = QPushButton(self.frame)
        self.Create_proj_pb.setObjectName(u"Create_proj_pb")
        self.Create_proj_pb.setMinimumSize(QSize(80, 32))
        self.Create_proj_pb.setMaximumSize(QSize(80, 32))
        self.Create_proj_pb.setFont(font4)
        self.Create_proj_pb.setStyleSheet(u"")

        self.gridLayout.addWidget(self.Create_proj_pb, 5, 1, 1, 1)

        self.load_proj = QPushButton(self.frame)
        self.load_proj.setObjectName(u"load_proj")
        self.load_proj.setMinimumSize(QSize(80, 32))
        self.load_proj.setMaximumSize(QSize(80, 32))
        self.load_proj.setFont(font4)
        self.load_proj.setStyleSheet(u"")

        self.gridLayout.addWidget(self.load_proj, 5, 2, 1, 1)

        self.Proj_splitter.addWidget(self.frame)

        self.gridLayout_2.addWidget(self.Proj_splitter, 1, 0, 1, 1)


        self.gridLayout_3.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u5f00\u59cb", None))
        self.Dialog_close_pb.setText("")
        self.OpenLY_l.setText(QCoreApplication.translate("Dialog", u"OpenLY", None))
        self.Plain_proj_dir_l.setText(QCoreApplication.translate("Dialog", u"\u9879\u76ee\u8def\u5f84\uff1a", None))
        self.Browse_proj_dir_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.Plain_proj_name_l.setText(QCoreApplication.translate("Dialog", u"\u9879\u76ee\u540d\u79f0\uff1a", None))
        self.Create_proj_pb.setText(QCoreApplication.translate("Dialog", u"\u521b\u5efa", None))
        self.load_proj.setText(QCoreApplication.translate("Dialog", u"\u6253\u5f00", None))
    # retranslateUi

