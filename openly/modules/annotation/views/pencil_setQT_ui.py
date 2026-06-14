# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'pencil_setQT.ui'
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
    QHBoxLayout, QLabel, QPushButton, QRadioButton,
    QSizePolicy, QSlider, QSpacerItem, QSpinBox,
    QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(378, 127)
        self.gridLayout_3 = QGridLayout(Dialog)
        self.gridLayout_3.setSpacing(0)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.wid_main = QWidget(Dialog)
        self.wid_main.setObjectName(u"wid_main")
        self.gridLayout_4 = QGridLayout(self.wid_main)
        self.gridLayout_4.setSpacing(0)
        self.gridLayout_4.setObjectName(u"gridLayout_4")
        self.gridLayout_4.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.wid_main)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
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

        self.Head_layout.addWidget(self.Dialog_title_l)

        self.horizontalSpacer_2 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.horizontalSpacer_2)

        self.Dialog_close_pb = QPushButton(self.Dialog_head_f)
        self.Dialog_close_pb.setObjectName(u"Dialog_close_pb")
        self.Dialog_close_pb.setMinimumSize(QSize(32, 32))
        self.Dialog_close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_close_pb)


        self.gridLayout_4.addWidget(self.Dialog_head_f, 0, 0, 1, 1)

        self.frame = QFrame(self.wid_main)
        self.frame.setObjectName(u"frame")
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.gridLayout_2 = QGridLayout(self.frame)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.Pencil_size_hs = QSlider(self.frame)
        self.Pencil_size_hs.setObjectName(u"Pencil_size_hs")
        self.Pencil_size_hs.setStyleSheet(u"")
        self.Pencil_size_hs.setMinimum(1)
        self.Pencil_size_hs.setMaximum(10000)
        self.Pencil_size_hs.setOrientation(Qt.Orientation.Horizontal)

        self.gridLayout_2.addWidget(self.Pencil_size_hs, 1, 0, 1, 1)

        self.widget = QWidget(self.frame)
        self.widget.setObjectName(u"widget")
        self.gridLayout = QGridLayout(self.widget)
        self.gridLayout.setObjectName(u"gridLayout")
        self.Pencil_add_rb = QRadioButton(self.widget)
        self.Pencil_add_rb.setObjectName(u"Pencil_add_rb")
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(10)
        self.Pencil_add_rb.setFont(font)

        self.gridLayout.addWidget(self.Pencil_add_rb, 0, 0, 1, 1)

        self.horizontalSpacer = QSpacerItem(167, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 0, 1, 1, 1)

        self.Pencil_sub_pb = QRadioButton(self.widget)
        self.Pencil_sub_pb.setObjectName(u"Pencil_sub_pb")
        self.Pencil_sub_pb.setFont(font)

        self.gridLayout.addWidget(self.Pencil_sub_pb, 0, 2, 1, 1)

        self.verticalSpacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer, 1, 0, 1, 3)


        self.gridLayout_2.addWidget(self.widget, 0, 0, 1, 2)

        self.Pencil_size_sb = QSpinBox(self.frame)
        self.Pencil_size_sb.setObjectName(u"Pencil_size_sb")
        self.Pencil_size_sb.setFont(font)
        self.Pencil_size_sb.setMinimum(1)
        self.Pencil_size_sb.setMaximum(10000)

        self.gridLayout_2.addWidget(self.Pencil_size_sb, 1, 1, 1, 1)


        self.gridLayout_4.addWidget(self.frame, 1, 0, 1, 1)


        self.gridLayout_3.addWidget(self.wid_main, 0, 0, 1, 1)


        self.retranslateUi(Dialog)
        self.Pencil_size_hs.valueChanged.connect(self.Pencil_size_sb.setValue)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u94c5\u7b14", None))
        self.Dialog_close_pb.setText("")
        self.Pencil_add_rb.setText(QCoreApplication.translate("Dialog", u"\u7ed8\u5236", None))
        self.Pencil_sub_pb.setText(QCoreApplication.translate("Dialog", u"\u64e6\u9664", None))
    # retranslateUi

