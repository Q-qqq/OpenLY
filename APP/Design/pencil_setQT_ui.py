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
    QHBoxLayout, QLabel, QLayout, QPushButton,
    QRadioButton, QSizePolicy, QSlider, QSpacerItem,
    QSpinBox, QVBoxLayout, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(308, 126)
        self.gridLayout_3 = QGridLayout(Dialog)
        self.gridLayout_3.setSpacing(0)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.wid_main = QWidget(Dialog)
        self.wid_main.setObjectName(u"wid_main")
        self.verticalLayout = QVBoxLayout(self.wid_main)
        self.verticalLayout.setSpacing(0)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.layout_head = QHBoxLayout()
        self.layout_head.setSpacing(0)
        self.layout_head.setObjectName(u"layout_head")
        self.layout_head.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
        self.logo_l = QLabel(self.wid_main)
        self.logo_l.setObjectName(u"logo_l")
        self.logo_l.setEnabled(True)
        self.logo_l.setMinimumSize(QSize(32, 32))
        self.logo_l.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.logo_l)

        self.Title_l = QLabel(self.wid_main)
        self.Title_l.setObjectName(u"Title_l")
        self.Title_l.setMinimumSize(QSize(0, 0))
        self.Title_l.setMaximumSize(QSize(16777215, 32))

        self.layout_head.addWidget(self.Title_l)

        self.horizontalSpacer_2 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.layout_head.addItem(self.horizontalSpacer_2)

        self.Close_pb = QPushButton(self.wid_main)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.Close_pb)


        self.verticalLayout.addLayout(self.layout_head)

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


        self.verticalLayout.addWidget(self.frame)


        self.gridLayout_3.addWidget(self.wid_main, 0, 0, 1, 1)


        self.retranslateUi(Dialog)
        self.Pencil_size_hs.valueChanged.connect(self.Pencil_size_sb.setValue)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.logo_l.setText("")
        self.Title_l.setText(QCoreApplication.translate("Dialog", u"\u94c5\u7b14", None))
        self.Close_pb.setText("")
        self.Pencil_add_rb.setText(QCoreApplication.translate("Dialog", u"\u7ed8\u5236", None))
        self.Pencil_sub_pb.setText(QCoreApplication.translate("Dialog", u"\u64e6\u9664", None))
    # retranslateUi

