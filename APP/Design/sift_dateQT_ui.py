# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'sift_dateQT.ui'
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
from PySide6.QtWidgets import (QApplication, QDateEdit, QDialog, QGridLayout,
    QHBoxLayout, QLabel, QLayout, QPushButton,
    QSizePolicy, QSpacerItem, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(314, 102)
        self.gridLayout_2 = QGridLayout(Dialog)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout = QGridLayout(self.widget)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.Date_de = QDateEdit(self.widget)
        self.Date_de.setObjectName(u"Date_de")
        self.Date_de.setCalendarPopup(True)

        self.gridLayout.addWidget(self.Date_de, 1, 0, 1, 3)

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


        self.gridLayout.addLayout(self.layout_head, 0, 0, 1, 3)

        self.horizontalSpacer = QSpacerItem(100, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 3, 0, 1, 1)

        self.OK_pb = QPushButton(self.widget)
        self.OK_pb.setObjectName(u"OK_pb")

        self.gridLayout.addWidget(self.OK_pb, 3, 1, 1, 1)

        self.verticalSpacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer, 2, 0, 1, 1)


        self.gridLayout_2.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Date_de.setDisplayFormat(QCoreApplication.translate("Dialog", u"yyyy-M-d", None))
        self.logo_l.setText("")
        self.Title_l.setText(QCoreApplication.translate("Dialog", u"\u7b5b\u9009\u65e5\u671f", None))
        self.Close_pb.setText("")
        self.OK_pb.setText(QCoreApplication.translate("Dialog", u"OK", None))
    # retranslateUi

