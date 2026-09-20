# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'ParamSchemaQT.ui'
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
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QSizePolicy, QSpacerItem,
    QSplitter, QVBoxLayout, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(830, 849)
        self.gridLayout = QGridLayout(Dialog)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_2 = QGridLayout(self.widget)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setHorizontalSpacing(20)
        self.gridLayout_2.setContentsMargins(9, 0, 9, 9)
        self.Nav_splitter = QSplitter(self.widget)
        self.Nav_splitter.setObjectName(u"Nav_splitter")
        self.Nav_splitter.setOrientation(Qt.Horizontal)
        self.Nav_lw = QListWidget(self.Nav_splitter)
        self.Nav_lw.setObjectName(u"Nav_lw")
        self.Nav_lw.setMinimumSize(QSize(110, 0))
        self.Nav_lw.setMaximumSize(QSize(140, 16777215))
        self.Nav_splitter.addWidget(self.Nav_lw)
        self.Args_f = QFrame(self.Nav_splitter)
        self.Args_f.setObjectName(u"Args_f")
        self.Args_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Args_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Args_layout = QVBoxLayout(self.Args_f)
        self.Args_layout.setSpacing(6)
        self.Args_layout.setObjectName(u"Args_layout")
        self.Args_layout.setContentsMargins(9, 9, 9, 9)
        self.Nav_splitter.addWidget(self.Args_f)

        self.gridLayout_2.addWidget(self.Nav_splitter, 1, 0, 1, 4)

        self.horizontalSpacer = QSpacerItem(456, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_2.addItem(self.horizontalSpacer, 2, 0, 1, 1)

        self.Ok_pb = QPushButton(self.widget)
        self.Ok_pb.setObjectName(u"Ok_pb")
        self.Ok_pb.setMaximumSize(QSize(72, 32))
        self.Ok_pb.setMinimumSize(QSize(72, 32))

        self.gridLayout_2.addWidget(self.Ok_pb, 2, 1, 1, 1)

        self.Reset_pb = QPushButton(self.widget)
        self.Reset_pb.setObjectName(u"Reset_pb")
        self.Reset_pb.setMaximumSize(QSize(72, 32))
        self.Reset_pb.setMinimumSize(QSize(72, 32))

        self.gridLayout_2.addWidget(self.Reset_pb, 2, 2, 1, 1)

        self.Cancel_pb = QPushButton(self.widget)
        self.Cancel_pb.setObjectName(u"Cancel_pb")
        self.Cancel_pb.setMaximumSize(QSize(72, 32))
        self.Cancel_pb.setMinimumSize(QSize(72, 32))

        self.gridLayout_2.addWidget(self.Cancel_pb, 2, 3, 1, 1)

        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
        self.Head_layout.setSpacing(15)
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

        self.horizontalSpacer_7 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.horizontalSpacer_7)

        self.Level_cbb = QComboBox(self.Dialog_head_f)
        self.Level_cbb.addItem("")
        self.Level_cbb.addItem("")
        self.Level_cbb.addItem("")
        self.Level_cbb.setObjectName(u"Level_cbb")

        self.Head_layout.addWidget(self.Level_cbb)

        self.Dialog_close_pb = QPushButton(self.Dialog_head_f)
        self.Dialog_close_pb.setObjectName(u"Dialog_close_pb")
        self.Dialog_close_pb.setMinimumSize(QSize(32, 32))
        self.Dialog_close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_close_pb)


        self.gridLayout_2.addWidget(self.Dialog_head_f, 0, 0, 1, 4)

        self.gridLayout_2.setRowStretch(1, 1)

        self.gridLayout.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Ok_pb.setText(QCoreApplication.translate("Dialog", u"\u786e\u5b9a", None))
        self.Reset_pb.setText(QCoreApplication.translate("Dialog", u"\u91cd\u7f6e", None))
        self.Cancel_pb.setText(QCoreApplication.translate("Dialog", u"\u53d6\u6d88", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u53c2\u6570", None))
        self.Level_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"\u521d\u5b66\u8005", None))
        self.Level_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"\u719f\u7ec3", None))
        self.Level_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"\u5927\u5e08", None))

        self.Dialog_close_pb.setText("")
    # retranslateUi

