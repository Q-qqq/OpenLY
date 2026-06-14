# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'message_dialog.ui'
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
from PySide6.QtWidgets import (QAbstractButton, QApplication, QDialog, QDialogButtonBox,
    QFrame, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QSpacerItem, QVBoxLayout, QWidget)

class Ui_MessageDialog(object):
    def setupUi(self, MessageDialog):
        if not MessageDialog.objectName():
            MessageDialog.setObjectName(u"MessageDialog")
        MessageDialog.resize(400, 150)
        MessageDialog.setMinimumSize(QSize(300, 150))
        self.verticalLayout_2 = QVBoxLayout(MessageDialog)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.main_widget = QWidget(MessageDialog)
        self.main_widget.setObjectName(u"main_widget")
        self.verticalLayout = QVBoxLayout(self.main_widget)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.main_widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setMinimumSize(QSize(0, 35))
        self.Dialog_head_f.setMaximumSize(QSize(16777215, 35))
        self.Dialog_head_f.setFrameShape(QFrame.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Raised)
        self.horizontalLayout = QHBoxLayout(self.Dialog_head_f)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.horizontalLayout.setContentsMargins(10, 0, 10, 0)
        self.Dialog_logo_l = QLabel(self.Dialog_head_f)
        self.Dialog_logo_l.setObjectName(u"Dialog_logo_l")
        self.Dialog_logo_l.setMinimumSize(QSize(24, 24))
        self.Dialog_logo_l.setMaximumSize(QSize(24, 24))

        self.horizontalLayout.addWidget(self.Dialog_logo_l)

        self.Dialog_title_l = QLabel(self.Dialog_head_f)
        self.Dialog_title_l.setObjectName(u"Dialog_title_l")
        font = QFont()
        font.setBold(True)
        self.Dialog_title_l.setFont(font)

        self.horizontalLayout.addWidget(self.Dialog_title_l)

        self.horizontalSpacer = QSpacerItem(318, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer)

        self.Dialog_close_pb = QPushButton(self.Dialog_head_f)
        self.Dialog_close_pb.setObjectName(u"Dialog_close_pb")
        self.Dialog_close_pb.setMinimumSize(QSize(32, 32))
        self.Dialog_close_pb.setMaximumSize(QSize(32, 32))

        self.horizontalLayout.addWidget(self.Dialog_close_pb)


        self.verticalLayout.addWidget(self.Dialog_head_f)

        self.content_widget = QWidget(self.main_widget)
        self.content_widget.setObjectName(u"content_widget")
        self.horizontalLayout_2 = QHBoxLayout(self.content_widget)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.horizontalLayout_2.setContentsMargins(20, 10, 20, 10)
        self.icon_l = QLabel(self.content_widget)
        self.icon_l.setObjectName(u"icon_l")
        self.icon_l.setMinimumSize(QSize(32, 32))
        self.icon_l.setMaximumSize(QSize(32, 32))

        self.horizontalLayout_2.addWidget(self.icon_l)

        self.message_l = QLabel(self.content_widget)
        self.message_l.setObjectName(u"message_l")
        self.message_l.setWordWrap(True)

        self.horizontalLayout_2.addWidget(self.message_l)


        self.verticalLayout.addWidget(self.content_widget)

        self.button_widget = QWidget(self.main_widget)
        self.button_widget.setObjectName(u"button_widget")
        self.horizontalLayout_3 = QHBoxLayout(self.button_widget)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.horizontalLayout_3.setContentsMargins(20, 10, 20, 20)
        self.horizontalSpacer_2 = QSpacerItem(178, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout_3.addItem(self.horizontalSpacer_2)

        self.buttonBox = QDialogButtonBox(self.button_widget)
        self.buttonBox.setObjectName(u"buttonBox")
        self.buttonBox.setOrientation(Qt.Horizontal)

        self.horizontalLayout_3.addWidget(self.buttonBox)


        self.verticalLayout.addWidget(self.button_widget)


        self.verticalLayout_2.addWidget(self.main_widget)


        self.retranslateUi(MessageDialog)
        self.buttonBox.accepted.connect(MessageDialog.accept)
        self.buttonBox.rejected.connect(MessageDialog.reject)

        QMetaObject.connectSlotsByName(MessageDialog)
    # setupUi

    def retranslateUi(self, MessageDialog):
        MessageDialog.setWindowTitle(QCoreApplication.translate("MessageDialog", u"Message Dialog", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("MessageDialog", u"Title", None))
        self.Dialog_close_pb.setText(QCoreApplication.translate("MessageDialog", u"X", None))
        self.icon_l.setText("")
        self.message_l.setText(QCoreApplication.translate("MessageDialog", u"Message", None))
    # retranslateUi

