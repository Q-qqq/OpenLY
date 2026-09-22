# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'wait_dialog.ui'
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
from PySide6.QtWidgets import (QApplication, QDialog, QFrame, QHBoxLayout,
    QLabel, QPushButton, QSizePolicy, QSpacerItem,
    QVBoxLayout, QWidget)

class Ui_WaitDialog(object):
    def setupUi(self, WaitDialog):
        if not WaitDialog.objectName():
            WaitDialog.setObjectName(u"WaitDialog")
        WaitDialog.resize(360, 160)
        WaitDialog.setMinimumSize(QSize(320, 150))
        self.verticalLayout_2 = QVBoxLayout(WaitDialog)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.main_widget = QWidget(WaitDialog)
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
        self.Dialog_close_pb.setVisible(False)

        self.horizontalLayout.addWidget(self.Dialog_close_pb)


        self.verticalLayout.addWidget(self.Dialog_head_f)

        self.content_widget = QWidget(self.main_widget)
        self.content_widget.setObjectName(u"content_widget")
        self.content_vlayout = QVBoxLayout(self.content_widget)
        self.content_vlayout.setObjectName(u"content_vlayout")
        self.content_vlayout.setContentsMargins(24, 12, 24, 16)
        self.message_l = QLabel(self.content_widget)
        self.message_l.setObjectName(u"message_l")
        self.message_l.setAlignment(Qt.AlignCenter)
        self.message_l.setWordWrap(True)

        self.content_vlayout.addWidget(self.message_l)

        self.cancel_layout = QHBoxLayout()
        self.cancel_layout.setObjectName(u"cancel_layout")
        self.cancel_spacer_l = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.cancel_layout.addItem(self.cancel_spacer_l)

        self.cancel_pb = QPushButton(self.content_widget)
        self.cancel_pb.setObjectName(u"cancel_pb")
        self.cancel_pb.setMinimumSize(QSize(72, 32))
        self.cancel_pb.setMaximumSize(QSize(72, 32))

        self.cancel_layout.addWidget(self.cancel_pb)

        self.cancel_spacer_r = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.cancel_layout.addItem(self.cancel_spacer_r)


        self.content_vlayout.addLayout(self.cancel_layout)


        self.verticalLayout.addWidget(self.content_widget)


        self.verticalLayout_2.addWidget(self.main_widget)


        self.retranslateUi(WaitDialog)

        QMetaObject.connectSlotsByName(WaitDialog)
    # setupUi

    def retranslateUi(self, WaitDialog):
        WaitDialog.setWindowTitle(QCoreApplication.translate("WaitDialog", u"\u8bf7\u7a0d\u5019", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("WaitDialog", u"\u8bf7\u7a0d\u5019", None))
        self.Dialog_close_pb.setText(QCoreApplication.translate("WaitDialog", u"X", None))
        self.message_l.setText(QCoreApplication.translate("WaitDialog", u"\u6b63\u5728\u5904\u7406\u2026", None))
        self.cancel_pb.setText(QCoreApplication.translate("WaitDialog", u"\u53d6\u6d88", None))
#if QT_CONFIG(tooltip)
        self.cancel_pb.setToolTip(QCoreApplication.translate("WaitDialog", u"\u53d6\u6d88\u5e76\u64a4\u56de\u672c\u6b21\u5df2\u5b8c\u6210\u7684\u4fee\u6539", None))
#endif // QT_CONFIG(tooltip)
    # retranslateUi

