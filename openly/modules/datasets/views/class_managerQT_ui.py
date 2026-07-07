# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'class_managerQT.ui'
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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QHBoxLayout,
    QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
    QSpacerItem, QVBoxLayout, QWidget)

class Ui_ClassManager(object):
    def setupUi(self, ClassManager):
        if not ClassManager.objectName():
            ClassManager.setObjectName(u"ClassManager")
        ClassManager.resize(420, 350)
        ClassManager.setMinimumSize(QSize(380, 320))
        self.root_layout = QVBoxLayout(ClassManager)
        self.root_layout.setSpacing(6)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(8, 8, 8, 8)
        self.main_row = QHBoxLayout()
        self.main_row.setSpacing(6)
        self.main_row.setObjectName(u"main_row")
        self.class_lw = QListWidget(ClassManager)
        self.class_lw.setObjectName(u"class_lw")
        font = QFont()
        font.setFamilies([u"Segoe UI"])
        font.setPointSize(12)
        self.class_lw.setFont(font)
        self.class_lw.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.class_lw.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.class_lw.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

        self.main_row.addWidget(self.class_lw)

        self.btn_panel = QVBoxLayout()
        self.btn_panel.setSpacing(4)
        self.btn_panel.setObjectName(u"btn_panel")
        self.add_pb = QPushButton(ClassManager)
        self.add_pb.setObjectName(u"add_pb")
        self.add_pb.setMinimumSize(QSize(80, 0))
        font1 = QFont()
        font1.setFamilies([u"Segoe UI"])
        font1.setPointSize(11)
        self.add_pb.setFont(font1)

        self.btn_panel.addWidget(self.add_pb)

        self.delete_pb = QPushButton(ClassManager)
        self.delete_pb.setObjectName(u"delete_pb")
        self.delete_pb.setMinimumSize(QSize(80, 0))
        self.delete_pb.setFont(font1)

        self.btn_panel.addWidget(self.delete_pb)

        self.rename_pb = QPushButton(ClassManager)
        self.rename_pb.setObjectName(u"rename_pb")
        self.rename_pb.setMinimumSize(QSize(80, 0))
        self.rename_pb.setFont(font1)

        self.btn_panel.addWidget(self.rename_pb)

        self.up_pb = QPushButton(ClassManager)
        self.up_pb.setObjectName(u"up_pb")
        self.up_pb.setMinimumSize(QSize(80, 0))
        self.up_pb.setFont(font1)

        self.btn_panel.addWidget(self.up_pb)

        self.down_pb = QPushButton(ClassManager)
        self.down_pb.setObjectName(u"down_pb")
        self.down_pb.setMinimumSize(QSize(80, 0))
        self.down_pb.setFont(font1)

        self.btn_panel.addWidget(self.down_pb)

        self.btn_spacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.btn_panel.addItem(self.btn_spacer)


        self.main_row.addLayout(self.btn_panel)


        self.root_layout.addLayout(self.main_row)

        self.bottom_row = QHBoxLayout()
        self.bottom_row.setSpacing(6)
        self.bottom_row.setObjectName(u"bottom_row")
        self.bottom_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.bottom_row.addItem(self.bottom_spacer)

        self.ok_pb = QPushButton(ClassManager)
        self.ok_pb.setObjectName(u"ok_pb")
        self.ok_pb.setMinimumSize(QSize(80, 0))
        self.ok_pb.setFont(font1)

        self.bottom_row.addWidget(self.ok_pb)

        self.cancel_pb = QPushButton(ClassManager)
        self.cancel_pb.setObjectName(u"cancel_pb")
        self.cancel_pb.setMinimumSize(QSize(80, 0))
        self.cancel_pb.setFont(font1)

        self.bottom_row.addWidget(self.cancel_pb)


        self.root_layout.addLayout(self.bottom_row)


        self.retranslateUi(ClassManager)

        QMetaObject.connectSlotsByName(ClassManager)
    # setupUi

    def retranslateUi(self, ClassManager):
        ClassManager.setWindowTitle(QCoreApplication.translate("ClassManager", u"\u79cd\u7c7b\u7ba1\u7406", None))
        self.add_pb.setText(QCoreApplication.translate("ClassManager", u"\u6dfb\u52a0", None))
        self.delete_pb.setText(QCoreApplication.translate("ClassManager", u"\u5220\u9664", None))
        self.rename_pb.setText(QCoreApplication.translate("ClassManager", u"\u91cd\u547d\u540d", None))
        self.up_pb.setText(QCoreApplication.translate("ClassManager", u"\u2191 \u4e0a\u79fb", None))
        self.down_pb.setText(QCoreApplication.translate("ClassManager", u"\u2193 \u4e0b\u79fb", None))
        self.ok_pb.setText(QCoreApplication.translate("ClassManager", u"\u786e\u5b9a", None))
        self.cancel_pb.setText(QCoreApplication.translate("ClassManager", u"\u53d6\u6d88", None))
    # retranslateUi

