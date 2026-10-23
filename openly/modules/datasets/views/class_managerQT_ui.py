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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QFrame,
    QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QSizePolicy, QSpacerItem, QVBoxLayout,
    QWidget)

class Ui_ClassManager(object):
    def setupUi(self, ClassManager):
        if not ClassManager.objectName():
            ClassManager.setObjectName(u"ClassManager")
        ClassManager.resize(460, 420)
        ClassManager.setMinimumSize(QSize(420, 360))
        self.root_layout = QVBoxLayout(ClassManager)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.Window_head_w = QWidget(ClassManager)
        self.Window_head_w.setObjectName(u"Window_head_w")
        self.Window_head_w.setMinimumSize(QSize(0, 30))
        self.head_wrapper = QVBoxLayout(self.Window_head_w)
        self.head_wrapper.setSpacing(0)
        self.head_wrapper.setObjectName(u"head_wrapper")
        self.head_wrapper.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.Window_head_w)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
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
        self.Dialog_title_l.setMaximumSize(QSize(16777215, 32))

        self.Head_layout.addWidget(self.Dialog_title_l)

        self.header_spacer = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.header_spacer)

        self.Close_pb = QPushButton(self.Dialog_head_f)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Close_pb)


        self.head_wrapper.addWidget(self.Dialog_head_f)


        self.root_layout.addWidget(self.Window_head_w)

        self.content_w = QWidget(ClassManager)
        self.content_w.setObjectName(u"content_w")
        self.content_layout = QVBoxLayout(self.content_w)
        self.content_layout.setSpacing(8)
        self.content_layout.setObjectName(u"content_layout")
        self.content_layout.setContentsMargins(12, 8, 12, 12)
        self.hint_l = QLabel(self.content_w)
        self.hint_l.setObjectName(u"hint_l")
        self.hint_l.setWordWrap(True)

        self.content_layout.addWidget(self.hint_l)

        self.main_row = QHBoxLayout()
        self.main_row.setSpacing(8)
        self.main_row.setObjectName(u"main_row")
        self.class_lw = QListWidget(self.content_w)
        self.class_lw.setObjectName(u"class_lw")
        font = QFont()
        font.setFamilies([u"Segoe UI"])
        font.setPointSize(12)
        self.class_lw.setFont(font)
        self.class_lw.setStyleSheet(u"QListWidget#class_lw::item {\n"
"	padding: 8px 10px;\n"
"	min-height: 28px;\n"
"}")
        self.class_lw.setAlternatingRowColors(True)
        self.class_lw.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.class_lw.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.class_lw.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.class_lw.setUniformItemSizes(True)

        self.main_row.addWidget(self.class_lw)

        self.btn_panel = QVBoxLayout()
        self.btn_panel.setSpacing(6)
        self.btn_panel.setObjectName(u"btn_panel")
        self.add_pb = QPushButton(self.content_w)
        self.add_pb.setObjectName(u"add_pb")
        self.add_pb.setMinimumSize(QSize(88, 32))
        self.add_pb.setMaximumSize(QSize(88, 32))
        font1 = QFont()
        font1.setFamilies([u"Segoe UI"])
        font1.setPointSize(11)
        self.add_pb.setFont(font1)

        self.btn_panel.addWidget(self.add_pb)

        self.delete_pb = QPushButton(self.content_w)
        self.delete_pb.setObjectName(u"delete_pb")
        self.delete_pb.setMinimumSize(QSize(88, 32))
        self.delete_pb.setMaximumSize(QSize(88, 32))
        self.delete_pb.setFont(font1)

        self.btn_panel.addWidget(self.delete_pb)

        self.rename_pb = QPushButton(self.content_w)
        self.rename_pb.setObjectName(u"rename_pb")
        self.rename_pb.setMinimumSize(QSize(88, 32))
        self.rename_pb.setMaximumSize(QSize(88, 32))
        self.rename_pb.setFont(font1)

        self.btn_panel.addWidget(self.rename_pb)

        self.btn_mid_spacer = QSpacerItem(20, 8, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)

        self.btn_panel.addItem(self.btn_mid_spacer)

        self.up_pb = QPushButton(self.content_w)
        self.up_pb.setObjectName(u"up_pb")
        self.up_pb.setMinimumSize(QSize(88, 32))
        self.up_pb.setMaximumSize(QSize(88, 32))
        self.up_pb.setFont(font1)

        self.btn_panel.addWidget(self.up_pb)

        self.down_pb = QPushButton(self.content_w)
        self.down_pb.setObjectName(u"down_pb")
        self.down_pb.setMinimumSize(QSize(88, 32))
        self.down_pb.setMaximumSize(QSize(88, 32))
        self.down_pb.setFont(font1)

        self.btn_panel.addWidget(self.down_pb)

        self.btn_spacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.btn_panel.addItem(self.btn_spacer)


        self.main_row.addLayout(self.btn_panel)


        self.content_layout.addLayout(self.main_row)

        self.bottom_row = QHBoxLayout()
        self.bottom_row.setSpacing(8)
        self.bottom_row.setObjectName(u"bottom_row")
        self.count_l = QLabel(self.content_w)
        self.count_l.setObjectName(u"count_l")

        self.bottom_row.addWidget(self.count_l)

        self.bottom_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.bottom_row.addItem(self.bottom_spacer)

        self.ok_pb = QPushButton(self.content_w)
        self.ok_pb.setObjectName(u"ok_pb")
        self.ok_pb.setMinimumSize(QSize(80, 32))
        self.ok_pb.setMaximumSize(QSize(80, 32))
        self.ok_pb.setFont(font1)

        self.bottom_row.addWidget(self.ok_pb)

        self.cancel_pb = QPushButton(self.content_w)
        self.cancel_pb.setObjectName(u"cancel_pb")
        self.cancel_pb.setMinimumSize(QSize(80, 32))
        self.cancel_pb.setMaximumSize(QSize(80, 32))
        self.cancel_pb.setFont(font1)

        self.bottom_row.addWidget(self.cancel_pb)


        self.content_layout.addLayout(self.bottom_row)


        self.root_layout.addWidget(self.content_w)


        self.retranslateUi(ClassManager)

        self.ok_pb.setDefault(True)


        QMetaObject.connectSlotsByName(ClassManager)
    # setupUi

    def retranslateUi(self, ClassManager):
        ClassManager.setWindowTitle(QCoreApplication.translate("ClassManager", u"\u79cd\u7c7b\u7ba1\u7406", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("ClassManager", u"\u79cd\u7c7b\u7ba1\u7406", None))
        self.Close_pb.setText("")
        self.hint_l.setText(QCoreApplication.translate("ClassManager", u"\u62d6\u62fd\u5217\u8868\u9879\u53ef\u8c03\u6574\u987a\u5e8f\uff1b\u53cc\u51fb\u53ef\u91cd\u547d\u540d\u3002", None))
        self.add_pb.setText(QCoreApplication.translate("ClassManager", u"\u6dfb\u52a0", None))
        self.delete_pb.setText(QCoreApplication.translate("ClassManager", u"\u5220\u9664", None))
        self.rename_pb.setText(QCoreApplication.translate("ClassManager", u"\u91cd\u547d\u540d", None))
        self.up_pb.setText(QCoreApplication.translate("ClassManager", u"\u2191 \u4e0a\u79fb", None))
        self.down_pb.setText(QCoreApplication.translate("ClassManager", u"\u2193 \u4e0b\u79fb", None))
        self.count_l.setText(QCoreApplication.translate("ClassManager", u"\u5171 0 \u4e2a\u79cd\u7c7b", None))
        self.ok_pb.setText(QCoreApplication.translate("ClassManager", u"\u786e\u5b9a", None))
        self.cancel_pb.setText(QCoreApplication.translate("ClassManager", u"\u53d6\u6d88", None))
    # retranslateUi

