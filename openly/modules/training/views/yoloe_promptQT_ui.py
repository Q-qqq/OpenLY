# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'yoloe_promptQT.ui'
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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog,
    QFrame, QHBoxLayout, QLabel, QListView,
    QListWidget, QListWidgetItem, QPushButton, QSizePolicy,
    QSlider, QSpacerItem, QVBoxLayout, QWidget)

class Ui_YoloePrompt(object):
    def setupUi(self, YoloePrompt):
        if not YoloePrompt.objectName():
            YoloePrompt.setObjectName(u"YoloePrompt")
        YoloePrompt.resize(960, 680)
        YoloePrompt.setMinimumSize(QSize(720, 480))
        self.root_layout = QVBoxLayout(YoloePrompt)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.Window_head_w = QWidget(YoloePrompt)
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

        self.content_w = QWidget(YoloePrompt)
        self.content_w.setObjectName(u"content_w")
        self.content_layout = QVBoxLayout(self.content_w)
        self.content_layout.setSpacing(8)
        self.content_layout.setObjectName(u"content_layout")
        self.content_layout.setContentsMargins(12, 8, 12, 12)
        self.Hint_l = QLabel(self.content_w)
        self.Hint_l.setObjectName(u"Hint_l")
        self.Hint_l.setWordWrap(True)

        self.content_layout.addWidget(self.Hint_l)

        self.toolbar_row = QHBoxLayout()
        self.toolbar_row.setSpacing(8)
        self.toolbar_row.setObjectName(u"toolbar_row")
        self.Prompt_mode_l = QLabel(self.content_w)
        self.Prompt_mode_l.setObjectName(u"Prompt_mode_l")

        self.toolbar_row.addWidget(self.Prompt_mode_l)

        self.Prompt_mode_cb = QComboBox(self.content_w)
        self.Prompt_mode_cb.addItem("")
        self.Prompt_mode_cb.addItem("")
        self.Prompt_mode_cb.setObjectName(u"Prompt_mode_cb")
        self.Prompt_mode_cb.setMinimumSize(QSize(100, 0))

        self.toolbar_row.addWidget(self.Prompt_mode_cb)

        self.Thumb_size_l = QLabel(self.content_w)
        self.Thumb_size_l.setObjectName(u"Thumb_size_l")

        self.toolbar_row.addWidget(self.Thumb_size_l)

        self.Thumb_size_hs = QSlider(self.content_w)
        self.Thumb_size_hs.setObjectName(u"Thumb_size_hs")
        self.Thumb_size_hs.setMinimumSize(QSize(160, 0))
        self.Thumb_size_hs.setMinimum(120)
        self.Thumb_size_hs.setMaximum(480)
        self.Thumb_size_hs.setSingleStep(20)
        self.Thumb_size_hs.setPageStep(40)
        self.Thumb_size_hs.setValue(180)
        self.Thumb_size_hs.setOrientation(Qt.Orientation.Horizontal)

        self.toolbar_row.addWidget(self.Thumb_size_hs)

        self.Thumb_px_l = QLabel(self.content_w)
        self.Thumb_px_l.setObjectName(u"Thumb_px_l")
        self.Thumb_px_l.setMinimumSize(QSize(56, 0))

        self.toolbar_row.addWidget(self.Thumb_px_l)

        self.toolbar_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.toolbar_row.addItem(self.toolbar_spacer)

        self.Select_all_pb = QPushButton(self.content_w)
        self.Select_all_pb.setObjectName(u"Select_all_pb")

        self.toolbar_row.addWidget(self.Select_all_pb)


        self.content_layout.addLayout(self.toolbar_row)

        self.body_row = QHBoxLayout()
        self.body_row.setSpacing(8)
        self.body_row.setObjectName(u"body_row")
        self.prompt_column = QVBoxLayout()
        self.prompt_column.setSpacing(8)
        self.prompt_column.setObjectName(u"prompt_column")
        self.Prompts_lw = QListWidget(self.content_w)
        self.Prompts_lw.setObjectName(u"Prompts_lw")
        self.Prompts_lw.setMinimumSize(QSize(180, 0))
        self.Prompts_lw.setMaximumSize(QSize(240, 16777215))

        self.prompt_column.addWidget(self.Prompts_lw)

        self.prompt_buttons = QHBoxLayout()
        self.prompt_buttons.setSpacing(8)
        self.prompt_buttons.setObjectName(u"prompt_buttons")
        self.New_prompt_pb = QPushButton(self.content_w)
        self.New_prompt_pb.setObjectName(u"New_prompt_pb")

        self.prompt_buttons.addWidget(self.New_prompt_pb)

        self.Delete_prompt_pb = QPushButton(self.content_w)
        self.Delete_prompt_pb.setObjectName(u"Delete_prompt_pb")

        self.prompt_buttons.addWidget(self.Delete_prompt_pb)


        self.prompt_column.addLayout(self.prompt_buttons)

        self.prompt_column.setStretch(0, 1)

        self.body_row.addLayout(self.prompt_column)

        self.Images_lv = QListView(self.content_w)
        self.Images_lv.setObjectName(u"Images_lv")
        self.Images_lv.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        self.body_row.addWidget(self.Images_lv)

        self.body_row.setStretch(1, 1)

        self.content_layout.addLayout(self.body_row)

        self.button_row = QHBoxLayout()
        self.button_row.setSpacing(12)
        self.button_row.setObjectName(u"button_row")
        self.button_row.setContentsMargins(-1, 4, -1, -1)
        self.button_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.button_row.addItem(self.button_spacer)

        self.Cancel_pb = QPushButton(self.content_w)
        self.Cancel_pb.setObjectName(u"Cancel_pb")
        self.Cancel_pb.setMinimumSize(QSize(72, 32))
        self.Cancel_pb.setMaximumSize(QSize(88, 32))
        self.Cancel_pb.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        self.button_row.addWidget(self.Cancel_pb)

        self.Ok_pb = QPushButton(self.content_w)
        self.Ok_pb.setObjectName(u"Ok_pb")
        self.Ok_pb.setMinimumSize(QSize(88, 32))
        self.Ok_pb.setMaximumSize(QSize(104, 32))
        self.Ok_pb.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        self.button_row.addWidget(self.Ok_pb)


        self.content_layout.addLayout(self.button_row)

        self.content_layout.setStretch(2, 1)

        self.root_layout.addWidget(self.content_w)


        self.retranslateUi(YoloePrompt)

        QMetaObject.connectSlotsByName(YoloePrompt)
    # setupUi

    def retranslateUi(self, YoloePrompt):
        YoloePrompt.setWindowTitle(QCoreApplication.translate("YoloePrompt", u"\u9009\u62e9\u89c6\u89c9\u793a\u4f8b", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("YoloePrompt", u"\u9009\u62e9\u89c6\u89c9\u793a\u4f8b", None))
        self.Close_pb.setText("")
        self.Hint_l.setText(QCoreApplication.translate("YoloePrompt", u"\u70b9\u51fb\u56fe\u50cf\u4ee5\u9009\u62e9\u89c6\u89c9\u793a\u4f8b\u3002\u6ca1\u6709\u6807\u6ce8\u7684\u56fe\u50cf\u4e0d\u80fd\u4f5c\u4e3a\u793a\u4f8b\u3002", None))
        self.Prompt_mode_l.setText(QCoreApplication.translate("YoloePrompt", u"\u793a\u4f8b\u65b9\u5f0f", None))
        self.Prompt_mode_cb.setItemText(0, QCoreApplication.translate("YoloePrompt", u"text", None))
        self.Prompt_mode_cb.setItemText(1, QCoreApplication.translate("YoloePrompt", u"visual", None))

        self.Thumb_size_l.setText(QCoreApplication.translate("YoloePrompt", u"\u56fe\u50cf\u5927\u5c0f", None))
        self.Thumb_px_l.setText(QCoreApplication.translate("YoloePrompt", u"180 px", None))
        self.Select_all_pb.setText(QCoreApplication.translate("YoloePrompt", u"\u5168\u9009", None))
        self.New_prompt_pb.setText(QCoreApplication.translate("YoloePrompt", u"\u65b0\u5efa", None))
        self.Delete_prompt_pb.setText(QCoreApplication.translate("YoloePrompt", u"\u5220\u9664", None))
        self.Cancel_pb.setText(QCoreApplication.translate("YoloePrompt", u"\u53d6\u6d88", None))
        self.Ok_pb.setProperty(u"role", QCoreApplication.translate("YoloePrompt", u"primary", None))
        self.Ok_pb.setText(QCoreApplication.translate("YoloePrompt", u"\u786e\u5b9a", None))
    # retranslateUi

