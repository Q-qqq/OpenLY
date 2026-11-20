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
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog,
    QFrame, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton,
    QSizePolicy, QSpacerItem, QSplitter, QVBoxLayout,
    QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(1080, 800)
        Dialog.setMinimumSize(QSize(820, 520))
        self.gridLayout = QGridLayout(Dialog)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_2 = QGridLayout(self.widget)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setHorizontalSpacing(8)
        self.gridLayout_2.setVerticalSpacing(6)
        self.gridLayout_2.setContentsMargins(9, 0, 9, 9)
        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
        self.Head_layout.setSpacing(10)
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

        self.Level_l = QLabel(self.Dialog_head_f)
        self.Level_l.setObjectName(u"Level_l")

        self.Head_layout.addWidget(self.Level_l)

        self.Level_cbb = QComboBox(self.Dialog_head_f)
        self.Level_cbb.setObjectName(u"Level_cbb")
        self.Level_cbb.setMinimumSize(QSize(96, 0))

        self.Head_layout.addWidget(self.Level_cbb)

        self.Close_pb = QPushButton(self.Dialog_head_f)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Close_pb)


        self.gridLayout_2.addWidget(self.Dialog_head_f, 0, 0, 1, 4)

        self.Toolbar_layout = QHBoxLayout()
        self.Toolbar_layout.setSpacing(8)
        self.Toolbar_layout.setObjectName(u"Toolbar_layout")
        self.Toolbar_layout.setContentsMargins(0, 4, 0, 0)
        self.Search_le = QLineEdit(self.widget)
        self.Search_le.setObjectName(u"Search_le")
        self.Search_le.setMinimumSize(QSize(180, 26))
        self.Search_le.setMaximumSize(QSize(280, 26))
        self.Search_le.setClearButtonEnabled(True)

        self.Toolbar_layout.addWidget(self.Search_le)

        self.PresetMenu_pb = QPushButton(self.widget)
        self.PresetMenu_pb.setObjectName(u"PresetMenu_pb")
        self.PresetMenu_pb.setMinimumSize(QSize(110, 26))

        self.Toolbar_layout.addWidget(self.PresetMenu_pb)

        self.AddPreset_pb = QPushButton(self.widget)
        self.AddPreset_pb.setObjectName(u"AddPreset_pb")
        self.AddPreset_pb.setMinimumSize(QSize(110, 26))

        self.Toolbar_layout.addWidget(self.AddPreset_pb)

        self.ToggleAll_pb = QPushButton(self.widget)
        self.ToggleAll_pb.setObjectName(u"ToggleAll_pb")
        self.ToggleAll_pb.setMinimumSize(QSize(84, 26))

        self.Toolbar_layout.addWidget(self.ToggleAll_pb)

        self.Dev_cb = QCheckBox(self.widget)
        self.Dev_cb.setObjectName(u"Dev_cb")

        self.Toolbar_layout.addWidget(self.Dev_cb)

        self.toolbar_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Toolbar_layout.addItem(self.toolbar_spacer)

        self.Reset_pb = QPushButton(self.widget)
        self.Reset_pb.setObjectName(u"Reset_pb")
        self.Reset_pb.setMinimumSize(QSize(72, 26))
        self.Reset_pb.setMaximumSize(QSize(88, 26))

        self.Toolbar_layout.addWidget(self.Reset_pb)


        self.gridLayout_2.addLayout(self.Toolbar_layout, 1, 0, 1, 4)

        self.Nav_splitter = QSplitter(self.widget)
        self.Nav_splitter.setObjectName(u"Nav_splitter")
        self.Nav_splitter.setOrientation(Qt.Horizontal)
        self.Nav_splitter.setChildrenCollapsible(False)
        self.Nav_lw = QListWidget(self.Nav_splitter)
        self.Nav_lw.setObjectName(u"Nav_lw")
        self.Nav_lw.setMinimumSize(QSize(130, 0))
        self.Nav_lw.setMaximumSize(QSize(200, 16777215))
        self.Nav_lw.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.Nav_splitter.addWidget(self.Nav_lw)
        self.Args_f = QFrame(self.Nav_splitter)
        self.Args_f.setObjectName(u"Args_f")
        self.Args_f.setFrameShape(QFrame.Shape.NoFrame)
        self.Args_f.setFrameShadow(QFrame.Shadow.Plain)
        self.Args_layout = QVBoxLayout(self.Args_f)
        self.Args_layout.setSpacing(0)
        self.Args_layout.setObjectName(u"Args_layout")
        self.Args_layout.setContentsMargins(0, 0, 0, 0)
        self.Nav_splitter.addWidget(self.Args_f)

        self.gridLayout_2.addWidget(self.Nav_splitter, 2, 0, 1, 4)

        self.Status_l = QLabel(self.widget)
        self.Status_l.setObjectName(u"Status_l")
        self.Status_l.setMinimumSize(QSize(0, 32))

        self.gridLayout_2.addWidget(self.Status_l, 3, 0, 1, 2)

        self.Cancel_pb = QPushButton(self.widget)
        self.Cancel_pb.setObjectName(u"Cancel_pb")
        self.Cancel_pb.setMinimumSize(QSize(72, 32))
        self.Cancel_pb.setMaximumSize(QSize(88, 32))

        self.gridLayout_2.addWidget(self.Cancel_pb, 3, 2, 1, 1)

        self.Ok_pb = QPushButton(self.widget)
        self.Ok_pb.setObjectName(u"Ok_pb")
        self.Ok_pb.setMinimumSize(QSize(88, 32))
        self.Ok_pb.setMaximumSize(QSize(104, 32))

        self.gridLayout_2.addWidget(self.Ok_pb, 3, 3, 1, 1)

        self.gridLayout_2.setRowStretch(2, 1)
        self.gridLayout_2.setColumnStretch(0, 1)

        self.gridLayout.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"\u53c2\u6570\u914d\u7f6e", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u53c2\u6570", None))
        self.Level_l.setText(QCoreApplication.translate("Dialog", u"\u7ecf\u9a8c\u7b49\u7ea7", None))
        self.Close_pb.setText("")
        self.Search_le.setPlaceholderText(QCoreApplication.translate("Dialog", u"\u641c\u7d22\u53c2\u6570\u540d\u79f0\u6216\u952e\u540d\u2026", None))
#if QT_CONFIG(tooltip)
        self.PresetMenu_pb.setToolTip(QCoreApplication.translate("Dialog", u"\u6309\u300c\u7efc\u5408 / \u529f\u80fd / \u6536\u655b\u901f\u5ea6 / \u6570\u636e\u589e\u5f3a / \u81ea\u5b9a\u4e49\u300d\u5957\u7528\u9884\u8bbe\u53c2\u6570", None))
#endif // QT_CONFIG(tooltip)
        self.PresetMenu_pb.setText(QCoreApplication.translate("Dialog", u"\u5957\u7528\u9884\u8bbe \u25be", None))
#if QT_CONFIG(tooltip)
        self.AddPreset_pb.setToolTip(QCoreApplication.translate("Dialog", u"\u628a\u5f53\u524d\u76f8\u5bf9\u9ed8\u8ba4\u503c\u6709\u6539\u52a8\u7684\u53c2\u6570\u4fdd\u5b58\u5230\u300c\u81ea\u5b9a\u4e49\u300d\uff0c\u53ea\u9700\u586b\u5199\u540d\u79f0", None))
#endif // QT_CONFIG(tooltip)
        self.AddPreset_pb.setText(QCoreApplication.translate("Dialog", u"\u6dfb\u52a0\u5230\u9884\u8bbe", None))
#if QT_CONFIG(tooltip)
        self.ToggleAll_pb.setToolTip(QCoreApplication.translate("Dialog", u"\u4e00\u6b21\u6027\u6298\u53e0\u6216\u5c55\u5f00\u5168\u90e8\u53c2\u6570\u5206\u7ec4", None))
#endif // QT_CONFIG(tooltip)
        self.ToggleAll_pb.setText(QCoreApplication.translate("Dialog", u"\u5168\u90e8\u6298\u53e0", None))
#if QT_CONFIG(tooltip)
        self.Dev_cb.setToolTip(QCoreApplication.translate("Dialog", u"\u663e\u793a\u6bcf\u4e2a\u53c2\u6570\u7684\u7c7b\u578b\u6807\u6ce8\u4e0e\u9ed8\u8ba4\u503c\uff0c\u4fbf\u4e8e\u5bf9\u7167 Ultralytics \u6587\u6863", None))
#endif // QT_CONFIG(tooltip)
        self.Dev_cb.setText(QCoreApplication.translate("Dialog", u"\u663e\u793a\u7c7b\u578b", None))
#if QT_CONFIG(tooltip)
        self.Reset_pb.setToolTip(QCoreApplication.translate("Dialog", u"\u5c06\u6240\u6709\u53c2\u6570\u6062\u590d\u4e3a\u9ed8\u8ba4\u503c", None))
#endif // QT_CONFIG(tooltip)
        self.Reset_pb.setText(QCoreApplication.translate("Dialog", u"\u91cd\u7f6e", None))
        self.Status_l.setText("")
        self.Cancel_pb.setText(QCoreApplication.translate("Dialog", u"\u53d6\u6d88", None))
        self.Ok_pb.setProperty(u"role", QCoreApplication.translate("Dialog", u"primary", None))
        self.Ok_pb.setText(QCoreApplication.translate("Dialog", u"\u786e\u5b9a", None))
    # retranslateUi

