# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'levels_augmentQT.ui'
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
    QDoubleSpinBox, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QSlider, QSpacerItem, QSpinBox, QVBoxLayout,
    QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(313, 508)
        self.gridLayout_4 = QGridLayout(Dialog)
        self.gridLayout_4.setSpacing(0)
        self.gridLayout_4.setObjectName(u"gridLayout_4")
        self.gridLayout_4.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.Head_layout = QGridLayout(self.widget)
        self.Head_layout.setObjectName(u"Head_layout")
        self.Head_layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(self.widget)
        self.label.setObjectName(u"label")
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(10)
        font.setBold(True)
        self.label.setFont(font)

        self.Head_layout.addWidget(self.label, 1, 0, 1, 1)

        self.Channels_cbb = QComboBox(self.widget)
        self.Channels_cbb.addItem("")
        self.Channels_cbb.addItem("")
        self.Channels_cbb.addItem("")
        self.Channels_cbb.addItem("")
        self.Channels_cbb.setObjectName(u"Channels_cbb")
        self.Channels_cbb.setStyleSheet(u"")

        self.Head_layout.addWidget(self.Channels_cbb, 1, 1, 1, 1)

        self.Init_pb = QPushButton(self.widget)
        self.Init_pb.setObjectName(u"Init_pb")
        self.Init_pb.setMinimumSize(QSize(80, 28))
        self.Init_pb.setMaximumSize(QSize(80, 28))
        font1 = QFont()
        font1.setFamilies([u"Arial"])
        font1.setPointSize(10)
        font1.setBold(False)
        self.Init_pb.setFont(font1)

        self.Head_layout.addWidget(self.Init_pb, 1, 2, 1, 1)

        self.Hide_augment_cb = QCheckBox(self.widget)
        self.Hide_augment_cb.setObjectName(u"Hide_augment_cb")

        self.Head_layout.addWidget(self.Hide_augment_cb, 1, 3, 1, 1)

        self.groupBox = QGroupBox(self.widget)
        self.groupBox.setObjectName(u"groupBox")
        self.groupBox.setFont(font)
        self.gridLayout = QGridLayout(self.groupBox)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setHorizontalSpacing(5)
        self.gridLayout.setVerticalSpacing(1)
        self.gridLayout.setContentsMargins(5, 2, 5, 2)
        self.In_shadow_sb = QSpinBox(self.groupBox)
        self.In_shadow_sb.setObjectName(u"In_shadow_sb")
        self.In_shadow_sb.setFont(font)
        self.In_shadow_sb.setMaximum(255)

        self.gridLayout.addWidget(self.In_shadow_sb, 3, 1, 1, 1)

        self.horizontalSpacer = QSpacerItem(75, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 3, 2, 1, 1)

        self.In_gray_dsb = QDoubleSpinBox(self.groupBox)
        self.In_gray_dsb.setObjectName(u"In_gray_dsb")
        self.In_gray_dsb.setFont(font1)
        self.In_gray_dsb.setMinimum(0.010000000000000)
        self.In_gray_dsb.setMaximum(9.990000000000000)
        self.In_gray_dsb.setValue(1.000000000000000)

        self.gridLayout.addWidget(self.In_gray_dsb, 3, 3, 1, 1)

        self.widget_2 = QWidget(self.groupBox)
        self.widget_2.setObjectName(u"widget_2")
        self.verticalLayout = QVBoxLayout(self.widget_2)
        self.verticalLayout.setSpacing(1)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(1, 1, 1, 1)
        self.In_shadow_hs = QSlider(self.widget_2)
        self.In_shadow_hs.setObjectName(u"In_shadow_hs")
        self.In_shadow_hs.setStyleSheet(u"")
        self.In_shadow_hs.setMaximum(255)
        self.In_shadow_hs.setOrientation(Qt.Orientation.Horizontal)

        self.verticalLayout.addWidget(self.In_shadow_hs)

        self.In_gray_hs = QSlider(self.widget_2)
        self.In_gray_hs.setObjectName(u"In_gray_hs")
        self.In_gray_hs.setStyleSheet(u"")
        self.In_gray_hs.setMinimum(1)
        self.In_gray_hs.setMaximum(999)
        self.In_gray_hs.setValue(128)
        self.In_gray_hs.setOrientation(Qt.Orientation.Horizontal)

        self.verticalLayout.addWidget(self.In_gray_hs)

        self.In_light_hs = QSlider(self.widget_2)
        self.In_light_hs.setObjectName(u"In_light_hs")
        self.In_light_hs.setStyleSheet(u"")
        self.In_light_hs.setMaximum(255)
        self.In_light_hs.setValue(255)
        self.In_light_hs.setOrientation(Qt.Orientation.Horizontal)

        self.verticalLayout.addWidget(self.In_light_hs)


        self.gridLayout.addWidget(self.widget_2, 2, 0, 1, 7)

        self.In_light_sb = QSpinBox(self.groupBox)
        self.In_light_sb.setObjectName(u"In_light_sb")
        self.In_light_sb.setFont(font)
        self.In_light_sb.setMaximum(255)
        self.In_light_sb.setValue(255)

        self.gridLayout.addWidget(self.In_light_sb, 3, 5, 1, 1)

        self.Hist_show_F = QFrame(self.groupBox)
        self.Hist_show_F.setObjectName(u"Hist_show_F")
        self.Hist_show_F.setMinimumSize(QSize(0, 150))
        self.Hist_show_F.setBaseSize(QSize(0, 0))
        self.Hist_show_F.setFrameShape(QFrame.Shape.StyledPanel)
        self.Hist_show_F.setFrameShadow(QFrame.Shadow.Plain)

        self.gridLayout.addWidget(self.Hist_show_F, 0, 0, 1, 7)

        self.label_5 = QLabel(self.groupBox)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setMinimumSize(QSize(0, 25))
        self.label_5.setStyleSheet(u"background-color: qlineargradient(spread:pad,x1:0, y1:0, x2:1, y2:0,stop:0 #232323,stop:1 #FFFFFF);")

        self.gridLayout.addWidget(self.label_5, 1, 0, 1, 7)

        self.horizontalSpacer_2 = QSpacerItem(76, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer_2, 3, 4, 1, 1)


        self.Head_layout.addWidget(self.groupBox, 2, 0, 1, 4)

        self.groupBox_2 = QGroupBox(self.widget)
        self.groupBox_2.setObjectName(u"groupBox_2")
        self.groupBox_2.setFont(font)
        self.gridLayout_2 = QGridLayout(self.groupBox_2)
        self.gridLayout_2.setSpacing(1)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setContentsMargins(5, 2, 5, 2)
        self.widget_3 = QWidget(self.groupBox_2)
        self.widget_3.setObjectName(u"widget_3")
        self.verticalLayout_2 = QVBoxLayout(self.widget_3)
        self.verticalLayout_2.setSpacing(2)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.Out_shadow_hs = QSlider(self.widget_3)
        self.Out_shadow_hs.setObjectName(u"Out_shadow_hs")
        self.Out_shadow_hs.setStyleSheet(u"")
        self.Out_shadow_hs.setMaximum(255)
        self.Out_shadow_hs.setOrientation(Qt.Orientation.Horizontal)

        self.verticalLayout_2.addWidget(self.Out_shadow_hs)

        self.Out_light_hs = QSlider(self.widget_3)
        self.Out_light_hs.setObjectName(u"Out_light_hs")
        self.Out_light_hs.setStyleSheet(u"")
        self.Out_light_hs.setMaximum(255)
        self.Out_light_hs.setValue(255)
        self.Out_light_hs.setOrientation(Qt.Orientation.Horizontal)

        self.verticalLayout_2.addWidget(self.Out_light_hs)


        self.gridLayout_2.addWidget(self.widget_3, 1, 0, 1, 5)

        self.Out_light_sb = QSpinBox(self.groupBox_2)
        self.Out_light_sb.setObjectName(u"Out_light_sb")
        self.Out_light_sb.setFont(font)
        self.Out_light_sb.setMaximum(255)
        self.Out_light_sb.setValue(255)

        self.gridLayout_2.addWidget(self.Out_light_sb, 2, 3, 1, 1)

        self.label_2 = QLabel(self.groupBox_2)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setMinimumSize(QSize(0, 25))
        self.label_2.setStyleSheet(u"background-color: qlineargradient(spread:pad,x1:0, y1:0, x2:1, y2:0,stop:0 #232323,stop:1 #FFFFFF);")

        self.gridLayout_2.addWidget(self.label_2, 0, 0, 1, 5)

        self.horizontalSpacer_3 = QSpacerItem(225, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_2.addItem(self.horizontalSpacer_3, 2, 2, 1, 1)

        self.Out_shadow_sb = QSpinBox(self.groupBox_2)
        self.Out_shadow_sb.setObjectName(u"Out_shadow_sb")
        self.Out_shadow_sb.setFont(font)
        self.Out_shadow_sb.setMaximum(255)

        self.gridLayout_2.addWidget(self.Out_shadow_sb, 2, 1, 1, 1)


        self.Head_layout.addWidget(self.groupBox_2, 3, 0, 1, 4)

        self.verticalSpacer = QSpacerItem(60, 1, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.Head_layout.addItem(self.verticalSpacer, 4, 0, 1, 1)

        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.horizontalLayout = QHBoxLayout(self.Dialog_head_f)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.horizontalLayout.setContentsMargins(0, 0, 0, 0)
        self.Dialog_logo_l = QLabel(self.Dialog_head_f)
        self.Dialog_logo_l.setObjectName(u"Dialog_logo_l")
        self.Dialog_logo_l.setEnabled(True)
        self.Dialog_logo_l.setMinimumSize(QSize(32, 32))
        self.Dialog_logo_l.setMaximumSize(QSize(32, 32))

        self.horizontalLayout.addWidget(self.Dialog_logo_l)

        self.Dialog_title_l = QLabel(self.Dialog_head_f)
        self.Dialog_title_l.setObjectName(u"Dialog_title_l")
        self.Dialog_title_l.setMinimumSize(QSize(0, 0))
        self.Dialog_title_l.setMaximumSize(QSize(16777215, 32))

        self.horizontalLayout.addWidget(self.Dialog_title_l)

        self.horizontalSpacer_7 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer_7)

        self.Close_pb = QPushButton(self.Dialog_head_f)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.horizontalLayout.addWidget(self.Close_pb)


        self.Head_layout.addWidget(self.Dialog_head_f, 0, 0, 1, 4)


        self.gridLayout_4.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.label.setText(QCoreApplication.translate("Dialog", u"\u901a\u9053", None))
        self.Channels_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"RGB", None))
        self.Channels_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"R", None))
        self.Channels_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"G", None))
        self.Channels_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"B", None))

#if QT_CONFIG(tooltip)
        self.Channels_cbb.setToolTip(QCoreApplication.translate("Dialog", u"\u56fe\u50cf\u989c\u8272\u901a\u9053", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.Init_pb.setToolTip(QCoreApplication.translate("Dialog", u"\u521d\u59cb\u5316", None))
#endif // QT_CONFIG(tooltip)
        self.Init_pb.setText(QCoreApplication.translate("Dialog", u"\u521d\u59cb\u5316", None))
#if QT_CONFIG(tooltip)
        self.Hide_augment_cb.setToolTip(QCoreApplication.translate("Dialog", u"\u9690\u85cf\u8272\u9636\u589e\u5f3a\uff0c\u6807\u6ce8\u7a97\u53e3\u6062\u590d\u663e\u793a\u539f\u56fe", None))
#endif // QT_CONFIG(tooltip)
        self.Hide_augment_cb.setText(QCoreApplication.translate("Dialog", u"\u9690\u85cf", None))
        self.groupBox.setTitle(QCoreApplication.translate("Dialog", u"\u8f93\u5165\u8272\u9636", None))
#if QT_CONFIG(tooltip)
        self.In_shadow_hs.setToolTip(QCoreApplication.translate("Dialog", u"\u8f93\u5165\u9ed1\u573a\u9608\u503c\uff1a\u9ed1\u7684\u66f4\u9ed1", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.In_gray_hs.setToolTip(QCoreApplication.translate("Dialog", u"\u8f93\u5165\u7070\u573a\u503c\uff1a\u7070\u7684\u53d8\u4eae\u6216\u53d8\u6697", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.In_light_hs.setToolTip(QCoreApplication.translate("Dialog", u"\u8f93\u5165\u767d\u573a\u9608\u503c\uff1a\u767d\u7684\u66f4\u767d", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.Hist_show_F.setToolTip(QCoreApplication.translate("Dialog", u"\u56fe\u50cf\u7070\u9636\u56fe", None))
#endif // QT_CONFIG(tooltip)
        self.label_5.setText("")
        self.groupBox_2.setTitle(QCoreApplication.translate("Dialog", u"\u8f93\u51fa\u8272\u9636", None))
#if QT_CONFIG(tooltip)
        self.Out_shadow_hs.setToolTip(QCoreApplication.translate("Dialog", u"\u8f93\u51fa\u9ed1\u573a\u9608\u503c\uff1a\u9ed1\u7684\u53d8\u767d", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.Out_light_hs.setToolTip(QCoreApplication.translate("Dialog", u"\u8f93\u51fa\u767d\u573a\u9608\u503c\uff1a\u767d\u7684\u53d8\u9ed1", None))
#endif // QT_CONFIG(tooltip)
        self.label_2.setText("")
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u8272\u9636", None))
        self.Close_pb.setText("")
    # retranslateUi

