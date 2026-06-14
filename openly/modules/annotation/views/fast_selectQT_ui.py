# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'fast_selectQT.ui'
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
    QPushButton, QSizePolicy, QSlider, QSpacerItem,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(622, 242)
        self.gridLayout_3 = QGridLayout(Dialog)
        self.gridLayout_3.setSpacing(0)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.Window_head_w = QWidget(Dialog)
        self.Window_head_w.setObjectName(u"Window_head_w")
        self.Window_head_w.setMinimumSize(QSize(0, 30))
        self.verticalLayout = QVBoxLayout(self.Window_head_w)
        self.verticalLayout.setSpacing(0)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.Window_head_w)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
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

        self.Dialog_close_pb = QPushButton(self.Dialog_head_f)
        self.Dialog_close_pb.setObjectName(u"Dialog_close_pb")
        self.Dialog_close_pb.setMinimumSize(QSize(32, 32))
        self.Dialog_close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_close_pb)


        self.verticalLayout.addWidget(self.Dialog_head_f)

        self.Fast_sel_methods_tw = QTabWidget(self.Window_head_w)
        self.Fast_sel_methods_tw.setObjectName(u"Fast_sel_methods_tw")
        self.threshold_tab = QWidget()
        self.threshold_tab.setObjectName(u"threshold_tab")
        self.gridLayout_2 = QGridLayout(self.threshold_tab)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setHorizontalSpacing(0)
        self.gridLayout_2.setVerticalSpacing(15)
        self.gridLayout_2.setContentsMargins(-1, 20, -1, -1)
        self.label_3 = QLabel(self.threshold_tab)
        self.label_3.setObjectName(u"label_3")

        self.gridLayout_2.addWidget(self.label_3, 0, 0, 1, 1)

        self.Thre_lo_th_hs = QSlider(self.threshold_tab)
        self.Thre_lo_th_hs.setObjectName(u"Thre_lo_th_hs")
        self.Thre_lo_th_hs.setStyleSheet(u"")
        self.Thre_lo_th_hs.setMaximum(255)
        self.Thre_lo_th_hs.setOrientation(Qt.Orientation.Horizontal)

        self.gridLayout_2.addWidget(self.Thre_lo_th_hs, 0, 1, 1, 3)

        self.Thre_lo_th_sb = QSpinBox(self.threshold_tab)
        self.Thre_lo_th_sb.setObjectName(u"Thre_lo_th_sb")
        self.Thre_lo_th_sb.setMaximum(255)

        self.gridLayout_2.addWidget(self.Thre_lo_th_sb, 0, 4, 1, 1)

        self.label_4 = QLabel(self.threshold_tab)
        self.label_4.setObjectName(u"label_4")

        self.gridLayout_2.addWidget(self.label_4, 1, 0, 1, 1)

        self.Thre_up_th_hs = QSlider(self.threshold_tab)
        self.Thre_up_th_hs.setObjectName(u"Thre_up_th_hs")
        self.Thre_up_th_hs.setStyleSheet(u"")
        self.Thre_up_th_hs.setMaximum(255)
        self.Thre_up_th_hs.setValue(255)
        self.Thre_up_th_hs.setOrientation(Qt.Orientation.Horizontal)

        self.gridLayout_2.addWidget(self.Thre_up_th_hs, 1, 1, 1, 3)

        self.Thre_up_th_sb = QSpinBox(self.threshold_tab)
        self.Thre_up_th_sb.setObjectName(u"Thre_up_th_sb")
        self.Thre_up_th_sb.setMaximum(255)
        self.Thre_up_th_sb.setValue(255)

        self.gridLayout_2.addWidget(self.Thre_up_th_sb, 1, 4, 1, 1)

        self.horizontalSpacer = QSpacerItem(208, 17, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_2.addItem(self.horizontalSpacer, 2, 0, 1, 2)

        self.Thre_cre_sel_pb = QPushButton(self.threshold_tab)
        self.Thre_cre_sel_pb.setObjectName(u"Thre_cre_sel_pb")
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(10)
        self.Thre_cre_sel_pb.setFont(font)

        self.gridLayout_2.addWidget(self.Thre_cre_sel_pb, 2, 2, 1, 1)

        self.horizontalSpacer_2 = QSpacerItem(224, 17, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_2.addItem(self.horizontalSpacer_2, 2, 3, 1, 2)

        self.verticalSpacer = QSpacerItem(20, 2, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout_2.addItem(self.verticalSpacer, 3, 2, 1, 1)

        self.gridLayout_2.setColumnStretch(1, 1)
        self.gridLayout_2.setColumnStretch(3, 1)
        self.Fast_sel_methods_tw.addTab(self.threshold_tab, "")
        self.grabout_tab = QWidget()
        self.grabout_tab.setObjectName(u"grabout_tab")
        self.gridLayout = QGridLayout(self.grabout_tab)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setHorizontalSpacing(20)
        self.horizontalSpacer_9 = QSpacerItem(110, 17, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer_9, 0, 0, 1, 3)

        self.GC_invert_cb = QCheckBox(self.grabout_tab)
        self.GC_invert_cb.setObjectName(u"GC_invert_cb")

        self.gridLayout.addWidget(self.GC_invert_cb, 0, 3, 1, 1)

        self.GC_cre_sel_pb = QPushButton(self.grabout_tab)
        self.GC_cre_sel_pb.setObjectName(u"GC_cre_sel_pb")

        self.gridLayout.addWidget(self.GC_cre_sel_pb, 1, 0, 1, 1)

        self.GC_cre_mask_pb = QPushButton(self.grabout_tab)
        self.GC_cre_mask_pb.setObjectName(u"GC_cre_mask_pb")

        self.gridLayout.addWidget(self.GC_cre_mask_pb, 1, 1, 1, 1)

        self.horizontalSpacer_8 = QSpacerItem(110, 17, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer_8, 1, 2, 1, 2)

        self.verticalSpacer_3 = QSpacerItem(403, 7, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout.addItem(self.verticalSpacer_3, 2, 0, 1, 4)

        self.gridLayout.setColumnStretch(2, 1)
        self.Fast_sel_methods_tw.addTab(self.grabout_tab, "")
        self.floodfill_tab = QWidget()
        self.floodfill_tab.setObjectName(u"floodfill_tab")
        self.gridLayout_4 = QGridLayout(self.floodfill_tab)
        self.gridLayout_4.setObjectName(u"gridLayout_4")
        self.gridLayout_4.setVerticalSpacing(5)
        self.label = QLabel(self.floodfill_tab)
        self.label.setObjectName(u"label")

        self.gridLayout_4.addWidget(self.label, 1, 0, 1, 1)

        self.label_2 = QLabel(self.floodfill_tab)
        self.label_2.setObjectName(u"label_2")

        self.gridLayout_4.addWidget(self.label_2, 2, 0, 1, 1)

        self.FF_color_ch_cbb = QComboBox(self.floodfill_tab)
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.setObjectName(u"FF_color_ch_cbb")
        font1 = QFont()
        font1.setFamilies([u"Arial"])
        font1.setPointSize(8)
        self.FF_color_ch_cbb.setFont(font1)

        self.gridLayout_4.addWidget(self.FF_color_ch_cbb, 0, 5, 1, 1)

        self.FF_lo_diff_hs = QSlider(self.floodfill_tab)
        self.FF_lo_diff_hs.setObjectName(u"FF_lo_diff_hs")
        self.FF_lo_diff_hs.setStyleSheet(u"")
        self.FF_lo_diff_hs.setMaximum(255)
        self.FF_lo_diff_hs.setOrientation(Qt.Orientation.Horizontal)

        self.gridLayout_4.addWidget(self.FF_lo_diff_hs, 1, 1, 1, 4)

        self.FF_lo_diff_sb = QSpinBox(self.floodfill_tab)
        self.FF_lo_diff_sb.setObjectName(u"FF_lo_diff_sb")
        self.FF_lo_diff_sb.setMaximum(255)

        self.gridLayout_4.addWidget(self.FF_lo_diff_sb, 1, 5, 1, 1)

        self.FF_cre_sel_pb = QPushButton(self.floodfill_tab)
        self.FF_cre_sel_pb.setObjectName(u"FF_cre_sel_pb")
        self.FF_cre_sel_pb.setFont(font)

        self.gridLayout_4.addWidget(self.FF_cre_sel_pb, 3, 1, 1, 1)

        self.horizontalSpacer_5 = QSpacerItem(80, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_4.addItem(self.horizontalSpacer_5, 3, 4, 1, 2)

        self.horizontalSpacer_4 = QSpacerItem(105, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_4.addItem(self.horizontalSpacer_4, 3, 2, 1, 1)

        self.FF_up_diff_hs = QSlider(self.floodfill_tab)
        self.FF_up_diff_hs.setObjectName(u"FF_up_diff_hs")
        self.FF_up_diff_hs.setStyleSheet(u"")
        self.FF_up_diff_hs.setMaximum(255)
        self.FF_up_diff_hs.setValue(0)
        self.FF_up_diff_hs.setOrientation(Qt.Orientation.Horizontal)

        self.gridLayout_4.addWidget(self.FF_up_diff_hs, 2, 1, 1, 4)

        self.horizontalSpacer_6 = QSpacerItem(427, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_4.addItem(self.horizontalSpacer_6, 0, 0, 1, 5)

        self.FF_up_diff_sb = QSpinBox(self.floodfill_tab)
        self.FF_up_diff_sb.setObjectName(u"FF_up_diff_sb")
        self.FF_up_diff_sb.setMaximum(255)
        self.FF_up_diff_sb.setValue(0)

        self.gridLayout_4.addWidget(self.FF_up_diff_sb, 2, 5, 1, 1)

        self.FF_sel_seed_pb = QPushButton(self.floodfill_tab)
        self.FF_sel_seed_pb.setObjectName(u"FF_sel_seed_pb")
        self.FF_sel_seed_pb.setFont(font)

        self.gridLayout_4.addWidget(self.FF_sel_seed_pb, 3, 3, 1, 1)

        self.horizontalSpacer_3 = QSpacerItem(81, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_4.addItem(self.horizontalSpacer_3, 3, 0, 1, 1)

        self.verticalSpacer_2 = QSpacerItem(28, 62, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout_4.addItem(self.verticalSpacer_2, 4, 2, 1, 1)

        self.gridLayout_4.setColumnStretch(1, 1)
        self.gridLayout_4.setColumnStretch(2, 1)
        self.gridLayout_4.setColumnStretch(3, 1)
        self.Fast_sel_methods_tw.addTab(self.floodfill_tab, "")

        self.verticalLayout.addWidget(self.Fast_sel_methods_tw)

        self.horizontalLayout = QHBoxLayout()
        self.horizontalLayout.setSpacing(20)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.horizontalLayout.setContentsMargins(9, 9, 9, 9)
        self.horizontalSpacer_11 = QSpacerItem(450, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer_11)

        self.Finish_pb = QPushButton(self.Window_head_w)
        self.Finish_pb.setObjectName(u"Finish_pb")
        self.Finish_pb.setMinimumSize(QSize(45, 25))
        self.Finish_pb.setMaximumSize(QSize(123123, 13212312))
        font2 = QFont()
        font2.setFamilies([u"Arial"])
        font2.setPointSize(9)
        self.Finish_pb.setFont(font2)

        self.horizontalLayout.addWidget(self.Finish_pb)

        self.Cancel_pb = QPushButton(self.Window_head_w)
        self.Cancel_pb.setObjectName(u"Cancel_pb")
        self.Cancel_pb.setMinimumSize(QSize(45, 25))
        self.Cancel_pb.setMaximumSize(QSize(1231231, 16777215))
        self.Cancel_pb.setFont(font2)

        self.horizontalLayout.addWidget(self.Cancel_pb)


        self.verticalLayout.addLayout(self.horizontalLayout)


        self.gridLayout_3.addWidget(self.Window_head_w, 0, 0, 1, 1)


        self.retranslateUi(Dialog)
        self.FF_lo_diff_hs.valueChanged.connect(self.FF_lo_diff_sb.setValue)
        self.FF_lo_diff_sb.valueChanged.connect(self.FF_lo_diff_hs.setValue)
        self.Thre_lo_th_sb.valueChanged.connect(self.Thre_lo_th_hs.setValue)
        self.Thre_up_th_hs.valueChanged.connect(self.Thre_up_th_sb.setValue)
        self.Thre_up_th_sb.valueChanged.connect(self.Thre_up_th_hs.setValue)
        self.Thre_lo_th_hs.valueChanged.connect(self.Thre_lo_th_sb.setValue)
        self.FF_up_diff_sb.valueChanged.connect(self.FF_up_diff_hs.setValue)
        self.FF_up_diff_hs.valueChanged.connect(self.FF_up_diff_sb.setValue)

        self.Fast_sel_methods_tw.setCurrentIndex(0)


        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u5feb\u901f\u9009\u62e9", None))
        self.Dialog_close_pb.setText("")
        self.label_3.setText(QCoreApplication.translate("Dialog", u"\u9608\u503c\u4e0b\u9650\uff1a", None))
        self.label_4.setText(QCoreApplication.translate("Dialog", u"\u9608\u503c\u4e0a\u9650\uff1a", None))
        self.Thre_cre_sel_pb.setText(QCoreApplication.translate("Dialog", u"\u521b\u5efa\u9009\u533a", None))
        self.Fast_sel_methods_tw.setTabText(self.Fast_sel_methods_tw.indexOf(self.threshold_tab), QCoreApplication.translate("Dialog", u"threshold", None))
        self.GC_invert_cb.setText(QCoreApplication.translate("Dialog", u"\u53cd\u8f6c", None))
        self.GC_cre_sel_pb.setText(QCoreApplication.translate("Dialog", u"\u521b\u5efa\u9009\u533a", None))
        self.GC_cre_mask_pb.setText(QCoreApplication.translate("Dialog", u"\u521b\u5efa\u63a9\u819c", None))
        self.Fast_sel_methods_tw.setTabText(self.Fast_sel_methods_tw.indexOf(self.grabout_tab), QCoreApplication.translate("Dialog", u"grabout", None))
        self.label.setText(QCoreApplication.translate("Dialog", u"\u989c\u8272\u5bb9\u5dee\u4e0b\u9650\uff1a", None))
        self.label_2.setText(QCoreApplication.translate("Dialog", u"\u989c\u8272\u5bb9\u5dee\u4e0a\u9650\uff1a", None))
        self.FF_color_ch_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"RGB", None))
        self.FF_color_ch_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"R", None))
        self.FF_color_ch_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"G", None))
        self.FF_color_ch_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"B", None))

        self.FF_cre_sel_pb.setText(QCoreApplication.translate("Dialog", u"\u521b\u5efa\u9009\u533a", None))
        self.FF_sel_seed_pb.setText(QCoreApplication.translate("Dialog", u"\u9009\u53d6\u79cd\u5b50\u70b9", None))
        self.Fast_sel_methods_tw.setTabText(self.Fast_sel_methods_tw.indexOf(self.floodfill_tab), QCoreApplication.translate("Dialog", u"floodfill", None))
        self.Finish_pb.setText(QCoreApplication.translate("Dialog", u"\u5b8c\u6210", None))
        self.Cancel_pb.setText(QCoreApplication.translate("Dialog", u"\u53d6\u6d88", None))
    # retranslateUi

