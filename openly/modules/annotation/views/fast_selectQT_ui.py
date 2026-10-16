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
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(440, 280)
        self.main_layout = QVBoxLayout(Dialog)
        self.main_layout.setSpacing(0)
        self.main_layout.setObjectName(u"main_layout")
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(Dialog)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setMinimumSize(QSize(0, 32))
        self.Dialog_head_f.setMaximumSize(QSize(16777215, 32))
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
        self.Head_layout.setSpacing(6)
        self.Head_layout.setObjectName(u"Head_layout")
        self.Head_layout.setContentsMargins(8, 0, 4, 0)
        self.Dialog_logo_l = QLabel(self.Dialog_head_f)
        self.Dialog_logo_l.setObjectName(u"Dialog_logo_l")
        self.Dialog_logo_l.setMinimumSize(QSize(20, 20))
        self.Dialog_logo_l.setMaximumSize(QSize(20, 20))

        self.Head_layout.addWidget(self.Dialog_logo_l)

        self.Dialog_title_l = QLabel(self.Dialog_head_f)
        self.Dialog_title_l.setObjectName(u"Dialog_title_l")

        self.Head_layout.addWidget(self.Dialog_title_l)

        self.header_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.header_spacer)

        self.Close_pb = QPushButton(self.Dialog_head_f)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(24, 24))
        self.Close_pb.setMaximumSize(QSize(24, 24))

        self.Head_layout.addWidget(self.Close_pb)


        self.main_layout.addWidget(self.Dialog_head_f)

        self.segmented_placeholder = QWidget(Dialog)
        self.segmented_placeholder.setObjectName(u"segmented_placeholder")
        self.segmented_placeholder.setMinimumSize(QSize(0, 36))

        self.main_layout.addWidget(self.segmented_placeholder)

        self.Fast_sel_methods_sw = QStackedWidget(Dialog)
        self.Fast_sel_methods_sw.setObjectName(u"Fast_sel_methods_sw")
        self.threshold_page = QWidget()
        self.threshold_page.setObjectName(u"threshold_page")
        self.threshold_grid = QGridLayout(self.threshold_page)
        self.threshold_grid.setObjectName(u"threshold_grid")
        self.threshold_grid.setHorizontalSpacing(8)
        self.threshold_grid.setVerticalSpacing(8)
        self.threshold_grid.setContentsMargins(24, 12, 24, 12)
        self.Thre_H_label = QLabel(self.threshold_page)
        self.Thre_H_label.setObjectName(u"Thre_H_label")
        self.Thre_H_label.setMinimumSize(QSize(16, 0))
        self.Thre_H_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.threshold_grid.addWidget(self.Thre_H_label, 0, 0, 1, 1)

        self.Thre_H_rs = QWidget(self.threshold_page)
        self.Thre_H_rs.setObjectName(u"Thre_H_rs")
        self.Thre_H_rs.setMinimumSize(QSize(0, 32))

        self.threshold_grid.addWidget(self.Thre_H_rs, 0, 1, 1, 1)

        self.Thre_H_lo_sb = QSpinBox(self.threshold_page)
        self.Thre_H_lo_sb.setObjectName(u"Thre_H_lo_sb")
        self.Thre_H_lo_sb.setMinimumSize(QSize(40, 0))
        self.Thre_H_lo_sb.setMaximum(179)

        self.threshold_grid.addWidget(self.Thre_H_lo_sb, 0, 2, 1, 1)

        self.Thre_H_up_sb = QSpinBox(self.threshold_page)
        self.Thre_H_up_sb.setObjectName(u"Thre_H_up_sb")
        self.Thre_H_up_sb.setMinimumSize(QSize(40, 0))
        self.Thre_H_up_sb.setMaximum(179)
        self.Thre_H_up_sb.setValue(179)

        self.threshold_grid.addWidget(self.Thre_H_up_sb, 0, 3, 1, 1)

        self.Thre_S_label = QLabel(self.threshold_page)
        self.Thre_S_label.setObjectName(u"Thre_S_label")
        self.Thre_S_label.setMinimumSize(QSize(16, 0))
        self.Thre_S_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.threshold_grid.addWidget(self.Thre_S_label, 1, 0, 1, 1)

        self.Thre_S_rs = QWidget(self.threshold_page)
        self.Thre_S_rs.setObjectName(u"Thre_S_rs")
        self.Thre_S_rs.setMinimumSize(QSize(0, 32))

        self.threshold_grid.addWidget(self.Thre_S_rs, 1, 1, 1, 1)

        self.Thre_S_lo_sb = QSpinBox(self.threshold_page)
        self.Thre_S_lo_sb.setObjectName(u"Thre_S_lo_sb")
        self.Thre_S_lo_sb.setMinimumSize(QSize(40, 0))
        self.Thre_S_lo_sb.setMaximum(255)

        self.threshold_grid.addWidget(self.Thre_S_lo_sb, 1, 2, 1, 1)

        self.Thre_S_up_sb = QSpinBox(self.threshold_page)
        self.Thre_S_up_sb.setObjectName(u"Thre_S_up_sb")
        self.Thre_S_up_sb.setMinimumSize(QSize(40, 0))
        self.Thre_S_up_sb.setMaximum(255)
        self.Thre_S_up_sb.setValue(255)

        self.threshold_grid.addWidget(self.Thre_S_up_sb, 1, 3, 1, 1)

        self.Thre_V_label = QLabel(self.threshold_page)
        self.Thre_V_label.setObjectName(u"Thre_V_label")
        self.Thre_V_label.setMinimumSize(QSize(16, 0))
        self.Thre_V_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.threshold_grid.addWidget(self.Thre_V_label, 2, 0, 1, 1)

        self.Thre_V_rs = QWidget(self.threshold_page)
        self.Thre_V_rs.setObjectName(u"Thre_V_rs")
        self.Thre_V_rs.setMinimumSize(QSize(0, 32))

        self.threshold_grid.addWidget(self.Thre_V_rs, 2, 1, 1, 1)

        self.Thre_V_lo_sb = QSpinBox(self.threshold_page)
        self.Thre_V_lo_sb.setObjectName(u"Thre_V_lo_sb")
        self.Thre_V_lo_sb.setMinimumSize(QSize(40, 0))
        self.Thre_V_lo_sb.setMaximum(255)

        self.threshold_grid.addWidget(self.Thre_V_lo_sb, 2, 2, 1, 1)

        self.Thre_V_up_sb = QSpinBox(self.threshold_page)
        self.Thre_V_up_sb.setObjectName(u"Thre_V_up_sb")
        self.Thre_V_up_sb.setMinimumSize(QSize(40, 0))
        self.Thre_V_up_sb.setMaximum(255)
        self.Thre_V_up_sb.setValue(255)

        self.threshold_grid.addWidget(self.Thre_V_up_sb, 2, 3, 1, 1)

        self.thre_auto_layout = QHBoxLayout()
        self.thre_auto_layout.setSpacing(8)
        self.thre_auto_layout.setObjectName(u"thre_auto_layout")
        self.thre_auto_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.thre_auto_layout.addItem(self.thre_auto_spacer)

        self.Thre_auto_cb = QCheckBox(self.threshold_page)
        self.Thre_auto_cb.setObjectName(u"Thre_auto_cb")

        self.thre_auto_layout.addWidget(self.Thre_auto_cb)

        self.Thre_invert_cb = QCheckBox(self.threshold_page)
        self.Thre_invert_cb.setObjectName(u"Thre_invert_cb")
        self.Thre_invert_cb.setEnabled(False)

        self.thre_auto_layout.addWidget(self.Thre_invert_cb)

        self.Thre_max_label = QLabel(self.threshold_page)
        self.Thre_max_label.setObjectName(u"Thre_max_label")
        self.Thre_max_label.setAlignment(Qt.AlignRight|Qt.AlignVCenter)

        self.thre_auto_layout.addWidget(self.Thre_max_label)

        self.Thre_max_segments_sb = QSpinBox(self.threshold_page)
        self.Thre_max_segments_sb.setObjectName(u"Thre_max_segments_sb")
        self.Thre_max_segments_sb.setMinimumSize(QSize(40, 0))
        self.Thre_max_segments_sb.setMinimum(1)
        self.Thre_max_segments_sb.setMaximum(20)
        self.Thre_max_segments_sb.setValue(1)

        self.thre_auto_layout.addWidget(self.Thre_max_segments_sb)


        self.threshold_grid.addLayout(self.thre_auto_layout, 3, 0, 1, 4)

        self.thre_vspacer = QSpacerItem(20, 4, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.threshold_grid.addItem(self.thre_vspacer, 4, 0, 1, 4)

        self.thre_buttons_layout = QHBoxLayout()
        self.thre_buttons_layout.setSpacing(8)
        self.thre_buttons_layout.setObjectName(u"thre_buttons_layout")
        self.thre_btn_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.thre_buttons_layout.addItem(self.thre_btn_spacer)

        self.Thre_color_pick_pb = QPushButton(self.threshold_page)
        self.Thre_color_pick_pb.setObjectName(u"Thre_color_pick_pb")
        self.Thre_color_pick_pb.setMaximumSize(QSize(88, 28))
        self.Thre_color_pick_pb.setMinimumSize(QSize(88, 28))

        self.thre_buttons_layout.addWidget(self.Thre_color_pick_pb)


        self.threshold_grid.addLayout(self.thre_buttons_layout, 5, 0, 1, 4)

        self.Fast_sel_methods_sw.addWidget(self.threshold_page)
        self.floodfill_page = QWidget()
        self.floodfill_page.setObjectName(u"floodfill_page")
        self.floodfill_grid = QGridLayout(self.floodfill_page)
        self.floodfill_grid.setObjectName(u"floodfill_grid")
        self.floodfill_grid.setHorizontalSpacing(8)
        self.floodfill_grid.setVerticalSpacing(10)
        self.floodfill_grid.setContentsMargins(24, 12, 24, 12)
        self.ff_ch_label = QLabel(self.floodfill_page)
        self.ff_ch_label.setObjectName(u"ff_ch_label")
        self.ff_ch_label.setMinimumSize(QSize(70, 0))
        self.ff_ch_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.floodfill_grid.addWidget(self.ff_ch_label, 0, 0, 1, 1)

        self.FF_color_ch_cbb = QComboBox(self.floodfill_page)
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.addItem("")
        self.FF_color_ch_cbb.setObjectName(u"FF_color_ch_cbb")

        self.floodfill_grid.addWidget(self.FF_color_ch_cbb, 0, 1, 1, 2)

        self.ff_lo_label = QLabel(self.floodfill_page)
        self.ff_lo_label.setObjectName(u"ff_lo_label")
        self.ff_lo_label.setMinimumSize(QSize(70, 0))
        self.ff_lo_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.floodfill_grid.addWidget(self.ff_lo_label, 1, 0, 1, 1)

        self.FF_lo_diff_hs = QSlider(self.floodfill_page)
        self.FF_lo_diff_hs.setObjectName(u"FF_lo_diff_hs")
        self.FF_lo_diff_hs.setMaximum(255)
        self.FF_lo_diff_hs.setOrientation(Qt.Orientation.Horizontal)

        self.floodfill_grid.addWidget(self.FF_lo_diff_hs, 1, 1, 1, 1)

        self.FF_lo_diff_sb = QSpinBox(self.floodfill_page)
        self.FF_lo_diff_sb.setObjectName(u"FF_lo_diff_sb")
        self.FF_lo_diff_sb.setMinimumSize(QSize(56, 0))
        self.FF_lo_diff_sb.setMaximum(255)

        self.floodfill_grid.addWidget(self.FF_lo_diff_sb, 1, 2, 1, 1)

        self.ff_up_label = QLabel(self.floodfill_page)
        self.ff_up_label.setObjectName(u"ff_up_label")
        self.ff_up_label.setMinimumSize(QSize(70, 0))
        self.ff_up_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.floodfill_grid.addWidget(self.ff_up_label, 2, 0, 1, 1)

        self.FF_up_diff_hs = QSlider(self.floodfill_page)
        self.FF_up_diff_hs.setObjectName(u"FF_up_diff_hs")
        self.FF_up_diff_hs.setMaximum(255)
        self.FF_up_diff_hs.setValue(0)
        self.FF_up_diff_hs.setOrientation(Qt.Orientation.Horizontal)

        self.floodfill_grid.addWidget(self.FF_up_diff_hs, 2, 1, 1, 1)

        self.FF_up_diff_sb = QSpinBox(self.floodfill_page)
        self.FF_up_diff_sb.setObjectName(u"FF_up_diff_sb")
        self.FF_up_diff_sb.setMinimumSize(QSize(56, 0))
        self.FF_up_diff_sb.setMaximum(255)
        self.FF_up_diff_sb.setValue(0)

        self.floodfill_grid.addWidget(self.FF_up_diff_sb, 2, 2, 1, 1)

        self.ff_buttons_layout = QHBoxLayout()
        self.ff_buttons_layout.setSpacing(8)
        self.ff_buttons_layout.setObjectName(u"ff_buttons_layout")
        self.FF_sel_seed_pb = QPushButton(self.floodfill_page)
        self.FF_sel_seed_pb.setObjectName(u"FF_sel_seed_pb")
        self.FF_sel_seed_pb.setMaximumSize(QSize(104, 28))
        self.FF_sel_seed_pb.setMinimumSize(QSize(104, 28))

        self.ff_buttons_layout.addWidget(self.FF_sel_seed_pb)


        self.floodfill_grid.addLayout(self.ff_buttons_layout, 3, 0, 1, 3)

        self.ff_vspacer = QSpacerItem(20, 8, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.floodfill_grid.addItem(self.ff_vspacer, 4, 0, 1, 3)

        self.Fast_sel_methods_sw.addWidget(self.floodfill_page)
        self.sam_page = QWidget()
        self.sam_page.setObjectName(u"sam_page")
        self.sam_layout = QVBoxLayout(self.sam_page)
        self.sam_layout.setSpacing(8)
        self.sam_layout.setObjectName(u"sam_layout")
        self.sam_layout.setContentsMargins(24, 12, 24, 12)
        self.Sam_hint_l = QLabel(self.sam_page)
        self.Sam_hint_l.setObjectName(u"Sam_hint_l")
        self.Sam_hint_l.setWordWrap(True)

        self.sam_layout.addWidget(self.Sam_hint_l)

        self.Sam_clear_pb = QPushButton(self.sam_page)
        self.Sam_clear_pb.setObjectName(u"Sam_clear_pb")
        self.Sam_clear_pb.setMaximumSize(QSize(88, 28))
        self.Sam_clear_pb.setMinimumSize(QSize(88, 28))

        self.sam_layout.addWidget(self.Sam_clear_pb)

        self.Sam_status_l = QLabel(self.sam_page)
        self.Sam_status_l.setObjectName(u"Sam_status_l")
        self.Sam_status_l.setWordWrap(True)

        self.sam_layout.addWidget(self.Sam_status_l)

        self.sam_vspacer = QSpacerItem(20, 8, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.sam_layout.addItem(self.sam_vspacer)

        self.Fast_sel_methods_sw.addWidget(self.sam_page)

        self.main_layout.addWidget(self.Fast_sel_methods_sw)

        self.dilate_layout = QHBoxLayout()
        self.dilate_layout.setSpacing(8)
        self.dilate_layout.setObjectName(u"dilate_layout")
        self.dilate_layout.setContentsMargins(24, 4, 24, 4)
        self.dilate_label = QLabel(Dialog)
        self.dilate_label.setObjectName(u"dilate_label")
        self.dilate_label.setMinimumSize(QSize(70, 0))
        self.dilate_label.setAlignment(Qt.AlignRight|Qt.AlignTrailing|Qt.AlignVCenter)

        self.dilate_layout.addWidget(self.dilate_label)

        self.Dilate_px_hs = QSlider(Dialog)
        self.Dilate_px_hs.setObjectName(u"Dilate_px_hs")
        self.Dilate_px_hs.setMinimum(-50)
        self.Dilate_px_hs.setMaximum(50)
        self.Dilate_px_hs.setOrientation(Qt.Orientation.Horizontal)

        self.dilate_layout.addWidget(self.Dilate_px_hs)

        self.Dilate_px_sb = QSpinBox(Dialog)
        self.Dilate_px_sb.setObjectName(u"Dilate_px_sb")
        self.Dilate_px_sb.setMinimumSize(QSize(64, 0))
        self.Dilate_px_sb.setMinimum(-50)
        self.Dilate_px_sb.setMaximum(50)

        self.dilate_layout.addWidget(self.Dilate_px_sb)


        self.main_layout.addLayout(self.dilate_layout)

        self.bottom_layout = QHBoxLayout()
        self.bottom_layout.setSpacing(8)
        self.bottom_layout.setObjectName(u"bottom_layout")
        self.bottom_layout.setContentsMargins(16, 0, 16, 8)
        self.bottom_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.bottom_layout.addItem(self.bottom_spacer)

        self.Finish_pb = QPushButton(Dialog)
        self.Finish_pb.setObjectName(u"Finish_pb")
        self.Finish_pb.setMaximumSize(QSize(64, 28))
        self.Finish_pb.setMinimumSize(QSize(64, 28))

        self.bottom_layout.addWidget(self.Finish_pb)

        self.Cancel_pb = QPushButton(Dialog)
        self.Cancel_pb.setObjectName(u"Cancel_pb")
        self.Cancel_pb.setMaximumSize(QSize(64, 28))
        self.Cancel_pb.setMinimumSize(QSize(64, 28))

        self.bottom_layout.addWidget(self.Cancel_pb)


        self.main_layout.addLayout(self.bottom_layout)


        self.retranslateUi(Dialog)
        self.FF_lo_diff_hs.valueChanged.connect(self.FF_lo_diff_sb.setValue)
        self.FF_lo_diff_sb.valueChanged.connect(self.FF_lo_diff_hs.setValue)
        self.FF_up_diff_hs.valueChanged.connect(self.FF_up_diff_sb.setValue)
        self.FF_up_diff_sb.valueChanged.connect(self.FF_up_diff_hs.setValue)
        self.Dilate_px_hs.valueChanged.connect(self.Dilate_px_sb.setValue)
        self.Dilate_px_sb.valueChanged.connect(self.Dilate_px_hs.setValue)

        self.Fast_sel_methods_sw.setCurrentIndex(0)


        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"\u5feb\u901f\u9009\u62e9", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u5feb\u901f\u9009\u62e9", None))
        self.Close_pb.setText("")
        self.Thre_H_label.setText(QCoreApplication.translate("Dialog", u"H", None))
        self.Thre_S_label.setText(QCoreApplication.translate("Dialog", u"S", None))
        self.Thre_V_label.setText(QCoreApplication.translate("Dialog", u"V", None))
        self.Thre_auto_cb.setText(QCoreApplication.translate("Dialog", u"\u81ea\u52a8\u8ba1\u7b97", None))
        self.Thre_invert_cb.setText(QCoreApplication.translate("Dialog", u"\u53cd\u8f6c", None))
        self.Thre_max_label.setText(QCoreApplication.translate("Dialog", u"\u6700\u5927\u5206\u5272\u6570", None))
        self.Thre_color_pick_pb.setText(QCoreApplication.translate("Dialog", u"\u5438\u53d6\u989c\u8272", None))
        self.ff_ch_label.setText(QCoreApplication.translate("Dialog", u"\u989c\u8272\u901a\u9053", None))
        self.FF_color_ch_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"RGB", None))
        self.FF_color_ch_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"R", None))
        self.FF_color_ch_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"G", None))
        self.FF_color_ch_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"B", None))

        self.ff_lo_label.setText(QCoreApplication.translate("Dialog", u"\u5bb9\u5dee\u4e0b\u9650", None))
        self.ff_up_label.setText(QCoreApplication.translate("Dialog", u"\u5bb9\u5dee\u4e0a\u9650", None))
        self.FF_sel_seed_pb.setText(QCoreApplication.translate("Dialog", u"\u9009\u53d6\u79cd\u5b50\u70b9", None))
        self.Sam_hint_l.setText(QCoreApplication.translate("Dialog", u"\u5de6\u952e\u6dfb\u52a0\u6b63\u70b9\uff0c\u53f3\u952e\u6dfb\u52a0\u8d1f\u70b9\uff0c\u62d6\u62fd\u753b\u6846\u3002\u63d0\u793a\u53ef\u53e0\u52a0\u3002\u9996\u6b21\u4f7f\u7528\u4f1a\u52a0\u8f7d\u6a21\u578b\uff0c\u540c\u4e00\u5f20\u56fe\u540e\u7eed\u4f1a\u590d\u7528\u56fe\u50cf\u7279\u5f81\u3002", None))
        self.Sam_clear_pb.setText(QCoreApplication.translate("Dialog", u"\u6e05\u9664\u63d0\u793a", None))
        self.Sam_status_l.setText(QCoreApplication.translate("Dialog", u"\u7b49\u5f85\u6846\u9009", None))
        self.dilate_label.setText(QCoreApplication.translate("Dialog", u"\u8f6e\u5ed3\u5916\u6269", None))
        self.Dilate_px_sb.setSuffix(QCoreApplication.translate("Dialog", u" px", None))
        self.Finish_pb.setText(QCoreApplication.translate("Dialog", u"\u5b8c\u6210", None))
        self.Cancel_pb.setText(QCoreApplication.translate("Dialog", u"\u53d6\u6d88", None))
    # retranslateUi

