# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'extra_argsQT.ui'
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
    QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QSizePolicy, QSpacerItem, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(303, 329)
        self.gridLayout = QGridLayout(Dialog)
        self.gridLayout.setSpacing(12)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_3 = QGridLayout(self.widget)
        self.gridLayout_3.setSpacing(6)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
        self.Head_layout.setSpacing(6)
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


        self.gridLayout_3.addWidget(self.Dialog_head_f, 0, 0, 1, 2)

        self.verticalSpacer = QSpacerItem(20, 2, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout_3.addItem(self.verticalSpacer, 3, 0, 1, 1)

        self.horizontalSpacer_5 = QSpacerItem(259, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_3.addItem(self.horizontalSpacer_5, 4, 0, 1, 1)

        self.OK_pb = QPushButton(self.widget)
        self.OK_pb.setObjectName(u"OK_pb")

        self.gridLayout_3.addWidget(self.OK_pb, 4, 1, 1, 1)

        self.Slice_gb = QGroupBox(self.widget)
        self.Slice_gb.setObjectName(u"Slice_gb")
        self.Slice_gb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.Slice_gb.setCheckable(True)
        self.gridLayout_2 = QGridLayout(self.Slice_gb)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.label_4 = QLabel(self.Slice_gb)
        self.label_4.setObjectName(u"label_4")

        self.gridLayout_2.addWidget(self.label_4, 1, 0, 1, 1)

        self.label_3 = QLabel(self.Slice_gb)
        self.label_3.setObjectName(u"label_3")

        self.gridLayout_2.addWidget(self.label_3, 2, 0, 1, 1)

        self.Slice_bg_scale_cbb = QComboBox(self.Slice_gb)
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.addItem("")
        self.Slice_bg_scale_cbb.setObjectName(u"Slice_bg_scale_cbb")
        self.Slice_bg_scale_cbb.setEditable(True)

        self.gridLayout_2.addWidget(self.Slice_bg_scale_cbb, 2, 2, 1, 1)

        self.label_5 = QLabel(self.Slice_gb)
        self.label_5.setObjectName(u"label_5")

        self.gridLayout_2.addWidget(self.label_5, 3, 0, 1, 1)

        self.Slice_size_cbb = QComboBox(self.Slice_gb)
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.addItem("")
        self.Slice_size_cbb.setObjectName(u"Slice_size_cbb")
        self.Slice_size_cbb.setEditable(True)

        self.gridLayout_2.addWidget(self.Slice_size_cbb, 0, 2, 1, 1)

        self.Overlap_cbb = QComboBox(self.Slice_gb)
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.setObjectName(u"Overlap_cbb")
        self.Overlap_cbb.setEditable(True)

        self.gridLayout_2.addWidget(self.Overlap_cbb, 1, 2, 1, 1)

        self.label_2 = QLabel(self.Slice_gb)
        self.label_2.setObjectName(u"label_2")

        self.gridLayout_2.addWidget(self.label_2, 0, 0, 1, 1)

        self.Augment_num_cbb = QComboBox(self.Slice_gb)
        self.Augment_num_cbb.addItem("")
        self.Augment_num_cbb.addItem("")
        self.Augment_num_cbb.addItem("")
        self.Augment_num_cbb.addItem("")
        self.Augment_num_cbb.addItem("")
        self.Augment_num_cbb.setObjectName(u"Augment_num_cbb")
        self.Augment_num_cbb.setEditable(True)

        self.gridLayout_2.addWidget(self.Augment_num_cbb, 3, 2, 1, 1)

        self.gridLayout_2.setColumnStretch(2, 1)

        self.gridLayout_3.addWidget(self.Slice_gb, 1, 0, 1, 2)

        self.Scale_gb = QGroupBox(self.widget)
        self.Scale_gb.setObjectName(u"Scale_gb")
        self.Scale_gb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gridLayout_4 = QGridLayout(self.Scale_gb)
        self.gridLayout_4.setObjectName(u"gridLayout_4")
        self.label = QLabel(self.Scale_gb)
        self.label.setObjectName(u"label")

        self.gridLayout_4.addWidget(self.label, 0, 0, 1, 1)

        self.Scales_cbb = QComboBox(self.Scale_gb)
        self.Scales_cbb.setObjectName(u"Scales_cbb")

        self.gridLayout_4.addWidget(self.Scales_cbb, 0, 1, 1, 1)

        self.label_6 = QLabel(self.Scale_gb)
        self.label_6.setObjectName(u"label_6")

        self.gridLayout_4.addWidget(self.label_6, 1, 0, 1, 1)

        self.label_7 = QLabel(self.Scale_gb)
        self.label_7.setObjectName(u"label_7")

        self.gridLayout_4.addWidget(self.label_7, 2, 0, 1, 1)

        self.Batch_cbb = QComboBox(self.Scale_gb)
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.addItem("")
        self.Batch_cbb.setObjectName(u"Batch_cbb")
        self.Batch_cbb.setEditable(True)

        self.gridLayout_4.addWidget(self.Batch_cbb, 2, 1, 1, 1)

        self.Epochs_cbb = QComboBox(self.Scale_gb)
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.addItem("")
        self.Epochs_cbb.setObjectName(u"Epochs_cbb")
        self.Epochs_cbb.setEditable(True)

        self.gridLayout_4.addWidget(self.Epochs_cbb, 1, 1, 1, 1)

        self.gridLayout_4.setColumnStretch(1, 1)

        self.gridLayout_3.addWidget(self.Scale_gb, 2, 0, 1, 2)


        self.gridLayout.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        self.Slice_bg_scale_cbb.setCurrentIndex(4)
        self.Slice_size_cbb.setCurrentIndex(4)
        self.Overlap_cbb.setCurrentIndex(1)
        self.Batch_cbb.setCurrentIndex(4)
        self.Epochs_cbb.setCurrentIndex(2)


        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u989d\u5916\u53c2\u6570", None))
        self.Dialog_close_pb.setText("")
        self.OK_pb.setText(QCoreApplication.translate("Dialog", u"\u786e\u5b9a", None))
        self.Slice_gb.setTitle(QCoreApplication.translate("Dialog", u"\u5207\u56fe", None))
#if QT_CONFIG(whatsthis)
        self.label_4.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u5207\u56fe\u65f6\uff0c\u76f8\u90bb\u4e24\u4e2a\u5b50\u56fe\u7684\u76f8\u4e92\u91cd\u53e0\u6bd4\u4f8b</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label_4.setText(QCoreApplication.translate("Dialog", u"\u91cd\u53e0\u6bd4\u4f8b\uff1a", None))
#if QT_CONFIG(whatsthis)
        self.label_3.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u5728\u5207\u56fe\u8fc7\u7a0b\u4e2d\uff0c\u5b58\u5728\u8bb8\u591a\u65e0\u6807\u7b7e\u7684\u80cc\u666f\u56fe\u50cf\uff0c\u968f\u673a\u9009\u53d6\u6700\u591a\u6307\u5b9a\u6bd4\u4f8b\u7684\u80cc\u666f\u6570\u91cf\u5230\u8bad\u7ec3\u96c6\uff0c\u8be5\u6bd4\u4f8b\u4e3a\u6709\u6807\u7b7e\u56fe\u50cf\u6570\u91cf\u7684\u6bd4\u4f8b\uff0c -1\u4f7f\u7528\u6240\u6709\u80cc\u666f\u56fe</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label_3.setText(QCoreApplication.translate("Dialog", u"\u80cc\u666f\u6bd4\u4f8b\uff1a", None))
        self.Slice_bg_scale_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"0.01", None))
        self.Slice_bg_scale_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"0.05", None))
        self.Slice_bg_scale_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"0.1", None))
        self.Slice_bg_scale_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"0.2", None))
        self.Slice_bg_scale_cbb.setItemText(4, QCoreApplication.translate("Dialog", u"0.5", None))
        self.Slice_bg_scale_cbb.setItemText(5, QCoreApplication.translate("Dialog", u"0.7", None))
        self.Slice_bg_scale_cbb.setItemText(6, QCoreApplication.translate("Dialog", u"1", None))
        self.Slice_bg_scale_cbb.setItemText(7, QCoreApplication.translate("Dialog", u"2", None))
        self.Slice_bg_scale_cbb.setItemText(8, QCoreApplication.translate("Dialog", u"-1", None))

#if QT_CONFIG(whatsthis)
        self.label_5.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u4f7f\u7528\u5207\u56fe\u5c06\u5728\u8bad\u7ec3\u524d\u8fdb\u884c\u8bad\u7ec3\u589e\u5f3a\uff0c\u589e\u5f3a\u6b21\u6570\u8d8a\u591a\uff0c\u5207\u56fe\u6570\u636e\u8d8a\u591a\uff0c\u53ef\u9002\u5f53\u51cf\u5c11\u8bad\u7ec3epoch\u6570\u91cf</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label_5.setText(QCoreApplication.translate("Dialog", u"\u589e\u5f3a\u6b21\u6570\uff1a", None))
        self.Slice_size_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"64*64", None))
        self.Slice_size_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"128*128", None))
        self.Slice_size_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"256*256", None))
        self.Slice_size_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"512*512", None))
        self.Slice_size_cbb.setItemText(4, QCoreApplication.translate("Dialog", u"640*640", None))
        self.Slice_size_cbb.setItemText(5, QCoreApplication.translate("Dialog", u"768*768", None))
        self.Slice_size_cbb.setItemText(6, QCoreApplication.translate("Dialog", u"1024*1024", None))

        self.Overlap_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"0.1*0.1", None))
        self.Overlap_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"0.25*0.25", None))
        self.Overlap_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"0.5*0.5", None))
        self.Overlap_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"0.75*0.75", None))

        self.Overlap_cbb.setCurrentText(QCoreApplication.translate("Dialog", u"0.25*0.25", None))
#if QT_CONFIG(whatsthis)
        self.label_2.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u5207\u56fe\u5b50\u56fe\u5927\u5c0f</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label_2.setText(QCoreApplication.translate("Dialog", u"\u5207\u56fe\u5927\u5c0f\uff1a", None))
        self.Augment_num_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"1", None))
        self.Augment_num_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"10", None))
        self.Augment_num_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"20", None))
        self.Augment_num_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"50", None))
        self.Augment_num_cbb.setItemText(4, "")

        self.Scale_gb.setTitle(QCoreApplication.translate("Dialog", u"\u6a21\u578b\u53c2\u6570", None))
#if QT_CONFIG(whatsthis)
        self.label.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u8bad\u7ec3\u6a21\u578b\u5c3a\u5bf8\u5927\u5c0f\uff1ansmlx</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label.setText(QCoreApplication.translate("Dialog", u"\u6a21\u578b\u5927\u5c0f\uff1a", None))
        self.label_6.setText(QCoreApplication.translate("Dialog", u"\u5b66\u4e60\u5468\u671f\uff1a", None))
        self.label_7.setText(QCoreApplication.translate("Dialog", u"\u6279\u5927\u5c0f\uff1a", None))
        self.Batch_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"1", None))
        self.Batch_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"2", None))
        self.Batch_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"4", None))
        self.Batch_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"8", None))
        self.Batch_cbb.setItemText(4, QCoreApplication.translate("Dialog", u"16", None))
        self.Batch_cbb.setItemText(5, QCoreApplication.translate("Dialog", u"32", None))
        self.Batch_cbb.setItemText(6, QCoreApplication.translate("Dialog", u"64", None))
        self.Batch_cbb.setItemText(7, QCoreApplication.translate("Dialog", u"128", None))

        self.Epochs_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"10", None))
        self.Epochs_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"20", None))
        self.Epochs_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"50", None))
        self.Epochs_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"100", None))
        self.Epochs_cbb.setItemText(4, QCoreApplication.translate("Dialog", u"200", None))
        self.Epochs_cbb.setItemText(5, QCoreApplication.translate("Dialog", u"300", None))
        self.Epochs_cbb.setItemText(6, QCoreApplication.translate("Dialog", u"500", None))
        self.Epochs_cbb.setItemText(7, QCoreApplication.translate("Dialog", u"800", None))
        self.Epochs_cbb.setItemText(8, QCoreApplication.translate("Dialog", u"1000", None))

    # retranslateUi

