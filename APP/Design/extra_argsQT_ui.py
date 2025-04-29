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
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLayout,
    QPushButton, QSizePolicy, QSpacerItem, QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(348, 277)
        self.gridLayout = QGridLayout(Dialog)
        self.gridLayout.setSpacing(12)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_3 = QGridLayout(self.widget)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setHorizontalSpacing(0)
        self.gridLayout_3.setVerticalSpacing(12)
        self.gridLayout_3.setContentsMargins(0, 0, 0, 6)
        self.layout_head = QHBoxLayout()
        self.layout_head.setSpacing(0)
        self.layout_head.setObjectName(u"layout_head")
        self.layout_head.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
        self.logo_l = QLabel(self.widget)
        self.logo_l.setObjectName(u"logo_l")
        self.logo_l.setEnabled(True)
        self.logo_l.setMinimumSize(QSize(32, 32))
        self.logo_l.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.logo_l)

        self.Title_l = QLabel(self.widget)
        self.Title_l.setObjectName(u"Title_l")
        self.Title_l.setMinimumSize(QSize(0, 0))
        self.Title_l.setMaximumSize(QSize(16777215, 32))

        self.layout_head.addWidget(self.Title_l)

        self.horizontalSpacer_7 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.layout_head.addItem(self.horizontalSpacer_7)

        self.Close_pb = QPushButton(self.widget)
        self.Close_pb.setObjectName(u"Close_pb")
        self.Close_pb.setMinimumSize(QSize(32, 32))
        self.Close_pb.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.Close_pb)


        self.gridLayout_3.addLayout(self.layout_head, 0, 0, 1, 2)

        self.Slice_gb = QGroupBox(self.widget)
        self.Slice_gb.setObjectName(u"Slice_gb")
        self.Slice_gb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.Slice_gb.setCheckable(True)
        self.gridLayout_2 = QGridLayout(self.Slice_gb)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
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

        self.label_2 = QLabel(self.Slice_gb)
        self.label_2.setObjectName(u"label_2")

        self.gridLayout_2.addWidget(self.label_2, 0, 0, 1, 1)

        self.Overlap_cbb = QComboBox(self.Slice_gb)
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.addItem("")
        self.Overlap_cbb.setObjectName(u"Overlap_cbb")
        self.Overlap_cbb.setEditable(True)

        self.gridLayout_2.addWidget(self.Overlap_cbb, 1, 2, 1, 1)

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

        self.label_4 = QLabel(self.Slice_gb)
        self.label_4.setObjectName(u"label_4")

        self.gridLayout_2.addWidget(self.label_4, 1, 0, 1, 1)

        self.gridLayout_2.setColumnStretch(2, 1)

        self.gridLayout_3.addWidget(self.Slice_gb, 1, 0, 1, 2)

        self.Scale_gb = QGroupBox(self.widget)
        self.Scale_gb.setObjectName(u"Scale_gb")
        self.Scale_gb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.horizontalLayout = QHBoxLayout(self.Scale_gb)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.label = QLabel(self.Scale_gb)
        self.label.setObjectName(u"label")

        self.horizontalLayout.addWidget(self.label)

        self.Scales_cbb = QComboBox(self.Scale_gb)
        self.Scales_cbb.setObjectName(u"Scales_cbb")

        self.horizontalLayout.addWidget(self.Scales_cbb)

        self.horizontalLayout.setStretch(1, 1)

        self.gridLayout_3.addWidget(self.Scale_gb, 2, 0, 1, 2)

        self.verticalSpacer = QSpacerItem(20, 2, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout_3.addItem(self.verticalSpacer, 3, 0, 1, 1)

        self.horizontalSpacer_5 = QSpacerItem(259, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_3.addItem(self.horizontalSpacer_5, 4, 0, 1, 1)

        self.OK_pb = QPushButton(self.widget)
        self.OK_pb.setObjectName(u"OK_pb")

        self.gridLayout_3.addWidget(self.OK_pb, 4, 1, 1, 1)


        self.gridLayout.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        self.Slice_size_cbb.setCurrentIndex(4)
        self.Overlap_cbb.setCurrentIndex(1)
        self.Slice_bg_scale_cbb.setCurrentIndex(4)


        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.logo_l.setText("")
        self.Title_l.setText(QCoreApplication.translate("Dialog", u"\u989d\u5916\u53c2\u6570", None))
        self.Close_pb.setText("")
        self.Slice_gb.setTitle(QCoreApplication.translate("Dialog", u"\u5207\u56fe", None))
        self.Slice_size_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"64*64", None))
        self.Slice_size_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"128*128", None))
        self.Slice_size_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"256*256", None))
        self.Slice_size_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"512*512", None))
        self.Slice_size_cbb.setItemText(4, QCoreApplication.translate("Dialog", u"640*640", None))
        self.Slice_size_cbb.setItemText(5, QCoreApplication.translate("Dialog", u"768*768", None))
        self.Slice_size_cbb.setItemText(6, QCoreApplication.translate("Dialog", u"1024*1024", None))

#if QT_CONFIG(whatsthis)
        self.label_2.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u5207\u56fe\u5b50\u56fe\u5927\u5c0f</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label_2.setText(QCoreApplication.translate("Dialog", u"\u5207\u56fe\u5927\u5c0f\uff1a", None))
        self.Overlap_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"0.1*0.1", None))
        self.Overlap_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"0.25*0.25", None))
        self.Overlap_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"0.5*0.5", None))
        self.Overlap_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"0.75*0.75", None))

        self.Overlap_cbb.setCurrentText(QCoreApplication.translate("Dialog", u"0.25*0.25", None))
#if QT_CONFIG(whatsthis)
        self.label_3.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u5728\u5207\u56fe\u8fc7\u7a0b\u4e2d\uff0c\u5b58\u5728\u8bb8\u591a\u65e0\u6807\u7b7e\u7684\u80cc\u666f\u56fe\u50cf\uff0c\u968f\u673a\u9009\u53d6\u6700\u591a\u6307\u5b9a\u6bd4\u4f8b\u7684\u80cc\u666f\u6570\u91cf\u5230\u8bad\u7ec3\u96c6\uff0c\u8be5\u6bd4\u4f8b\u4e3a\u6709\u6807\u7b7e\u56fe\u50cf\u6570\u91cf\u7684\u6bd4\u4f8b</p></body></html>", None))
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
        self.Slice_bg_scale_cbb.setItemText(8, QCoreApplication.translate("Dialog", u"all", None))

#if QT_CONFIG(whatsthis)
        self.label_4.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u5207\u56fe\u65f6\uff0c\u76f8\u90bb\u4e24\u4e2a\u5b50\u56fe\u7684\u76f8\u4e92\u91cd\u53e0\u6bd4\u4f8b</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label_4.setText(QCoreApplication.translate("Dialog", u"\u91cd\u53e0\u6bd4\u4f8b\uff1a", None))
        self.Scale_gb.setTitle(QCoreApplication.translate("Dialog", u"\u6a21\u578b\u53c2\u6570", None))
#if QT_CONFIG(whatsthis)
        self.label.setWhatsThis(QCoreApplication.translate("Dialog", u"<html><head/><body><p>\u8bad\u7ec3\u6a21\u578b\u5c3a\u5bf8\u5927\u5c0f\uff1ansmlx</p></body></html>", None))
#endif // QT_CONFIG(whatsthis)
        self.label.setText(QCoreApplication.translate("Dialog", u"\u6a21\u578b\u5927\u5c0f\uff1a", None))
        self.OK_pb.setText(QCoreApplication.translate("Dialog", u"\u786e\u5b9a", None))
    # retranslateUi

