# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'png2yoloQT.ui'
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
    QLineEdit, QPushButton, QSizePolicy, QSpacerItem,
    QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(298, 422)
        self.gridLayout = QGridLayout(Dialog)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.gridLayout_4 = QGridLayout(self.widget)
        self.gridLayout_4.setObjectName(u"gridLayout_4")
        self.gridLayout_4.setHorizontalSpacing(0)
        self.gridLayout_4.setVerticalSpacing(6)
        self.gridLayout_4.setContentsMargins(0, 0, 0, 9)
        self.groupBox_2 = QGroupBox(self.widget)
        self.groupBox_2.setObjectName(u"groupBox_2")
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(12)
        self.groupBox_2.setFont(font)
        self.groupBox_2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gridLayout_2 = QGridLayout(self.groupBox_2)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.gridLayout_2.setVerticalSpacing(15)
        self.label_6 = QLabel(self.groupBox_2)
        self.label_6.setObjectName(u"label_6")
        font1 = QFont()
        font1.setFamilies([u"Arial"])
        font1.setPointSize(10)
        self.label_6.setFont(font1)

        self.gridLayout_2.addWidget(self.label_6, 0, 0, 1, 1)

        self.Ori_suffix_cbb = QComboBox(self.groupBox_2)
        self.Ori_suffix_cbb.addItem("")
        self.Ori_suffix_cbb.addItem("")
        self.Ori_suffix_cbb.addItem("")
        self.Ori_suffix_cbb.addItem("")
        self.Ori_suffix_cbb.setObjectName(u"Ori_suffix_cbb")
        self.Ori_suffix_cbb.setFont(font1)

        self.gridLayout_2.addWidget(self.Ori_suffix_cbb, 0, 1, 1, 1)

        self.label_3 = QLabel(self.groupBox_2)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setFont(font1)

        self.gridLayout_2.addWidget(self.label_3, 1, 0, 1, 1)

        self.label_4 = QLabel(self.groupBox_2)
        self.label_4.setObjectName(u"label_4")
        self.label_4.setFont(font1)

        self.gridLayout_2.addWidget(self.label_4, 2, 0, 1, 1)

        self.widget_4 = QWidget(self.groupBox_2)
        self.widget_4.setObjectName(u"widget_4")
        self.horizontalLayout_4 = QHBoxLayout(self.widget_4)
        self.horizontalLayout_4.setSpacing(2)
        self.horizontalLayout_4.setObjectName(u"horizontalLayout_4")
        self.horizontalLayout_4.setContentsMargins(0, 0, 0, 0)
        self.Ori_train_p_le = QLineEdit(self.widget_4)
        self.Ori_train_p_le.setObjectName(u"Ori_train_p_le")
        self.Ori_train_p_le.setFont(font1)

        self.horizontalLayout_4.addWidget(self.Ori_train_p_le)

        self.Browse_ori_train_pb = QPushButton(self.widget_4)
        self.Browse_ori_train_pb.setObjectName(u"Browse_ori_train_pb")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.Browse_ori_train_pb.sizePolicy().hasHeightForWidth())
        self.Browse_ori_train_pb.setSizePolicy(sizePolicy)
        self.Browse_ori_train_pb.setMinimumSize(QSize(32, 0))
        self.Browse_ori_train_pb.setMaximumSize(QSize(32, 16777215))

        self.horizontalLayout_4.addWidget(self.Browse_ori_train_pb)


        self.gridLayout_2.addWidget(self.widget_4, 1, 1, 1, 1)

        self.widget_2 = QWidget(self.groupBox_2)
        self.widget_2.setObjectName(u"widget_2")
        self.horizontalLayout = QHBoxLayout(self.widget_2)
        self.horizontalLayout.setSpacing(2)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.horizontalLayout.setContentsMargins(0, 0, 0, 0)
        self.Ori_val_p_le = QLineEdit(self.widget_2)
        self.Ori_val_p_le.setObjectName(u"Ori_val_p_le")
        self.Ori_val_p_le.setFont(font1)

        self.horizontalLayout.addWidget(self.Ori_val_p_le)

        self.Browse_ori_val_pb = QPushButton(self.widget_2)
        self.Browse_ori_val_pb.setObjectName(u"Browse_ori_val_pb")
        sizePolicy.setHeightForWidth(self.Browse_ori_val_pb.sizePolicy().hasHeightForWidth())
        self.Browse_ori_val_pb.setSizePolicy(sizePolicy)
        self.Browse_ori_val_pb.setMinimumSize(QSize(32, 0))
        self.Browse_ori_val_pb.setMaximumSize(QSize(32, 16777215))

        self.horizontalLayout.addWidget(self.Browse_ori_val_pb)


        self.gridLayout_2.addWidget(self.widget_2, 2, 1, 1, 1)

        self.gridLayout_2.setColumnStretch(0, 1)
        self.gridLayout_2.setColumnStretch(1, 5)

        self.gridLayout_4.addWidget(self.groupBox_2, 2, 0, 1, 3)

        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setMinimumSize(QSize(0, 35))
        self.Dialog_head_f.setMaximumSize(QSize(16777215, 35))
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


        self.gridLayout_4.addWidget(self.Dialog_head_f, 0, 0, 1, 3)

        self.groupBox = QGroupBox(self.widget)
        self.groupBox.setObjectName(u"groupBox")
        self.groupBox.setFont(font)
        self.groupBox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gridLayout_3 = QGridLayout(self.groupBox)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.gridLayout_3.setVerticalSpacing(15)
        self.label_5 = QLabel(self.groupBox)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setFont(font1)

        self.gridLayout_3.addWidget(self.label_5, 0, 0, 1, 1)

        self.label = QLabel(self.groupBox)
        self.label.setObjectName(u"label")
        self.label.setFont(font1)

        self.gridLayout_3.addWidget(self.label, 1, 0, 1, 1)

        self.label_2 = QLabel(self.groupBox)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setFont(font1)

        self.gridLayout_3.addWidget(self.label_2, 2, 0, 1, 1)

        self.Seg_suffix_cbb = QComboBox(self.groupBox)
        self.Seg_suffix_cbb.addItem("")
        self.Seg_suffix_cbb.addItem("")
        self.Seg_suffix_cbb.addItem("")
        self.Seg_suffix_cbb.addItem("")
        self.Seg_suffix_cbb.setObjectName(u"Seg_suffix_cbb")
        self.Seg_suffix_cbb.setFont(font1)

        self.gridLayout_3.addWidget(self.Seg_suffix_cbb, 0, 1, 1, 1)

        self.widget_3 = QWidget(self.groupBox)
        self.widget_3.setObjectName(u"widget_3")
        self.horizontalLayout_2 = QHBoxLayout(self.widget_3)
        self.horizontalLayout_2.setSpacing(2)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.horizontalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.Seg_train_p_le = QLineEdit(self.widget_3)
        self.Seg_train_p_le.setObjectName(u"Seg_train_p_le")
        self.Seg_train_p_le.setFont(font1)

        self.horizontalLayout_2.addWidget(self.Seg_train_p_le)

        self.Browse_seg_train_pb = QPushButton(self.widget_3)
        self.Browse_seg_train_pb.setObjectName(u"Browse_seg_train_pb")
        sizePolicy.setHeightForWidth(self.Browse_seg_train_pb.sizePolicy().hasHeightForWidth())
        self.Browse_seg_train_pb.setSizePolicy(sizePolicy)
        self.Browse_seg_train_pb.setMinimumSize(QSize(32, 0))
        self.Browse_seg_train_pb.setMaximumSize(QSize(32, 16777215))

        self.horizontalLayout_2.addWidget(self.Browse_seg_train_pb)


        self.gridLayout_3.addWidget(self.widget_3, 1, 1, 1, 1)

        self.widget_5 = QWidget(self.groupBox)
        self.widget_5.setObjectName(u"widget_5")
        self.horizontalLayout_3 = QHBoxLayout(self.widget_5)
        self.horizontalLayout_3.setSpacing(2)
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.horizontalLayout_3.setContentsMargins(0, 0, 0, 0)
        self.Seg_val_p_le = QLineEdit(self.widget_5)
        self.Seg_val_p_le.setObjectName(u"Seg_val_p_le")
        self.Seg_val_p_le.setFont(font1)

        self.horizontalLayout_3.addWidget(self.Seg_val_p_le)

        self.Browse_seg_val_pb = QPushButton(self.widget_5)
        self.Browse_seg_val_pb.setObjectName(u"Browse_seg_val_pb")
        sizePolicy.setHeightForWidth(self.Browse_seg_val_pb.sizePolicy().hasHeightForWidth())
        self.Browse_seg_val_pb.setSizePolicy(sizePolicy)
        self.Browse_seg_val_pb.setMinimumSize(QSize(32, 0))
        self.Browse_seg_val_pb.setMaximumSize(QSize(32, 16777215))

        self.horizontalLayout_3.addWidget(self.Browse_seg_val_pb)


        self.gridLayout_3.addWidget(self.widget_5, 2, 1, 1, 1)

        self.gridLayout_3.setColumnStretch(0, 1)
        self.gridLayout_3.setColumnStretch(1, 5)

        self.gridLayout_4.addWidget(self.groupBox, 1, 0, 1, 3)

        self.horizontalSpacer_2 = QSpacerItem(109, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_4.addItem(self.horizontalSpacer_2, 4, 0, 1, 1)

        self.Convert_pb = QPushButton(self.widget)
        self.Convert_pb.setObjectName(u"Convert_pb")
        self.Convert_pb.setMaximumSize(QSize(72, 32))
        self.Convert_pb.setMinimumSize(QSize(72, 32))
        font2 = QFont()
        font2.setFamilies([u"Arial"])
        font2.setPointSize(11)
        self.Convert_pb.setFont(font2)

        self.gridLayout_4.addWidget(self.Convert_pb, 4, 1, 1, 1)

        self.horizontalSpacer = QSpacerItem(108, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_4.addItem(self.horizontalSpacer, 4, 2, 1, 1)

        self.groupBox_3 = QGroupBox(self.widget)
        self.groupBox_3.setObjectName(u"groupBox_3")
        self.groupBox_3.setFont(font1)
        self.groupBox_3.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.horizontalLayout_5 = QHBoxLayout(self.groupBox_3)
        self.horizontalLayout_5.setObjectName(u"horizontalLayout_5")
        self.label_7 = QLabel(self.groupBox_3)
        self.label_7.setObjectName(u"label_7")
        self.label_7.setFont(font1)

        self.horizontalLayout_5.addWidget(self.label_7)

        self.Yolo_p_le = QLineEdit(self.groupBox_3)
        self.Yolo_p_le.setObjectName(u"Yolo_p_le")
        self.Yolo_p_le.setFont(font1)

        self.horizontalLayout_5.addWidget(self.Yolo_p_le)

        self.Browse_yolo_pb = QPushButton(self.groupBox_3)
        self.Browse_yolo_pb.setObjectName(u"Browse_yolo_pb")
        sizePolicy.setHeightForWidth(self.Browse_yolo_pb.sizePolicy().hasHeightForWidth())
        self.Browse_yolo_pb.setSizePolicy(sizePolicy)
        self.Browse_yolo_pb.setMinimumSize(QSize(32, 0))
        self.Browse_yolo_pb.setMaximumSize(QSize(32, 16777215))

        self.horizontalLayout_5.addWidget(self.Browse_yolo_pb)


        self.gridLayout_4.addWidget(self.groupBox_3, 3, 0, 1, 3)


        self.gridLayout.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.groupBox_2.setTitle(QCoreApplication.translate("Dialog", u"\u539f\u56fe\u50cf", None))
        self.label_6.setText(QCoreApplication.translate("Dialog", u"\u56fe\u50cf\u540e\u7f00\uff1a", None))
        self.Ori_suffix_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"jpg", None))
        self.Ori_suffix_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"png", None))
        self.Ori_suffix_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"bnp", None))
        self.Ori_suffix_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"jpeg", None))

        self.label_3.setText(QCoreApplication.translate("Dialog", u"\u8bad\u7ec3\u8def\u5f84\uff1a", None))
        self.label_4.setText(QCoreApplication.translate("Dialog", u"\u9a8c\u8bc1\u8def\u5f84\uff1a", None))
        self.Browse_ori_train_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.Browse_ori_val_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"png\u5206\u5272\u56fe\u50cf\u8f6cyolo", None))
        self.Dialog_close_pb.setText("")
        self.groupBox.setTitle(QCoreApplication.translate("Dialog", u"\u5206\u5272\u56fe\u50cf", None))
        self.label_5.setText(QCoreApplication.translate("Dialog", u"\u56fe\u50cf\u540e\u7f00\uff1a", None))
        self.label.setText(QCoreApplication.translate("Dialog", u"\u8bad\u7ec3\u8def\u5f84\uff1a", None))
        self.label_2.setText(QCoreApplication.translate("Dialog", u"\u9a8c\u8bc1\u8def\u5f84\uff1a", None))
        self.Seg_suffix_cbb.setItemText(0, QCoreApplication.translate("Dialog", u"png", None))
        self.Seg_suffix_cbb.setItemText(1, QCoreApplication.translate("Dialog", u"jpg", None))
        self.Seg_suffix_cbb.setItemText(2, QCoreApplication.translate("Dialog", u"bnp", None))
        self.Seg_suffix_cbb.setItemText(3, QCoreApplication.translate("Dialog", u"jpeg", None))

        self.Browse_seg_train_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.Browse_seg_val_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.Convert_pb.setText(QCoreApplication.translate("Dialog", u"\u8f6c\u6362", None))
        self.groupBox_3.setTitle(QCoreApplication.translate("Dialog", u"YOLO", None))
        self.label_7.setText(QCoreApplication.translate("Dialog", u"yolo\u8def\u5f84\uff1a", None))
        self.Browse_yolo_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
    # retranslateUi

