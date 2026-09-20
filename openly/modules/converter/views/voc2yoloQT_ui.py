# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'voc2yoloQT.ui'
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
from PySide6.QtWidgets import (QApplication, QDialog, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSizePolicy, QSpacerItem, QVBoxLayout,
    QWidget)

class Ui_Dialog(object):
    def setupUi(self, Dialog):
        if not Dialog.objectName():
            Dialog.setObjectName(u"Dialog")
        Dialog.resize(454, 305)
        self.gridLayout = QGridLayout(Dialog)
        self.gridLayout.setObjectName(u"gridLayout")
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.widget = QWidget(Dialog)
        self.widget.setObjectName(u"widget")
        self.verticalLayout = QVBoxLayout(self.widget)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.verticalLayout.setContentsMargins(0, 0, 0, 9)
        self.Dialog_head_f = QFrame(self.widget)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setMinimumSize(QSize(0, 35))
        self.Dialog_head_f.setMaximumSize(QSize(16777215, 35))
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

        self.pathGroup = QGroupBox(self.widget)
        self.pathGroup.setObjectName(u"pathGroup")
        self.gridLayout_2 = QGridLayout(self.pathGroup)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.label = QLabel(self.pathGroup)
        self.label.setObjectName(u"label")
        font = QFont()
        font.setFamilies([u"\u5b8b\u4f53"])
        font.setPointSize(11)
        self.label.setFont(font)

        self.gridLayout_2.addWidget(self.label, 0, 0, 1, 1)

        self.horizontalLayout = QHBoxLayout()
        self.horizontalLayout.setSpacing(2)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.VOC_path_le = QLineEdit(self.pathGroup)
        self.VOC_path_le.setObjectName(u"VOC_path_le")
        font1 = QFont()
        font1.setFamilies([u"\u5b8b\u4f53"])
        font1.setPointSize(10)
        self.VOC_path_le.setFont(font1)
        self.VOC_path_le.setStyleSheet(u"")

        self.horizontalLayout.addWidget(self.VOC_path_le)

        self.Browse_voc_pb = QPushButton(self.pathGroup)
        self.Browse_voc_pb.setObjectName(u"Browse_voc_pb")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.Browse_voc_pb.sizePolicy().hasHeightForWidth())
        self.Browse_voc_pb.setSizePolicy(sizePolicy)
        self.Browse_voc_pb.setMinimumSize(QSize(32, 0))
        self.Browse_voc_pb.setMaximumSize(QSize(32, 16777215))
        self.Browse_voc_pb.setFont(font1)
        self.Browse_voc_pb.setStyleSheet(u"")

        self.horizontalLayout.addWidget(self.Browse_voc_pb)


        self.gridLayout_2.addLayout(self.horizontalLayout, 0, 1, 1, 1)

        self.label_2 = QLabel(self.pathGroup)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setFont(font)

        self.gridLayout_2.addWidget(self.label_2, 1, 0, 1, 1)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setSpacing(2)
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.YOLO_path_le = QLineEdit(self.pathGroup)
        self.YOLO_path_le.setObjectName(u"YOLO_path_le")
        self.YOLO_path_le.setFont(font1)
        self.YOLO_path_le.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.YOLO_path_le)

        self.Browse_yolo_pb = QPushButton(self.pathGroup)
        self.Browse_yolo_pb.setObjectName(u"Browse_yolo_pb")
        sizePolicy.setHeightForWidth(self.Browse_yolo_pb.sizePolicy().hasHeightForWidth())
        self.Browse_yolo_pb.setSizePolicy(sizePolicy)
        self.Browse_yolo_pb.setMinimumSize(QSize(32, 0))
        self.Browse_yolo_pb.setMaximumSize(QSize(32, 16777215))
        self.Browse_yolo_pb.setFont(font1)
        self.Browse_yolo_pb.setStyleSheet(u"")

        self.horizontalLayout_2.addWidget(self.Browse_yolo_pb)


        self.gridLayout_2.addLayout(self.horizontalLayout_2, 1, 1, 1, 1)


        self.verticalLayout.addWidget(self.pathGroup)

        self.folderGroup = QGroupBox(self.widget)
        self.folderGroup.setObjectName(u"folderGroup")
        self.gridLayout_3 = QGridLayout(self.folderGroup)
        self.gridLayout_3.setObjectName(u"gridLayout_3")
        self.label_3 = QLabel(self.folderGroup)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setFont(font)

        self.gridLayout_3.addWidget(self.label_3, 0, 0, 1, 1)

        self.Img_dn_le = QLineEdit(self.folderGroup)
        self.Img_dn_le.setObjectName(u"Img_dn_le")
        self.Img_dn_le.setFont(font1)
        self.Img_dn_le.setStyleSheet(u"")

        self.gridLayout_3.addWidget(self.Img_dn_le, 0, 1, 1, 1)

        self.label_4 = QLabel(self.folderGroup)
        self.label_4.setObjectName(u"label_4")
        self.label_4.setFont(font)

        self.gridLayout_3.addWidget(self.label_4, 1, 0, 1, 1)

        self.Annotation_dn_le = QLineEdit(self.folderGroup)
        self.Annotation_dn_le.setObjectName(u"Annotation_dn_le")
        self.Annotation_dn_le.setFont(font1)
        self.Annotation_dn_le.setStyleSheet(u"")

        self.gridLayout_3.addWidget(self.Annotation_dn_le, 1, 1, 1, 1)

        self.label_5 = QLabel(self.folderGroup)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setFont(font)

        self.gridLayout_3.addWidget(self.label_5, 2, 0, 1, 1)

        self.Annotation_suffix_le = QLineEdit(self.folderGroup)
        self.Annotation_suffix_le.setObjectName(u"Annotation_suffix_le")
        self.Annotation_suffix_le.setFont(font1)
        self.Annotation_suffix_le.setStyleSheet(u"")

        self.gridLayout_3.addWidget(self.Annotation_suffix_le, 2, 1, 1, 1)

        self.label_6 = QLabel(self.folderGroup)
        self.label_6.setObjectName(u"label_6")
        self.label_6.setFont(font)

        self.gridLayout_3.addWidget(self.label_6, 3, 0, 1, 1)

        self.Sets_name_le = QLineEdit(self.folderGroup)
        self.Sets_name_le.setObjectName(u"Sets_name_le")
        self.Sets_name_le.setFont(font1)
        self.Sets_name_le.setStyleSheet(u"")

        self.gridLayout_3.addWidget(self.Sets_name_le, 3, 1, 1, 1)


        self.verticalLayout.addWidget(self.folderGroup)

        self.horizontalLayout_3 = QHBoxLayout()
        self.horizontalLayout_3.setObjectName(u"horizontalLayout_3")
        self.Convert_pb = QPushButton(self.widget)
        self.Convert_pb.setObjectName(u"Convert_pb")
        self.Convert_pb.setMaximumSize(QSize(72, 32))
        self.Convert_pb.setMinimumSize(QSize(72, 32))
        font2 = QFont()
        font2.setFamilies([u"Agency FB"])
        font2.setPointSize(11)
        font2.setBold(False)
        self.Convert_pb.setFont(font2)
        self.Convert_pb.setStyleSheet(u"")

        self.horizontalLayout_3.addWidget(self.Convert_pb)


        self.verticalLayout.addLayout(self.horizontalLayout_3)


        self.gridLayout.addWidget(self.widget, 0, 0, 1, 1)


        self.retranslateUi(Dialog)

        QMetaObject.connectSlotsByName(Dialog)
    # setupUi

    def retranslateUi(self, Dialog):
        Dialog.setWindowTitle(QCoreApplication.translate("Dialog", u"Dialog", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("Dialog", u"\u5f00\u59cb", None))
        self.Dialog_close_pb.setText("")
        self.pathGroup.setTitle(QCoreApplication.translate("Dialog", u"\u8def\u5f84\u8bbe\u7f6e", None))
        self.label.setText(QCoreApplication.translate("Dialog", u"VOC\u6570\u636e\u96c6\uff08\u52a0\u8f7d\uff09\uff1a", None))
        self.Browse_voc_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.label_2.setText(QCoreApplication.translate("Dialog", u"YOLO\u6570\u636e\u96c6\uff08\u5b58\u50a8\uff09\uff1a", None))
        self.Browse_yolo_pb.setText(QCoreApplication.translate("Dialog", u"...", None))
        self.folderGroup.setTitle(QCoreApplication.translate("Dialog", u"\u6587\u4ef6\u5939\u8bbe\u7f6e", None))
        self.label_3.setText(QCoreApplication.translate("Dialog", u"\u56fe\u50cf\u6587\u4ef6\u5939\u540d\u79f0\uff1a", None))
        self.label_4.setText(QCoreApplication.translate("Dialog", u"\u6807\u7b7e\u6587\u4ef6\u5939\u540d\u79f0\uff1a", None))
        self.label_5.setText(QCoreApplication.translate("Dialog", u"\u6807\u7b7e\u6587\u4ef6\u540e\u7f00\uff1a", None))
        self.label_6.setText(QCoreApplication.translate("Dialog", u"\u6570\u636e\u96c6\u5206\u62e3\u8def\u5f84\u540d\u79f0\uff1a", None))
        self.Convert_pb.setText(QCoreApplication.translate("Dialog", u"\u8f6c\u6362", None))
    # retranslateUi

