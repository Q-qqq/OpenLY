# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'coco2yoloQT_1.ui'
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
from PySide6.QtWidgets import (QApplication, QComboBox, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget)

class Ui_Form(object):
    def setupUi(self, Form):
        if not Form.objectName():
            Form.setObjectName(u"Form")
        Form.resize(439, 469)
        self.verticalLayout_main = QVBoxLayout(Form)
        self.verticalLayout_main.setObjectName(u"verticalLayout_main")
        self.pathsGroupBox = QGroupBox(Form)
        self.pathsGroupBox.setObjectName(u"pathsGroupBox")
        self.gridLayout_paths = QGridLayout(self.pathsGroupBox)
        self.gridLayout_paths.setObjectName(u"gridLayout_paths")
        self.label = QLabel(self.pathsGroupBox)
        self.label.setObjectName(u"label")
        font = QFont()
        font.setFamilies([u"\u5b8b\u4f53"])
        font.setPointSize(11)
        self.label.setFont(font)

        self.gridLayout_paths.addWidget(self.label, 0, 0, 1, 1)

        self.horizontalLayout = QHBoxLayout()
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.COCO_path_le = QLineEdit(self.pathsGroupBox)
        self.COCO_path_le.setObjectName(u"COCO_path_le")

        self.horizontalLayout.addWidget(self.COCO_path_le)

        self.Browse_coco_pb = QPushButton(self.pathsGroupBox)
        self.Browse_coco_pb.setObjectName(u"Browse_coco_pb")
        self.Browse_coco_pb.setMaximumSize(QSize(25, 16777215))

        self.horizontalLayout.addWidget(self.Browse_coco_pb)


        self.gridLayout_paths.addLayout(self.horizontalLayout, 0, 1, 1, 1)

        self.label_2 = QLabel(self.pathsGroupBox)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setFont(font)

        self.gridLayout_paths.addWidget(self.label_2, 1, 0, 1, 1)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.YOLO_path_le = QLineEdit(self.pathsGroupBox)
        self.YOLO_path_le.setObjectName(u"YOLO_path_le")

        self.horizontalLayout_2.addWidget(self.YOLO_path_le)

        self.Browse_yolo_pb = QPushButton(self.pathsGroupBox)
        self.Browse_yolo_pb.setObjectName(u"Browse_yolo_pb")
        self.Browse_yolo_pb.setMaximumSize(QSize(25, 16777215))

        self.horizontalLayout_2.addWidget(self.Browse_yolo_pb)


        self.gridLayout_paths.addLayout(self.horizontalLayout_2, 1, 1, 1, 1)


        self.verticalLayout_main.addWidget(self.pathsGroupBox)

        self.foldersGroupBox = QGroupBox(Form)
        self.foldersGroupBox.setObjectName(u"foldersGroupBox")
        self.gridLayout_folders = QGridLayout(self.foldersGroupBox)
        self.gridLayout_folders.setObjectName(u"gridLayout_folders")
        self.label_3 = QLabel(self.foldersGroupBox)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setFont(font)

        self.gridLayout_folders.addWidget(self.label_3, 0, 0, 1, 1)

        self.Train_img_dn_le = QLineEdit(self.foldersGroupBox)
        self.Train_img_dn_le.setObjectName(u"Train_img_dn_le")

        self.gridLayout_folders.addWidget(self.Train_img_dn_le, 0, 1, 1, 1)

        self.label_4 = QLabel(self.foldersGroupBox)
        self.label_4.setObjectName(u"label_4")
        self.label_4.setFont(font)

        self.gridLayout_folders.addWidget(self.label_4, 1, 0, 1, 1)

        self.Val_img_dn_le = QLineEdit(self.foldersGroupBox)
        self.Val_img_dn_le.setObjectName(u"Val_img_dn_le")

        self.gridLayout_folders.addWidget(self.Val_img_dn_le, 1, 1, 1, 1)

        self.label_5 = QLabel(self.foldersGroupBox)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setFont(font)

        self.gridLayout_folders.addWidget(self.label_5, 2, 0, 1, 1)

        self.Annotations_dn_le = QLineEdit(self.foldersGroupBox)
        self.Annotations_dn_le.setObjectName(u"Annotations_dn_le")

        self.gridLayout_folders.addWidget(self.Annotations_dn_le, 2, 1, 1, 1)


        self.verticalLayout_main.addWidget(self.foldersGroupBox)

        self.paramsGroupBox = QGroupBox(Form)
        self.paramsGroupBox.setObjectName(u"paramsGroupBox")
        self.gridLayout_params = QGridLayout(self.paramsGroupBox)
        self.gridLayout_params.setObjectName(u"gridLayout_params")
        self.label_8 = QLabel(self.paramsGroupBox)
        self.label_8.setObjectName(u"label_8")
        self.label_8.setFont(font)

        self.gridLayout_params.addWidget(self.label_8, 0, 0, 1, 1)

        self.Annotation_suffix_le = QLineEdit(self.paramsGroupBox)
        self.Annotation_suffix_le.setObjectName(u"Annotation_suffix_le")

        self.gridLayout_params.addWidget(self.Annotation_suffix_le, 0, 1, 1, 1)

        self.label_6 = QLabel(self.paramsGroupBox)
        self.label_6.setObjectName(u"label_6")
        self.label_6.setFont(font)

        self.gridLayout_params.addWidget(self.label_6, 1, 0, 1, 1)

        self.Annotation_type_cbb = QComboBox(self.paramsGroupBox)
        self.Annotation_type_cbb.addItem("")
        self.Annotation_type_cbb.addItem("")
        self.Annotation_type_cbb.setObjectName(u"Annotation_type_cbb")

        self.gridLayout_params.addWidget(self.Annotation_type_cbb, 1, 1, 1, 1)

        self.label_7 = QLabel(self.paramsGroupBox)
        self.label_7.setObjectName(u"label_7")
        self.label_7.setFont(font)

        self.gridLayout_params.addWidget(self.label_7, 2, 0, 1, 1)

        self.Task_cbb = QComboBox(self.paramsGroupBox)
        self.Task_cbb.addItem("")
        self.Task_cbb.addItem("")
        self.Task_cbb.addItem("")
        self.Task_cbb.setObjectName(u"Task_cbb")

        self.gridLayout_params.addWidget(self.Task_cbb, 2, 1, 1, 1)


        self.verticalLayout_main.addWidget(self.paramsGroupBox)

        self.Convert_pb = QPushButton(Form)
        self.Convert_pb.setObjectName(u"Convert_pb")
        font1 = QFont()
        font1.setFamilies([u"Agency FB"])
        font1.setPointSize(12)
        font1.setBold(True)
        self.Convert_pb.setFont(font1)

        self.verticalLayout_main.addWidget(self.Convert_pb)


        self.retranslateUi(Form)

        QMetaObject.connectSlotsByName(Form)
    # setupUi

    def retranslateUi(self, Form):
        Form.setWindowTitle(QCoreApplication.translate("Form", u"COCO TO YOLO", None))
        self.pathsGroupBox.setTitle(QCoreApplication.translate("Form", u"\u8def\u5f84\u8bbe\u7f6e", None))
        self.label.setText(QCoreApplication.translate("Form", u"COCO\u6570\u636e\u96c6\uff08\u52a0\u8f7d\uff09\uff1a", None))
        self.Browse_coco_pb.setText(QCoreApplication.translate("Form", u"...", None))
        self.label_2.setText(QCoreApplication.translate("Form", u"YOLO\u6570\u636e\u96c6\uff08\u5b58\u50a8\uff09\uff1a", None))
        self.Browse_yolo_pb.setText(QCoreApplication.translate("Form", u"...", None))
        self.foldersGroupBox.setTitle(QCoreApplication.translate("Form", u"\u6587\u4ef6\u5939\u540d\u79f0\u8bbe\u7f6e", None))
        self.label_3.setText(QCoreApplication.translate("Form", u"\u8bad\u7ec3\u56fe\u50cf\u6587\u4ef6\u5939\u540d\u79f0\uff1a", None))
        self.label_4.setText(QCoreApplication.translate("Form", u"\u9a8c\u8bc1\u56fe\u50cf\u6587\u4ef6\u5939\u540d\u79f0\uff1a", None))
        self.label_5.setText(QCoreApplication.translate("Form", u"\u6807\u7b7e\u6587\u4ef6\u5939\u540d\u79f0\uff1a", None))
        self.paramsGroupBox.setTitle(QCoreApplication.translate("Form", u"\u53c2\u6570\u8bbe\u7f6e", None))
        self.label_8.setText(QCoreApplication.translate("Form", u"\u6807\u7b7e\u540e\u7f00\uff1a", None))
        self.label_6.setText(QCoreApplication.translate("Form", u"\u6807\u7b7e\u7c7b\u578b\uff1a", None))
        self.Annotation_type_cbb.setItemText(0, QCoreApplication.translate("Form", u"instances", None))
        self.Annotation_type_cbb.setItemText(1, QCoreApplication.translate("Form", u"person_keypoints", None))

        self.label_7.setText(QCoreApplication.translate("Form", u"\u4efb\u52a1\uff1a", None))
        self.Task_cbb.setItemText(0, QCoreApplication.translate("Form", u"detect", None))
        self.Task_cbb.setItemText(1, QCoreApplication.translate("Form", u"segment", None))
        self.Task_cbb.setItemText(2, QCoreApplication.translate("Form", u"keypoint", None))

        self.Convert_pb.setText(QCoreApplication.translate("Form", u"\u8f6c\u6362", None))
    # retranslateUi

