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
from PySide6.QtWidgets import (QApplication, QComboBox, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLayout, QPushButton,
    QSizePolicy, QSpacerItem, QSpinBox, QWidget)

class Ui_Form(object):
    def setupUi(self, Form):
        if not Form.objectName():
            Form.setObjectName(u"Form")
        Form.resize(389, 311)
        self.gridLayout_2 = QGridLayout(Form)
        self.gridLayout_2.setObjectName(u"gridLayout_2")
        self.horizontalSpacer_5 = QSpacerItem(287, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout_2.addItem(self.horizontalSpacer_5, 4, 0, 1, 1)

        self.layout_head = QHBoxLayout()
        self.layout_head.setSpacing(2)
        self.layout_head.setObjectName(u"layout_head")
        self.layout_head.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
        self.lbl_logo = QLabel(Form)
        self.lbl_logo.setObjectName(u"lbl_logo")
        self.lbl_logo.setEnabled(True)
        self.lbl_logo.setMinimumSize(QSize(32, 32))
        self.lbl_logo.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.lbl_logo)

        self.lbl_title = QLabel(Form)
        self.lbl_title.setObjectName(u"lbl_title")
        self.lbl_title.setMinimumSize(QSize(200, 40))
        self.lbl_title.setMaximumSize(QSize(200, 40))

        self.layout_head.addWidget(self.lbl_title)

        self.horizontalSpacer_4 = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.layout_head.addItem(self.horizontalSpacer_4)

        self.btn_close = QPushButton(Form)
        self.btn_close.setObjectName(u"btn_close")
        self.btn_close.setMinimumSize(QSize(32, 32))
        self.btn_close.setMaximumSize(QSize(32, 32))

        self.layout_head.addWidget(self.btn_close)


        self.gridLayout_2.addLayout(self.layout_head, 0, 0, 1, 2)

        self.groupBox = QGroupBox(Form)
        self.groupBox.setObjectName(u"groupBox")
        self.groupBox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.groupBox.setCheckable(True)
        self.gridLayout = QGridLayout(self.groupBox)
        self.gridLayout.setObjectName(u"gridLayout")
        self.label_2 = QLabel(self.groupBox)
        self.label_2.setObjectName(u"label_2")

        self.gridLayout.addWidget(self.label_2, 0, 0, 1, 1)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer, 0, 1, 1, 1)

        self.Slice_w_sb = QSpinBox(self.groupBox)
        self.Slice_w_sb.setObjectName(u"Slice_w_sb")

        self.gridLayout.addWidget(self.Slice_w_sb, 0, 2, 1, 1)

        self.label_3 = QLabel(self.groupBox)
        self.label_3.setObjectName(u"label_3")

        self.gridLayout.addWidget(self.label_3, 1, 0, 1, 1)

        self.horizontalSpacer_2 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.gridLayout.addItem(self.horizontalSpacer_2, 1, 1, 1, 1)

        self.Slice_h_sb = QSpinBox(self.groupBox)
        self.Slice_h_sb.setObjectName(u"Slice_h_sb")

        self.gridLayout.addWidget(self.Slice_h_sb, 1, 2, 1, 1)

        self.label_4 = QLabel(self.groupBox)
        self.label_4.setObjectName(u"label_4")

        self.gridLayout.addWidget(self.label_4, 2, 0, 1, 2)

        self.Slice_w_bn_sb = QSpinBox(self.groupBox)
        self.Slice_w_bn_sb.setObjectName(u"Slice_w_bn_sb")

        self.gridLayout.addWidget(self.Slice_w_bn_sb, 2, 2, 1, 1)

        self.label_5 = QLabel(self.groupBox)
        self.label_5.setObjectName(u"label_5")

        self.gridLayout.addWidget(self.label_5, 3, 0, 1, 2)

        self.Slice_h_bn_sb = QSpinBox(self.groupBox)
        self.Slice_h_bn_sb.setObjectName(u"Slice_h_bn_sb")

        self.gridLayout.addWidget(self.Slice_h_bn_sb, 3, 2, 1, 1)

        self.gridLayout.setColumnStretch(2, 1)

        self.gridLayout_2.addWidget(self.groupBox, 1, 0, 1, 2)

        self.OK_pb = QPushButton(Form)
        self.OK_pb.setObjectName(u"OK_pb")

        self.gridLayout_2.addWidget(self.OK_pb, 4, 1, 1, 1)

        self.groupBox_2 = QGroupBox(Form)
        self.groupBox_2.setObjectName(u"groupBox_2")
        self.groupBox_2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.horizontalLayout = QHBoxLayout(self.groupBox_2)
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.label = QLabel(self.groupBox_2)
        self.label.setObjectName(u"label")

        self.horizontalLayout.addWidget(self.label)

        self.horizontalSpacer_3 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer_3)

        self.Model_scale_cbb = QComboBox(self.groupBox_2)
        self.Model_scale_cbb.setObjectName(u"Model_scale_cbb")

        self.horizontalLayout.addWidget(self.Model_scale_cbb)

        self.horizontalLayout.setStretch(2, 1)

        self.gridLayout_2.addWidget(self.groupBox_2, 2, 0, 1, 2)

        self.verticalSpacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.gridLayout_2.addItem(self.verticalSpacer, 3, 0, 1, 1)


        self.retranslateUi(Form)

        QMetaObject.connectSlotsByName(Form)
    # setupUi

    def retranslateUi(self, Form):
        Form.setWindowTitle(QCoreApplication.translate("Form", u"Form", None))
        self.lbl_logo.setText("")
        self.lbl_title.setText(QCoreApplication.translate("Form", u"\u989d\u5916\u53c2\u6570", None))
        self.btn_close.setText("")
        self.groupBox.setTitle(QCoreApplication.translate("Form", u"\u5207\u56fe", None))
        self.label_2.setText(QCoreApplication.translate("Form", u"\u5207\u56fe\u5bbd\u5ea6\uff1a", None))
        self.label_3.setText(QCoreApplication.translate("Form", u"\u5207\u56fe\u9ad8\u5ea6\uff1a", None))
        self.label_4.setText(QCoreApplication.translate("Form", u"\u5207\u56fe\u5bbd\u65b9\u5411\u6570\u91cf\uff1a", None))
        self.label_5.setText(QCoreApplication.translate("Form", u"\u5207\u56fe\u9ad8\u65b9\u5411\u6570\u91cf\uff1a", None))
        self.OK_pb.setText(QCoreApplication.translate("Form", u"\u786e\u5b9a", None))
        self.groupBox_2.setTitle(QCoreApplication.translate("Form", u"\u6a21\u578b\u53c2\u6570", None))
        self.label.setText(QCoreApplication.translate("Form", u"\u6a21\u578b\u5927\u5c0f\uff1a", None))
    # retranslateUi

