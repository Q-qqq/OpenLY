# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'export_datasetQT.ui'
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
    QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSizePolicy, QSpacerItem, QVBoxLayout, QWidget)

class Ui_ExportDataset(object):
    def setupUi(self, ExportDataset):
        if not ExportDataset.objectName():
            ExportDataset.setObjectName(u"ExportDataset")
        ExportDataset.resize(520, 220)
        ExportDataset.setMinimumSize(QSize(480, 200))
        self.root_layout = QVBoxLayout(ExportDataset)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.Window_head_w = QWidget(ExportDataset)
        self.Window_head_w.setObjectName(u"Window_head_w")
        self.Window_head_w.setMinimumSize(QSize(0, 30))
        self.head_wrapper = QVBoxLayout(self.Window_head_w)
        self.head_wrapper.setSpacing(0)
        self.head_wrapper.setObjectName(u"head_wrapper")
        self.head_wrapper.setContentsMargins(0, 0, 0, 0)
        self.Dialog_head_f = QFrame(self.Window_head_w)
        self.Dialog_head_f.setObjectName(u"Dialog_head_f")
        self.Dialog_head_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.Dialog_head_f.setFrameShadow(QFrame.Shadow.Raised)
        self.Head_layout = QHBoxLayout(self.Dialog_head_f)
        self.Head_layout.setSpacing(0)
        self.Head_layout.setObjectName(u"Head_layout")
        self.Head_layout.setContentsMargins(0, 0, 0, 0)
        self.Dialog_logo_l = QLabel(self.Dialog_head_f)
        self.Dialog_logo_l.setObjectName(u"Dialog_logo_l")
        self.Dialog_logo_l.setMinimumSize(QSize(32, 32))
        self.Dialog_logo_l.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_logo_l)

        self.Dialog_title_l = QLabel(self.Dialog_head_f)
        self.Dialog_title_l.setObjectName(u"Dialog_title_l")

        self.Head_layout.addWidget(self.Dialog_title_l)

        self.header_spacer = QSpacerItem(80, 32, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.Head_layout.addItem(self.header_spacer)

        self.Dialog_close_pb = QPushButton(self.Dialog_head_f)
        self.Dialog_close_pb.setObjectName(u"Dialog_close_pb")
        self.Dialog_close_pb.setMinimumSize(QSize(32, 32))
        self.Dialog_close_pb.setMaximumSize(QSize(32, 32))

        self.Head_layout.addWidget(self.Dialog_close_pb)


        self.head_wrapper.addWidget(self.Dialog_head_f)


        self.root_layout.addWidget(self.Window_head_w)

        self.content_w = QWidget(ExportDataset)
        self.content_w.setObjectName(u"content_w")
        self.content_layout = QVBoxLayout(self.content_w)
        self.content_layout.setSpacing(8)
        self.content_layout.setObjectName(u"content_layout")
        self.content_layout.setContentsMargins(12, 8, 12, 12)
        self.path_row = QHBoxLayout()
        self.path_row.setSpacing(6)
        self.path_row.setObjectName(u"path_row")
        self.path_l = QLabel(self.content_w)
        self.path_l.setObjectName(u"path_l")
        self.path_l.setMinimumSize(QSize(72, 0))

        self.path_row.addWidget(self.path_l)

        self.path_le = QLineEdit(self.content_w)
        self.path_le.setObjectName(u"path_le")

        self.path_row.addWidget(self.path_le)

        self.browse_pb = QPushButton(self.content_w)
        self.browse_pb.setObjectName(u"browse_pb")
        self.browse_pb.setMinimumSize(QSize(72, 28))
        self.browse_pb.setMaximumSize(QSize(72, 28))

        self.path_row.addWidget(self.browse_pb)


        self.content_layout.addLayout(self.path_row)

        self.fmt_row = QHBoxLayout()
        self.fmt_row.setSpacing(6)
        self.fmt_row.setObjectName(u"fmt_row")
        self.format_l = QLabel(self.content_w)
        self.format_l.setObjectName(u"format_l")
        self.format_l.setMinimumSize(QSize(72, 0))

        self.fmt_row.addWidget(self.format_l)

        self.format_cbb = QComboBox(self.content_w)
        self.format_cbb.setObjectName(u"format_cbb")
        self.format_cbb.setMinimumSize(QSize(160, 0))

        self.fmt_row.addWidget(self.format_cbb)

        self.fmt_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.fmt_row.addItem(self.fmt_spacer)


        self.content_layout.addLayout(self.fmt_row)

        self.hint_l = QLabel(self.content_w)
        self.hint_l.setObjectName(u"hint_l")
        self.hint_l.setWordWrap(True)

        self.content_layout.addWidget(self.hint_l)

        self.content_spacer = QSpacerItem(20, 12, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.content_layout.addItem(self.content_spacer)

        self.footer_row = QHBoxLayout()
        self.footer_row.setSpacing(8)
        self.footer_row.setObjectName(u"footer_row")
        self.footer_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.footer_row.addItem(self.footer_spacer)

        self.ok_pb = QPushButton(self.content_w)
        self.ok_pb.setObjectName(u"ok_pb")
        self.ok_pb.setMinimumSize(QSize(88, 28))

        self.footer_row.addWidget(self.ok_pb)

        self.cancel_pb = QPushButton(self.content_w)
        self.cancel_pb.setObjectName(u"cancel_pb")
        self.cancel_pb.setMinimumSize(QSize(88, 28))

        self.footer_row.addWidget(self.cancel_pb)


        self.content_layout.addLayout(self.footer_row)


        self.root_layout.addWidget(self.content_w)


        self.retranslateUi(ExportDataset)

        QMetaObject.connectSlotsByName(ExportDataset)
    # setupUi

    def retranslateUi(self, ExportDataset):
        ExportDataset.setWindowTitle(QCoreApplication.translate("ExportDataset", u"\u5bfc\u51fa\u6570\u636e\u96c6", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("ExportDataset", u"\u5bfc\u51fa\u6570\u636e\u96c6", None))
        self.Dialog_close_pb.setText(QCoreApplication.translate("ExportDataset", u"X", None))
        self.path_l.setText(QCoreApplication.translate("ExportDataset", u"\u5bfc\u51fa\u8def\u5f84", None))
        self.path_le.setPlaceholderText(QCoreApplication.translate("ExportDataset", u"\u9009\u62e9\u5bfc\u51fa\u6587\u4ef6\u5939\u2026", None))
#if QT_CONFIG(tooltip)
        self.browse_pb.setToolTip(QCoreApplication.translate("ExportDataset", u"\u6d4f\u89c8\u5bfc\u51fa\u6587\u4ef6\u5939", None))
#endif // QT_CONFIG(tooltip)
        self.browse_pb.setText(QCoreApplication.translate("ExportDataset", u"\u6d4f\u89c8", None))
        self.format_l.setText(QCoreApplication.translate("ExportDataset", u"\u5bfc\u51fa\u683c\u5f0f", None))
        self.hint_l.setText(QCoreApplication.translate("ExportDataset", u"\u5c06\u5bfc\u51fa\u5f53\u524d\u9879\u76ee\u7684\u8bad\u7ec3\u96c6\u4e0e\u9a8c\u8bc1\u96c6\uff08\u4e0d\u542b\u975e\u8bad\u7ec3\u96c6\uff09\u3002", None))
        self.ok_pb.setText(QCoreApplication.translate("ExportDataset", u"\u5bfc\u51fa", None))
        self.cancel_pb.setText(QCoreApplication.translate("ExportDataset", u"\u53d6\u6d88", None))
    # retranslateUi

