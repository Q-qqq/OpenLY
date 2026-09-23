# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'load_datasetQT.ui'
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
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog,
    QFrame, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QPushButton, QSizePolicy, QSpacerItem,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

class Ui_LoadDataset(object):
    def setupUi(self, LoadDataset):
        if not LoadDataset.objectName():
            LoadDataset.setObjectName(u"LoadDataset")
        LoadDataset.resize(640, 520)
        LoadDataset.setMinimumSize(QSize(560, 420))
        self.root_layout = QVBoxLayout(LoadDataset)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.Window_head_w = QWidget(LoadDataset)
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

        self.content_w = QWidget(LoadDataset)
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
        self.format_cbb.addItem("")
        self.format_cbb.addItem("")
        self.format_cbb.addItem("")
        self.format_cbb.addItem("")
        self.format_cbb.addItem("")
        self.format_cbb.setObjectName(u"format_cbb")
        self.format_cbb.setMinimumSize(QSize(120, 0))

        self.fmt_row.addWidget(self.format_cbb)

        self.split_l = QLabel(self.content_w)
        self.split_l.setObjectName(u"split_l")

        self.fmt_row.addWidget(self.split_l)

        self.split_cbb = QComboBox(self.content_w)
        self.split_cbb.addItem("")
        self.split_cbb.addItem("")
        self.split_cbb.addItem("")
        self.split_cbb.addItem("")
        self.split_cbb.setObjectName(u"split_cbb")
        self.split_cbb.setMinimumSize(QSize(140, 0))

        self.fmt_row.addWidget(self.split_cbb)

        self.fmt_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.fmt_row.addItem(self.fmt_spacer)

        self.parse_pb = QPushButton(self.content_w)
        self.parse_pb.setObjectName(u"parse_pb")
        self.parse_pb.setMinimumSize(QSize(88, 28))
        self.parse_pb.setMaximumSize(QSize(88, 28))

        self.fmt_row.addWidget(self.parse_pb)


        self.content_layout.addLayout(self.fmt_row)

        self.map_hint_l = QLabel(self.content_w)
        self.map_hint_l.setObjectName(u"map_hint_l")

        self.content_layout.addWidget(self.map_hint_l)

        self.mapping_tw = QTableWidget(self.content_w)
        if (self.mapping_tw.columnCount() < 3):
            self.mapping_tw.setColumnCount(3)
        __qtablewidgetitem = QTableWidgetItem()
        self.mapping_tw.setHorizontalHeaderItem(0, __qtablewidgetitem)
        __qtablewidgetitem1 = QTableWidgetItem()
        self.mapping_tw.setHorizontalHeaderItem(1, __qtablewidgetitem1)
        __qtablewidgetitem2 = QTableWidgetItem()
        self.mapping_tw.setHorizontalHeaderItem(2, __qtablewidgetitem2)
        self.mapping_tw.setObjectName(u"mapping_tw")
        self.mapping_tw.setFrameShape(QFrame.Shape.NoFrame)
        self.mapping_tw.setAlternatingRowColors(True)
        self.mapping_tw.setShowGrid(True)
        self.mapping_tw.setWordWrap(False)
        self.mapping_tw.setCornerButtonEnabled(False)
        self.mapping_tw.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.mapping_tw.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mapping_tw.setColumnCount(3)
        self.mapping_tw.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mapping_tw.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.mapping_tw.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mapping_tw.horizontalHeader().setVisible(True)
        self.mapping_tw.horizontalHeader().setMinimumSectionSize(100)
        self.mapping_tw.horizontalHeader().setHighlightSections(False)
        self.mapping_tw.horizontalHeader().setStretchLastSection(True)
        self.mapping_tw.verticalHeader().setVisible(False)
        self.mapping_tw.verticalHeader().setDefaultSectionSize(40)

        self.content_layout.addWidget(self.mapping_tw)

        self.footer_row = QHBoxLayout()
        self.footer_row.setSpacing(8)
        self.footer_row.setObjectName(u"footer_row")
        self.footer_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.footer_row.addItem(self.footer_spacer)

        self.ok_pb = QPushButton(self.content_w)
        self.ok_pb.setObjectName(u"ok_pb")
        self.ok_pb.setMinimumSize(QSize(88, 32))
        self.ok_pb.setMaximumSize(QSize(88, 32))

        self.footer_row.addWidget(self.ok_pb)

        self.cancel_pb = QPushButton(self.content_w)
        self.cancel_pb.setObjectName(u"cancel_pb")
        self.cancel_pb.setMinimumSize(QSize(88, 32))
        self.cancel_pb.setMaximumSize(QSize(88, 32))

        self.footer_row.addWidget(self.cancel_pb)


        self.content_layout.addLayout(self.footer_row)


        self.root_layout.addWidget(self.content_w)


        self.retranslateUi(LoadDataset)

        QMetaObject.connectSlotsByName(LoadDataset)
    # setupUi

    def retranslateUi(self, LoadDataset):
        LoadDataset.setWindowTitle(QCoreApplication.translate("LoadDataset", u"\u52a0\u8f7d\u6570\u636e\u96c6", None))
        self.Dialog_logo_l.setText("")
        self.Dialog_title_l.setText(QCoreApplication.translate("LoadDataset", u"\u52a0\u8f7d\u6570\u636e\u96c6", None))
        self.Dialog_close_pb.setText(QCoreApplication.translate("LoadDataset", u"X", None))
        self.path_l.setText(QCoreApplication.translate("LoadDataset", u"\u6570\u636e\u96c6\u8def\u5f84", None))
        self.path_le.setPlaceholderText(QCoreApplication.translate("LoadDataset", u"\u9009\u62e9\u5916\u90e8\u6570\u636e\u96c6\u6587\u4ef6\u5939\u2026", None))
#if QT_CONFIG(tooltip)
        self.browse_pb.setToolTip(QCoreApplication.translate("LoadDataset", u"\u6d4f\u89c8\u6570\u636e\u96c6\u6587\u4ef6\u5939", None))
#endif // QT_CONFIG(tooltip)
        self.browse_pb.setText(QCoreApplication.translate("LoadDataset", u"\u6d4f\u89c8", None))
        self.format_l.setText(QCoreApplication.translate("LoadDataset", u"\u6570\u636e\u96c6\u683c\u5f0f", None))
        self.format_cbb.setItemText(0, QCoreApplication.translate("LoadDataset", u"YOLO", None))
        self.format_cbb.setItemText(1, QCoreApplication.translate("LoadDataset", u"COCO", None))
        self.format_cbb.setItemText(2, QCoreApplication.translate("LoadDataset", u"VOC", None))
        self.format_cbb.setItemText(3, QCoreApplication.translate("LoadDataset", u"PNG", None))
        self.format_cbb.setItemText(4, QCoreApplication.translate("LoadDataset", u"HK", None))

        self.split_l.setText(QCoreApplication.translate("LoadDataset", u"\u5bfc\u5165\u5230", None))
        self.split_cbb.setItemText(0, QCoreApplication.translate("LoadDataset", u"\u4fdd\u6301\u6e90\u5212\u5206", None))
        self.split_cbb.setItemText(1, QCoreApplication.translate("LoadDataset", u"\u8bad\u7ec3\u96c6", None))
        self.split_cbb.setItemText(2, QCoreApplication.translate("LoadDataset", u"\u9a8c\u8bc1\u96c6", None))
        self.split_cbb.setItemText(3, QCoreApplication.translate("LoadDataset", u"\u975e\u8bad\u7ec3\u96c6", None))

#if QT_CONFIG(tooltip)
        self.split_cbb.setToolTip(QCoreApplication.translate("LoadDataset", u"\u65e0\u6e90\u5212\u5206\u65f6\uff0c\u300c\u4fdd\u6301\u6e90\u5212\u5206\u300d\u6309\u8bad\u7ec3\u96c6\u5904\u7406", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.parse_pb.setToolTip(QCoreApplication.translate("LoadDataset", u"\u6309\u6240\u9009\u683c\u5f0f\u89e3\u6790\u79cd\u7c7b", None))
#endif // QT_CONFIG(tooltip)
        self.parse_pb.setText(QCoreApplication.translate("LoadDataset", u"\u89e3\u6790", None))
        self.map_hint_l.setText(QCoreApplication.translate("LoadDataset", u"\u79cd\u7c7b\u6620\u5c04\uff08\u9009\u62e9\u6bcf\u79cd\u6e90\u7c7b\u522b\u7684\u5904\u7406\u65b9\u5f0f\uff09", None))
        ___qtablewidgetitem = self.mapping_tw.horizontalHeaderItem(0)
        ___qtablewidgetitem.setText(QCoreApplication.translate("LoadDataset", u"\u6e90\u79cd\u7c7b", None));
        ___qtablewidgetitem1 = self.mapping_tw.horizontalHeaderItem(1)
        ___qtablewidgetitem1.setText(QCoreApplication.translate("LoadDataset", u"\u64cd\u4f5c", None));
        ___qtablewidgetitem2 = self.mapping_tw.horizontalHeaderItem(2)
        ___qtablewidgetitem2.setText(QCoreApplication.translate("LoadDataset", u"\u76ee\u6807\u79cd\u7c7b", None));
#if QT_CONFIG(tooltip)
        self.ok_pb.setToolTip(QCoreApplication.translate("LoadDataset", u"\u6309\u6620\u5c04\u5408\u5e76\u5230\u5f53\u524d\u6570\u636e\u96c6", None))
#endif // QT_CONFIG(tooltip)
        self.ok_pb.setText(QCoreApplication.translate("LoadDataset", u"\u786e\u5b9a", None))
        self.cancel_pb.setText(QCoreApplication.translate("LoadDataset", u"\u53d6\u6d88", None))
    # retranslateUi

