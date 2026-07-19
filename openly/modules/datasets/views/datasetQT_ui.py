# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'datasetQT.ui'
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
from PySide6.QtWidgets import (QApplication, QComboBox, QDateEdit, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListView, QPushButton, QScrollArea,
    QSizePolicy, QSpacerItem, QSplitter, QVBoxLayout,
    QWidget)

class Ui_Dataset(object):
    def setupUi(self, Dataset):
        if not Dataset.objectName():
            Dataset.setObjectName(u"Dataset")
        Dataset.resize(1054, 236)
        self.root_layout = QVBoxLayout(Dataset)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.images_splitter = QSplitter(Dataset)
        self.images_splitter.setObjectName(u"images_splitter")
        self.images_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.images_f = QFrame(self.images_splitter)
        self.images_f.setObjectName(u"images_f")
        self.images_f.setFrameShape(QFrame.Shape.StyledPanel)
        self.images_f.setFrameShadow(QFrame.Shadow.Raised)
        self.images_f_layout = QVBoxLayout(self.images_f)
        self.images_f_layout.setObjectName(u"images_f_layout")
        self.images_f_layout.setContentsMargins(0, 0, 0, 0)
        self.images_lv = QListView(self.images_f)
        self.images_lv.setObjectName(u"images_lv")

        self.images_f_layout.addWidget(self.images_lv)

        self.images_splitter.addWidget(self.images_f)
        self.sift_gb = QGroupBox(self.images_splitter)
        self.sift_gb.setObjectName(u"sift_gb")
        self.sift_gb.setMaximumSize(QSize(16777215, 16777215))
        font = QFont()
        font.setFamilies([u"Microsoft YaHei UI"])
        font.setPointSize(9)
        self.sift_gb.setFont(font)
        self.sift_gb.setFlat(True)
        self.sift_gb_layout = QVBoxLayout(self.sift_gb)
        self.sift_gb_layout.setSpacing(1)
        self.sift_gb_layout.setObjectName(u"sift_gb_layout")
        self.sift_gb_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea(self.sift_gb)
        self.scroll_area.setObjectName(u"scroll_area")
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scrollAreaWidgetContents = QWidget()
        self.scrollAreaWidgetContents.setObjectName(u"scrollAreaWidgetContents")
        self.scrollAreaWidgetContents.setGeometry(QRect(0, 0, 614, 239))
        self.scroll_layout = QVBoxLayout(self.scrollAreaWidgetContents)
        self.scroll_layout.setSpacing(2)
        self.scroll_layout.setObjectName(u"scroll_layout")
        self.scroll_layout.setContentsMargins(6, 0, 6, 0)
        self.nav_widget = QWidget(self.scrollAreaWidgetContents)
        self.nav_widget.setObjectName(u"nav_widget")
        self.nav_widget.setMinimumSize(QSize(0, 35))
        self.nav_widget.setMaximumSize(QSize(16777215, 35))
        self.nav_layout = QHBoxLayout(self.nav_widget)
        self.nav_layout.setObjectName(u"nav_layout")
        self.nav_layout.setContentsMargins(2, 2, 2, 2)
        self.nav_index_l = QLabel(self.nav_widget)
        self.nav_index_l.setObjectName(u"nav_index_l")
        self.nav_index_l.setFont(font)

        self.nav_layout.addWidget(self.nav_index_l)

        self.Current_index_le = QLineEdit(self.nav_widget)
        self.Current_index_le.setObjectName(u"Current_index_le")
        self.Current_index_le.setFont(font)

        self.nav_layout.addWidget(self.Current_index_le)

        self.nav_slash_l = QLabel(self.nav_widget)
        self.nav_slash_l.setObjectName(u"nav_slash_l")
        self.nav_slash_l.setFont(font)

        self.nav_layout.addWidget(self.nav_slash_l)

        self.total_count_l = QLabel(self.nav_widget)
        self.total_count_l.setObjectName(u"total_count_l")
        self.total_count_l.setFont(font)

        self.nav_layout.addWidget(self.total_count_l)

        self.horizontalSpacer_2 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.nav_layout.addItem(self.horizontalSpacer_2)

        self.reset_pb = QPushButton(self.nav_widget)
        self.reset_pb.setObjectName(u"reset_pb")
        self.reset_pb.setFont(font)

        self.nav_layout.addWidget(self.reset_pb)

        self.refresh_pb = QPushButton(self.nav_widget)
        self.refresh_pb.setObjectName(u"refresh_pb")
        self.refresh_pb.setMinimumSize(QSize(30, 30))
        self.refresh_pb.setMaximumSize(QSize(30, 30))
        self.refresh_pb.setFont(font)

        self.nav_layout.addWidget(self.refresh_pb)


        self.scroll_layout.addWidget(self.nav_widget)

        self.nav_filter_gap = QSpacerItem(0, 4, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)

        self.scroll_layout.addItem(self.nav_filter_gap)

        self.filter_widget = QWidget(self.scrollAreaWidgetContents)
        self.filter_widget.setObjectName(u"filter_widget")
        self.filter_widget.setFont(font)
        self.filter_grid = QGridLayout(self.filter_widget)
        self.filter_grid.setObjectName(u"filter_grid")
        self.filter_grid.setHorizontalSpacing(4)
        self.filter_grid.setVerticalSpacing(5)
        self.filter_grid.setContentsMargins(2, 2, 2, 2)
        self.filter_time_l = QLabel(self.filter_widget)
        self.filter_time_l.setObjectName(u"filter_time_l")
        self.filter_time_l.setFont(font)
        self.filter_time_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.filter_grid.addWidget(self.filter_time_l, 0, 0, 1, 1)

        self.date_row = QHBoxLayout()
        self.date_row.setSpacing(2)
        self.date_row.setObjectName(u"date_row")
        self.date_start_de = QDateEdit(self.filter_widget)
        self.date_start_de.setObjectName(u"date_start_de")
        self.date_start_de.setFont(font)
        self.date_start_de.setMinimumDate(QDate(2000, 1, 1))
        self.date_start_de.setCalendarPopup(True)

        self.date_row.addWidget(self.date_start_de)

        self.date_to_l = QLabel(self.filter_widget)
        self.date_to_l.setObjectName(u"date_to_l")
        self.date_to_l.setFont(font)

        self.date_row.addWidget(self.date_to_l)

        self.date_end_de = QDateEdit(self.filter_widget)
        self.date_end_de.setObjectName(u"date_end_de")
        self.date_end_de.setFont(font)
        self.date_end_de.setMaximumDate(QDate(2099, 12, 31))
        self.date_end_de.setMinimumDate(QDate(2000, 1, 1))
        self.date_end_de.setCalendarPopup(True)

        self.date_row.addWidget(self.date_end_de)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.date_row.addItem(self.horizontalSpacer)


        self.filter_grid.addLayout(self.date_row, 0, 1, 1, 1)

        self.filter_dataset_l = QLabel(self.filter_widget)
        self.filter_dataset_l.setObjectName(u"filter_dataset_l")
        self.filter_dataset_l.setFont(font)
        self.filter_dataset_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.filter_grid.addWidget(self.filter_dataset_l, 1, 0, 1, 1)

        self.dataset_cbb = QComboBox(self.filter_widget)
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.setObjectName(u"dataset_cbb")
        self.dataset_cbb.setFont(font)

        self.filter_grid.addWidget(self.dataset_cbb, 1, 1, 1, 1)

        self.filter_class_l = QLabel(self.filter_widget)
        self.filter_class_l.setObjectName(u"filter_class_l")
        self.filter_class_l.setFont(font)
        self.filter_class_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.filter_grid.addWidget(self.filter_class_l, 2, 0, 1, 1)

        self.class_row = QHBoxLayout()
        self.class_row.setSpacing(2)
        self.class_row.setObjectName(u"class_row")
        self.class_cbb = QComboBox(self.filter_widget)
        self.class_cbb.addItem("")
        self.class_cbb.setObjectName(u"class_cbb")
        self.class_cbb.setFont(font)

        self.class_row.addWidget(self.class_cbb)

        self.class_ops_pb = QPushButton(self.filter_widget)
        self.class_ops_pb.setObjectName(u"class_ops_pb")
        self.class_ops_pb.setMinimumSize(QSize(30, 0))
        self.class_ops_pb.setMaximumSize(QSize(30, 16777215))
        self.class_ops_pb.setFont(font)

        self.class_row.addWidget(self.class_ops_pb)


        self.filter_grid.addLayout(self.class_row, 2, 1, 1, 1)

        self.filter_confusion_l = QLabel(self.filter_widget)
        self.filter_confusion_l.setObjectName(u"filter_confusion_l")
        self.filter_confusion_l.setFont(font)
        self.filter_confusion_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.filter_grid.addWidget(self.filter_confusion_l, 3, 0, 1, 1)

        self.confusion_cbb = QComboBox(self.filter_widget)
        self.confusion_cbb.addItem("")
        self.confusion_cbb.setObjectName(u"confusion_cbb")
        self.confusion_cbb.setFont(font)

        self.filter_grid.addWidget(self.confusion_cbb, 3, 1, 1, 1)

        self.filter_tags_l = QLabel(self.filter_widget)
        self.filter_tags_l.setObjectName(u"filter_tags_l")
        self.filter_tags_l.setFont(font)
        self.filter_tags_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.filter_grid.addWidget(self.filter_tags_l, 4, 0, 1, 1)

        self.tags_cbb = QComboBox(self.filter_widget)
        self.tags_cbb.setObjectName(u"tags_cbb")
        self.tags_cbb.setFont(font)
        self.tags_cbb.setEditable(True)

        self.filter_grid.addWidget(self.tags_cbb, 4, 1, 1, 1)

        self.filter_search_l = QLabel(self.filter_widget)
        self.filter_search_l.setObjectName(u"filter_search_l")
        self.filter_search_l.setFont(font)
        self.filter_search_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.filter_grid.addWidget(self.filter_search_l, 5, 0, 1, 1)

        self.search_le = QLineEdit(self.filter_widget)
        self.search_le.setObjectName(u"search_le")
        self.search_le.setFont(font)

        self.filter_grid.addWidget(self.search_le, 5, 1, 1, 1)


        self.scroll_layout.addWidget(self.filter_widget)

        self.batch_widget = QWidget(self.scrollAreaWidgetContents)
        self.batch_widget.setObjectName(u"batch_widget")
        self.batch_layout = QHBoxLayout(self.batch_widget)
        self.batch_layout.setSpacing(4)
        self.batch_layout.setObjectName(u"batch_layout")
        self.batch_layout.setContentsMargins(2, 2, 2, 2)
        self.label = QLabel(self.batch_widget)
        self.label.setObjectName(u"label")
        self.label.setMaximumSize(QSize(30, 16777215))

        self.batch_layout.addWidget(self.label)

        self.del_all_pb = QPushButton(self.batch_widget)
        self.del_all_pb.setObjectName(u"del_all_pb")
        self.del_all_pb.setFont(font)

        self.batch_layout.addWidget(self.del_all_pb)

        self.to_train_all_pb = QPushButton(self.batch_widget)
        self.to_train_all_pb.setObjectName(u"to_train_all_pb")
        self.to_train_all_pb.setFont(font)

        self.batch_layout.addWidget(self.to_train_all_pb)

        self.to_val_all_pb = QPushButton(self.batch_widget)
        self.to_val_all_pb.setObjectName(u"to_val_all_pb")
        self.to_val_all_pb.setFont(font)

        self.batch_layout.addWidget(self.to_val_all_pb)

        self.to_not_train_all_pb = QPushButton(self.batch_widget)
        self.to_not_train_all_pb.setObjectName(u"to_not_train_all_pb")
        self.to_not_train_all_pb.setFont(font)

        self.batch_layout.addWidget(self.to_not_train_all_pb)


        self.scroll_layout.addWidget(self.batch_widget)

        self.vertical_spacer = QSpacerItem(20, 40, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.scroll_layout.addItem(self.vertical_spacer)

        self.scroll_area.setWidget(self.scrollAreaWidgetContents)

        self.sift_gb_layout.addWidget(self.scroll_area)

        self.images_splitter.addWidget(self.sift_gb)

        self.root_layout.addWidget(self.images_splitter)


        self.retranslateUi(Dataset)

        QMetaObject.connectSlotsByName(Dataset)
    # setupUi

    def retranslateUi(self, Dataset):
        Dataset.setWindowTitle(QCoreApplication.translate("Dataset", u"\u6570\u636e\u96c6\u7b5b\u9009", None))
        self.sift_gb.setTitle(QCoreApplication.translate("Dataset", u"\u7b5b\u9009", None))
        self.nav_index_l.setText(QCoreApplication.translate("Dataset", u"\u5e8f\u53f7\uff1a", None))
        self.nav_slash_l.setText(QCoreApplication.translate("Dataset", u"   /", None))
        self.total_count_l.setText(QCoreApplication.translate("Dataset", u"0", None))
        self.reset_pb.setText(QCoreApplication.translate("Dataset", u"\u91cd\u7f6e", None))
        self.refresh_pb.setText(QCoreApplication.translate("Dataset", u"\u21ba", None))
        self.filter_time_l.setText(QCoreApplication.translate("Dataset", u"\u65f6\u95f4\uff1a", None))
        self.date_start_de.setSpecialValueText(QCoreApplication.translate("Dataset", u"\u8d77\u59cb\u65e5\u671f", None))
        self.date_start_de.setDisplayFormat(QCoreApplication.translate("Dataset", u"yyyy-M-d", None))
        self.date_to_l.setText(QCoreApplication.translate("Dataset", u"\u2014", None))
        self.date_end_de.setSpecialValueText(QCoreApplication.translate("Dataset", u"\u7ed3\u675f\u65e5\u671f", None))
        self.date_end_de.setDisplayFormat(QCoreApplication.translate("Dataset", u"yyyy-M-d", None))
        self.filter_dataset_l.setText(QCoreApplication.translate("Dataset", u"\u6570\u636e\u96c6\uff1a", None))
        self.dataset_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"\u603b\u6837\u672c\u96c6", None))
        self.dataset_cbb.setItemText(1, QCoreApplication.translate("Dataset", u"\u8bad\u7ec3\u96c6", None))
        self.dataset_cbb.setItemText(2, QCoreApplication.translate("Dataset", u"\u9a8c\u8bc1\u96c6", None))
        self.dataset_cbb.setItemText(3, QCoreApplication.translate("Dataset", u"\u975e\u8bad\u7ec3\u96c6", None))

        self.filter_class_l.setText(QCoreApplication.translate("Dataset", u"\u79cd\u7c7b\uff1a", None))
        self.class_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.class_ops_pb.setText(QCoreApplication.translate("Dataset", u"\u2630", None))
        self.filter_confusion_l.setText(QCoreApplication.translate("Dataset", u"\u6df7\u6dc6\u77e9\u9635\uff1a", None))
        self.confusion_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.filter_tags_l.setText(QCoreApplication.translate("Dataset", u"\u6807\u7b7e\uff1a", None))
        self.filter_search_l.setText(QCoreApplication.translate("Dataset", u"\u641c\u7d22\uff1a", None))
        self.search_le.setPlaceholderText(QCoreApplication.translate("Dataset", u"\u641c\u7d22\u6587\u4ef6\u540d...", None))
        self.label.setText(QCoreApplication.translate("Dataset", u"ALL:", None))
        self.del_all_pb.setText(QCoreApplication.translate("Dataset", u"\u5220\u9664", None))
        self.to_train_all_pb.setText(QCoreApplication.translate("Dataset", u"\u8f6c\u8bad\u7ec3\u96c6", None))
        self.to_val_all_pb.setText(QCoreApplication.translate("Dataset", u"\u8f6c\u9a8c\u8bc1\u96c6", None))
        self.to_not_train_all_pb.setText(QCoreApplication.translate("Dataset", u"\u8f6c\u975e\u8bad\u7ec3\u96c6", None))
    # retranslateUi

