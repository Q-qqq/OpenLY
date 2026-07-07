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
        Dataset.resize(960, 337)
        self.root_layout = QVBoxLayout(Dataset)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.status_l = QLabel(Dataset)
        self.status_l.setObjectName(u"status_l")
        self.status_l.setMinimumSize(QSize(0, 24))
        self.status_l.setMaximumSize(QSize(16777215, 24))
        font = QFont()
        font.setFamilies([u"Segoe UI"])
        font.setPointSize(10)
        self.status_l.setFont(font)

        self.root_layout.addWidget(self.status_l)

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
        font1 = QFont()
        font1.setFamilies([u"Segoe UI"])
        font1.setPointSize(12)
        self.sift_gb.setFont(font1)
        self.sift_gb.setFlat(True)
        self.sift_gb_layout = QVBoxLayout(self.sift_gb)
        self.sift_gb_layout.setObjectName(u"sift_gb_layout")
        self.sift_gb_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea(self.sift_gb)
        self.scroll_area.setObjectName(u"scroll_area")
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scrollAreaWidgetContents = QWidget()
        self.scrollAreaWidgetContents.setObjectName(u"scrollAreaWidgetContents")
        self.scrollAreaWidgetContents.setGeometry(QRect(0, 0, 559, 290))
        self.scroll_layout = QVBoxLayout(self.scrollAreaWidgetContents)
        self.scroll_layout.setSpacing(2)
        self.scroll_layout.setObjectName(u"scroll_layout")
        self.scroll_layout.setContentsMargins(0, 0, 0, 0)
        self.nav_widget = QWidget(self.scrollAreaWidgetContents)
        self.nav_widget.setObjectName(u"nav_widget")
        self.nav_widget.setMinimumSize(QSize(0, 35))
        self.nav_widget.setMaximumSize(QSize(16777215, 35))
        self.nav_layout = QHBoxLayout(self.nav_widget)
        self.nav_layout.setObjectName(u"nav_layout")
        self.nav_layout.setContentsMargins(2, 2, 2, 2)
        self.nav_index_l = QLabel(self.nav_widget)
        self.nav_index_l.setObjectName(u"nav_index_l")
        self.nav_index_l.setFont(font1)

        self.nav_layout.addWidget(self.nav_index_l)

        self.id_cbb = QComboBox(self.nav_widget)
        self.id_cbb.setObjectName(u"id_cbb")
        self.id_cbb.setFont(font1)
        self.id_cbb.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.id_cbb.setEditable(True)

        self.nav_layout.addWidget(self.id_cbb)

        self.nav_slash_l = QLabel(self.nav_widget)
        self.nav_slash_l.setObjectName(u"nav_slash_l")
        self.nav_slash_l.setFont(font1)

        self.nav_layout.addWidget(self.nav_slash_l)

        self.total_count_l = QLabel(self.nav_widget)
        self.total_count_l.setObjectName(u"total_count_l")
        self.total_count_l.setFont(font1)

        self.nav_layout.addWidget(self.total_count_l)

        self.reset_pb = QPushButton(self.nav_widget)
        self.reset_pb.setObjectName(u"reset_pb")

        self.nav_layout.addWidget(self.reset_pb)

        self.refresh_pb = QPushButton(self.nav_widget)
        self.refresh_pb.setObjectName(u"refresh_pb")
        self.refresh_pb.setMinimumSize(QSize(30, 30))
        self.refresh_pb.setMaximumSize(QSize(30, 30))

        self.nav_layout.addWidget(self.refresh_pb)


        self.scroll_layout.addWidget(self.nav_widget)

        self.filter_widget = QWidget(self.scrollAreaWidgetContents)
        self.filter_widget.setObjectName(u"filter_widget")
        self.filter_grid = QGridLayout(self.filter_widget)
        self.filter_grid.setSpacing(4)
        self.filter_grid.setObjectName(u"filter_grid")
        self.filter_grid.setContentsMargins(2, 2, 2, 2)
        self.filter_time_l = QLabel(self.filter_widget)
        self.filter_time_l.setObjectName(u"filter_time_l")
        self.filter_time_l.setFont(font1)

        self.filter_grid.addWidget(self.filter_time_l, 0, 0, 1, 1)

        self.date_row = QHBoxLayout()
        self.date_row.setSpacing(2)
        self.date_row.setObjectName(u"date_row")
        self.date_start_de = QDateEdit(self.filter_widget)
        self.date_start_de.setObjectName(u"date_start_de")
        self.date_start_de.setFont(font1)
        self.date_start_de.setMinimumDate(QDate(2000, 1, 1))
        self.date_start_de.setCalendarPopup(True)

        self.date_row.addWidget(self.date_start_de)

        self.date_to_l = QLabel(self.filter_widget)
        self.date_to_l.setObjectName(u"date_to_l")
        self.date_to_l.setFont(font1)

        self.date_row.addWidget(self.date_to_l)

        self.date_end_de = QDateEdit(self.filter_widget)
        self.date_end_de.setObjectName(u"date_end_de")
        self.date_end_de.setFont(font1)
        self.date_end_de.setMaximumDate(QDate(2099, 12, 31))
        self.date_end_de.setMinimumDate(QDate(2000, 1, 1))
        self.date_end_de.setCalendarPopup(True)
        self.date_end_de.setDate(QDate(2099, 12, 31))

        self.date_row.addWidget(self.date_end_de)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.date_row.addItem(self.horizontalSpacer)


        self.filter_grid.addLayout(self.date_row, 0, 1, 1, 1)

        self.filter_dataset_l = QLabel(self.filter_widget)
        self.filter_dataset_l.setObjectName(u"filter_dataset_l")
        self.filter_dataset_l.setFont(font1)

        self.filter_grid.addWidget(self.filter_dataset_l, 1, 0, 1, 1)

        self.dataset_cbb = QComboBox(self.filter_widget)
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.setObjectName(u"dataset_cbb")
        self.dataset_cbb.setFont(font1)

        self.filter_grid.addWidget(self.dataset_cbb, 1, 1, 1, 1)

        self.filter_class_l = QLabel(self.filter_widget)
        self.filter_class_l.setObjectName(u"filter_class_l")
        self.filter_class_l.setFont(font1)

        self.filter_grid.addWidget(self.filter_class_l, 2, 0, 1, 1)

        self.class_row = QHBoxLayout()
        self.class_row.setSpacing(2)
        self.class_row.setObjectName(u"class_row")
        self.class_cbb = QComboBox(self.filter_widget)
        self.class_cbb.addItem("")
        self.class_cbb.setObjectName(u"class_cbb")
        self.class_cbb.setFont(font1)

        self.class_row.addWidget(self.class_cbb)

        self.class_ops_pb = QPushButton(self.filter_widget)
        self.class_ops_pb.setObjectName(u"class_ops_pb")
        self.class_ops_pb.setMinimumSize(QSize(30, 0))
        self.class_ops_pb.setMaximumSize(QSize(30, 16777215))
        self.class_ops_pb.setFont(font1)

        self.class_row.addWidget(self.class_ops_pb)


        self.filter_grid.addLayout(self.class_row, 2, 1, 1, 1)

        self.filter_confusion_l = QLabel(self.filter_widget)
        self.filter_confusion_l.setObjectName(u"filter_confusion_l")
        self.filter_confusion_l.setFont(font1)

        self.filter_grid.addWidget(self.filter_confusion_l, 3, 0, 1, 1)

        self.confusion_cbb = QComboBox(self.filter_widget)
        self.confusion_cbb.addItem("")
        self.confusion_cbb.setObjectName(u"confusion_cbb")
        self.confusion_cbb.setFont(font1)

        self.filter_grid.addWidget(self.confusion_cbb, 3, 1, 1, 1)

        self.filter_tags_l = QLabel(self.filter_widget)
        self.filter_tags_l.setObjectName(u"filter_tags_l")
        self.filter_tags_l.setFont(font1)

        self.filter_grid.addWidget(self.filter_tags_l, 4, 0, 1, 1)

        self.tags_cbb = QComboBox(self.filter_widget)
        self.tags_cbb.setObjectName(u"tags_cbb")
        self.tags_cbb.setFont(font1)
        self.tags_cbb.setEditable(True)

        self.filter_grid.addWidget(self.tags_cbb, 4, 1, 1, 1)

        self.filter_search_l = QLabel(self.filter_widget)
        self.filter_search_l.setObjectName(u"filter_search_l")
        self.filter_search_l.setFont(font1)

        self.filter_grid.addWidget(self.filter_search_l, 5, 0, 1, 1)

        self.search_le = QLineEdit(self.filter_widget)
        self.search_le.setObjectName(u"search_le")
        self.search_le.setFont(font1)

        self.filter_grid.addWidget(self.search_le, 5, 1, 1, 1)


        self.scroll_layout.addWidget(self.filter_widget)

        self.batch_widget = QWidget(self.scrollAreaWidgetContents)
        self.batch_widget.setObjectName(u"batch_widget")
        self.batch_layout = QHBoxLayout(self.batch_widget)
        self.batch_layout.setSpacing(5)
        self.batch_layout.setObjectName(u"batch_layout")
        self.batch_layout.setContentsMargins(2, 2, 2, 2)
        self.select_all_pb = QPushButton(self.batch_widget)
        self.select_all_pb.setObjectName(u"select_all_pb")
        self.select_all_pb.setMaximumSize(QSize(50, 16777215))
        self.select_all_pb.setFont(font1)

        self.batch_layout.addWidget(self.select_all_pb)

        self.ops_cbb = QComboBox(self.batch_widget)
        self.ops_cbb.addItem("")
        self.ops_cbb.addItem("")
        self.ops_cbb.addItem("")
        self.ops_cbb.addItem("")
        self.ops_cbb.addItem("")
        self.ops_cbb.setObjectName(u"ops_cbb")
        self.ops_cbb.setFont(font1)

        self.batch_layout.addWidget(self.ops_cbb)

        self.batch_ops_pb = QPushButton(self.batch_widget)
        self.batch_ops_pb.setObjectName(u"batch_ops_pb")
        self.batch_ops_pb.setFont(font1)

        self.batch_layout.addWidget(self.batch_ops_pb)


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
        self.status_l.setText(QCoreApplication.translate("Dataset", u"\u5c31\u7eea", None))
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
        self.date_end_de.setDisplayFormat(QCoreApplication.translate("Dataset", u"yyyy-M-d", None))
        self.filter_dataset_l.setText(QCoreApplication.translate("Dataset", u"\u6570\u636e\u96c6\uff1a", None))
        self.dataset_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"\u603b\u6837\u672c\u96c6", None))
        self.dataset_cbb.setItemText(1, QCoreApplication.translate("Dataset", u"\u8bad\u7ec3\u96c6", None))
        self.dataset_cbb.setItemText(2, QCoreApplication.translate("Dataset", u"\u9a8c\u8bc1\u96c6", None))
        self.dataset_cbb.setItemText(3, QCoreApplication.translate("Dataset", u"\u672a\u6807\u6ce8\u96c6", None))

        self.filter_class_l.setText(QCoreApplication.translate("Dataset", u"\u79cd\u7c7b\uff1a", None))
        self.class_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.class_ops_pb.setText(QCoreApplication.translate("Dataset", u"\u2630", None))
        self.filter_confusion_l.setText(QCoreApplication.translate("Dataset", u"\u6df7\u6dc6\u77e9\u9635\uff1a", None))
        self.confusion_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.filter_tags_l.setText(QCoreApplication.translate("Dataset", u"\u6807\u7b7e\uff1a", None))
        self.filter_search_l.setText(QCoreApplication.translate("Dataset", u"\u641c\u7d22\uff1a", None))
        self.select_all_pb.setText(QCoreApplication.translate("Dataset", u"\u5168\u9009", None))
        self.ops_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"\u5220\u9664", None))
        self.ops_cbb.setItemText(1, QCoreApplication.translate("Dataset", u"\u8f6c\u8bad\u7ec3\u96c6", None))
        self.ops_cbb.setItemText(2, QCoreApplication.translate("Dataset", u"\u8f6c\u9a8c\u8bc1\u96c6", None))
        self.ops_cbb.setItemText(3, QCoreApplication.translate("Dataset", u"\u8f6c\u672a\u6807\u6ce8\u96c6", None))
        self.ops_cbb.setItemText(4, QCoreApplication.translate("Dataset", u"\u8bbe\u7f6e\u6807\u7b7e", None))

        self.batch_ops_pb.setText(QCoreApplication.translate("Dataset", u"\u6279\u91cf\u6267\u884c", None))
    # retranslateUi

