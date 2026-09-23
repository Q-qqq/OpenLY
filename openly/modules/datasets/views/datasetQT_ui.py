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
    QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QListView, QPushButton, QSizePolicy, QSpacerItem,
    QVBoxLayout, QWidget)

class Ui_Dataset(object):
    def setupUi(self, Dataset):
        if not Dataset.objectName():
            Dataset.setObjectName(u"Dataset")
        Dataset.resize(1054, 236)
        self.root_layout = QVBoxLayout(Dataset)
        self.root_layout.setSpacing(0)
        self.root_layout.setObjectName(u"root_layout")
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.filter_bar_f = QFrame(Dataset)
        self.filter_bar_f.setObjectName(u"filter_bar_f")
        self.filter_bar_f.setMinimumSize(QSize(0, 32))
        self.filter_bar_f.setMaximumSize(QSize(16777215, 32))
        self.filter_bar_f.setFrameShape(QFrame.Shape.NoFrame)
        self.filter_bar_layout = QHBoxLayout(self.filter_bar_f)
        self.filter_bar_layout.setSpacing(4)
        self.filter_bar_layout.setObjectName(u"filter_bar_layout")
        self.filter_bar_layout.setContentsMargins(4, 2, 4, 2)
        self.nav_index_l = QLabel(self.filter_bar_f)
        self.nav_index_l.setObjectName(u"nav_index_l")
        font = QFont()
        font.setFamilies([u"Microsoft YaHei UI"])
        font.setPointSize(9)
        self.nav_index_l.setFont(font)

        self.filter_bar_layout.addWidget(self.nav_index_l)

        self.Current_index_le = QLineEdit(self.filter_bar_f)
        self.Current_index_le.setObjectName(u"Current_index_le")
        self.Current_index_le.setMinimumSize(QSize(40, 0))
        self.Current_index_le.setMaximumSize(QSize(60, 16777215))
        self.Current_index_le.setFont(font)

        self.filter_bar_layout.addWidget(self.Current_index_le)

        self.nav_slash_l = QLabel(self.filter_bar_f)
        self.nav_slash_l.setObjectName(u"nav_slash_l")
        self.nav_slash_l.setFont(font)

        self.filter_bar_layout.addWidget(self.nav_slash_l)

        self.total_count_l = QLabel(self.filter_bar_f)
        self.total_count_l.setObjectName(u"total_count_l")
        self.total_count_l.setFont(font)

        self.filter_bar_layout.addWidget(self.total_count_l)

        self.tp_total_l = QLabel(self.filter_bar_f)
        self.tp_total_l.setObjectName(u"tp_total_l")
        self.tp_total_l.setFont(font)

        self.filter_bar_layout.addWidget(self.tp_total_l)

        self.fp_total_l = QLabel(self.filter_bar_f)
        self.fp_total_l.setObjectName(u"fp_total_l")
        self.fp_total_l.setFont(font)

        self.filter_bar_layout.addWidget(self.fp_total_l)

        self.fn_total_l = QLabel(self.filter_bar_f)
        self.fn_total_l.setObjectName(u"fn_total_l")
        self.fn_total_l.setFont(font)

        self.filter_bar_layout.addWidget(self.fn_total_l)

        self.filter_bar_spacer = QSpacerItem(10, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.filter_bar_layout.addItem(self.filter_bar_spacer)

        self.search_le = QLineEdit(self.filter_bar_f)
        self.search_le.setObjectName(u"search_le")
        self.search_le.setMinimumSize(QSize(130, 0))
        self.search_le.setFont(font)

        self.filter_bar_layout.addWidget(self.search_le)

        self.dataset_cbb = QComboBox(self.filter_bar_f)
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.addItem("")
        self.dataset_cbb.setObjectName(u"dataset_cbb")
        self.dataset_cbb.setMinimumSize(QSize(90, 0))
        self.dataset_cbb.setFont(font)

        self.filter_bar_layout.addWidget(self.dataset_cbb)

        self.filter_annotated_l = QLabel(self.filter_bar_f)
        self.filter_annotated_l.setObjectName(u"filter_annotated_l")
        self.filter_annotated_l.setFont(font)
        self.filter_annotated_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.filter_bar_layout.addWidget(self.filter_annotated_l)

        self.annotated_cbb = QComboBox(self.filter_bar_f)
        self.annotated_cbb.addItem("")
        self.annotated_cbb.addItem("")
        self.annotated_cbb.addItem("")
        self.annotated_cbb.setObjectName(u"annotated_cbb")
        self.annotated_cbb.setMinimumSize(QSize(90, 0))
        self.annotated_cbb.setFont(font)

        self.filter_bar_layout.addWidget(self.annotated_cbb)

        self.refresh_pb = QPushButton(self.filter_bar_f)
        self.refresh_pb.setObjectName(u"refresh_pb")
        self.refresh_pb.setMinimumSize(QSize(28, 28))
        self.refresh_pb.setMaximumSize(QSize(28, 28))
        self.refresh_pb.setFont(font)

        self.filter_bar_layout.addWidget(self.refresh_pb)

        self.toggle_filter_pb = QPushButton(self.filter_bar_f)
        self.toggle_filter_pb.setObjectName(u"toggle_filter_pb")
        self.toggle_filter_pb.setMinimumSize(QSize(28, 28))
        self.toggle_filter_pb.setMaximumSize(QSize(28, 28))
        self.toggle_filter_pb.setFont(font)
        self.toggle_filter_pb.setCheckable(True)
        self.toggle_filter_pb.setChecked(False)

        self.filter_bar_layout.addWidget(self.toggle_filter_pb)


        self.root_layout.addWidget(self.filter_bar_f)

        self.filter_body_f = QFrame(Dataset)
        self.filter_body_f.setObjectName(u"filter_body_f")
        self.filter_body_f.setFrameShape(QFrame.Shape.NoFrame)
        self.filter_body_f.setVisible(False)
        self.filter_body_layout = QGridLayout(self.filter_body_f)
        self.filter_body_layout.setSpacing(6)
        self.filter_body_layout.setObjectName(u"filter_body_layout")
        self.filter_body_layout.setContentsMargins(8, 6, 8, 6)
        self.filter_time_l = QLabel(self.filter_body_f)
        self.filter_time_l.setObjectName(u"filter_time_l")
        self.filter_time_l.setMinimumSize(QSize(72, 0))
        self.filter_time_l.setMaximumSize(QSize(72, 16777215))
        self.filter_time_l.setFont(font)
        self.filter_time_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.filter_body_layout.addWidget(self.filter_time_l, 0, 0, 1, 1)

        self.date_row = QHBoxLayout()
        self.date_row.setSpacing(6)
        self.date_row.setObjectName(u"date_row")
        self.date_row.setContentsMargins(0, 0, 0, 0)
        self.date_start_de = QDateEdit(self.filter_body_f)
        self.date_start_de.setObjectName(u"date_start_de")
        self.date_start_de.setMinimumSize(QSize(128, 0))
        self.date_start_de.setMaximumSize(QSize(168, 16777215))
        self.date_start_de.setFont(font)
        self.date_start_de.setMinimumDate(QDate(2000, 1, 1))
        self.date_start_de.setCalendarPopup(True)

        self.date_row.addWidget(self.date_start_de)

        self.date_to_l = QLabel(self.filter_body_f)
        self.date_to_l.setObjectName(u"date_to_l")
        self.date_to_l.setFont(font)
        self.date_to_l.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.date_row.addWidget(self.date_to_l)

        self.date_end_de = QDateEdit(self.filter_body_f)
        self.date_end_de.setObjectName(u"date_end_de")
        self.date_end_de.setMinimumSize(QSize(128, 0))
        self.date_end_de.setMaximumSize(QSize(168, 16777215))
        self.date_end_de.setFont(font)
        self.date_end_de.setMaximumDate(QDate(2099, 12, 31))
        self.date_end_de.setMinimumDate(QDate(2000, 1, 1))
        self.date_end_de.setCalendarPopup(True)

        self.date_row.addWidget(self.date_end_de)

        self.date_row_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.date_row.addItem(self.date_row_spacer)


        self.filter_body_layout.addLayout(self.date_row, 0, 1, 1, 3)

        self.filter_class_l = QLabel(self.filter_body_f)
        self.filter_class_l.setObjectName(u"filter_class_l")
        self.filter_class_l.setMinimumSize(QSize(72, 0))
        self.filter_class_l.setMaximumSize(QSize(72, 16777215))
        self.filter_class_l.setFont(font)
        self.filter_class_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.filter_body_layout.addWidget(self.filter_class_l, 1, 0, 1, 1)

        self.class_cbb = QComboBox(self.filter_body_f)
        self.class_cbb.addItem("")
        self.class_cbb.setObjectName(u"class_cbb")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.class_cbb.sizePolicy().hasHeightForWidth())
        self.class_cbb.setSizePolicy(sizePolicy)
        self.class_cbb.setFont(font)

        self.filter_body_layout.addWidget(self.class_cbb, 1, 1, 1, 1)

        self.filter_pred_cls_l = QLabel(self.filter_body_f)
        self.filter_pred_cls_l.setObjectName(u"filter_pred_cls_l")
        self.filter_pred_cls_l.setMinimumSize(QSize(72, 0))
        self.filter_pred_cls_l.setMaximumSize(QSize(72, 16777215))
        self.filter_pred_cls_l.setFont(font)
        self.filter_pred_cls_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.filter_body_layout.addWidget(self.filter_pred_cls_l, 1, 2, 1, 1)

        self.pred_cls_cbb = QComboBox(self.filter_body_f)
        self.pred_cls_cbb.addItem("")
        self.pred_cls_cbb.setObjectName(u"pred_cls_cbb")
        sizePolicy.setHeightForWidth(self.pred_cls_cbb.sizePolicy().hasHeightForWidth())
        self.pred_cls_cbb.setSizePolicy(sizePolicy)
        self.pred_cls_cbb.setFont(font)

        self.filter_body_layout.addWidget(self.pred_cls_cbb, 1, 3, 1, 1)

        self.filter_metric_l = QLabel(self.filter_body_f)
        self.filter_metric_l.setObjectName(u"filter_metric_l")
        self.filter_metric_l.setMinimumSize(QSize(72, 0))
        self.filter_metric_l.setMaximumSize(QSize(72, 16777215))
        self.filter_metric_l.setFont(font)
        self.filter_metric_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.filter_body_layout.addWidget(self.filter_metric_l, 2, 0, 1, 1)

        self.metric_cbb = QComboBox(self.filter_body_f)
        self.metric_cbb.addItem("")
        self.metric_cbb.setObjectName(u"metric_cbb")
        sizePolicy.setHeightForWidth(self.metric_cbb.sizePolicy().hasHeightForWidth())
        self.metric_cbb.setSizePolicy(sizePolicy)
        self.metric_cbb.setFont(font)

        self.filter_body_layout.addWidget(self.metric_cbb, 2, 1, 1, 1)

        self.filter_tags_l = QLabel(self.filter_body_f)
        self.filter_tags_l.setObjectName(u"filter_tags_l")
        self.filter_tags_l.setMinimumSize(QSize(72, 0))
        self.filter_tags_l.setMaximumSize(QSize(72, 16777215))
        self.filter_tags_l.setFont(font)
        self.filter_tags_l.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.filter_body_layout.addWidget(self.filter_tags_l, 2, 2, 1, 1)

        self.tags_cbb = QComboBox(self.filter_body_f)
        self.tags_cbb.setObjectName(u"tags_cbb")
        sizePolicy.setHeightForWidth(self.tags_cbb.sizePolicy().hasHeightForWidth())
        self.tags_cbb.setSizePolicy(sizePolicy)
        self.tags_cbb.setFont(font)
        self.tags_cbb.setEditable(True)

        self.filter_body_layout.addWidget(self.tags_cbb, 2, 3, 1, 1)

        self.batch_layout = QHBoxLayout()
        self.batch_layout.setSpacing(6)
        self.batch_layout.setObjectName(u"batch_layout")
        self.batch_layout.setContentsMargins(0, 0, 0, 0)
        self.batch_label = QLabel(self.filter_body_f)
        self.batch_label.setObjectName(u"batch_label")
        self.batch_label.setMinimumSize(QSize(72, 0))
        self.batch_label.setMaximumSize(QSize(72, 16777215))
        self.batch_label.setFont(font)
        self.batch_label.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)

        self.batch_layout.addWidget(self.batch_label)

        self.del_all_pb = QPushButton(self.filter_body_f)
        self.del_all_pb.setObjectName(u"del_all_pb")
        self.del_all_pb.setMinimumSize(QSize(64, 28))
        self.del_all_pb.setMaximumSize(QSize(64, 28))
        self.del_all_pb.setFont(font)

        self.batch_layout.addWidget(self.del_all_pb)

        self.to_train_all_pb = QPushButton(self.filter_body_f)
        self.to_train_all_pb.setObjectName(u"to_train_all_pb")
        self.to_train_all_pb.setMinimumSize(QSize(88, 28))
        self.to_train_all_pb.setMaximumSize(QSize(88, 28))
        self.to_train_all_pb.setFont(font)

        self.batch_layout.addWidget(self.to_train_all_pb)

        self.to_val_all_pb = QPushButton(self.filter_body_f)
        self.to_val_all_pb.setObjectName(u"to_val_all_pb")
        self.to_val_all_pb.setMinimumSize(QSize(88, 28))
        self.to_val_all_pb.setMaximumSize(QSize(88, 28))
        self.to_val_all_pb.setFont(font)

        self.batch_layout.addWidget(self.to_val_all_pb)

        self.to_not_train_all_pb = QPushButton(self.filter_body_f)
        self.to_not_train_all_pb.setObjectName(u"to_not_train_all_pb")
        self.to_not_train_all_pb.setMinimumSize(QSize(104, 28))
        self.to_not_train_all_pb.setMaximumSize(QSize(104, 28))
        self.to_not_train_all_pb.setFont(font)

        self.batch_layout.addWidget(self.to_not_train_all_pb)

        self.batch_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.batch_layout.addItem(self.batch_spacer)

        self.reset_pb = QPushButton(self.filter_body_f)
        self.reset_pb.setObjectName(u"reset_pb")
        self.reset_pb.setMinimumSize(QSize(64, 28))
        self.reset_pb.setMaximumSize(QSize(64, 28))
        self.reset_pb.setFont(font)

        self.batch_layout.addWidget(self.reset_pb)


        self.filter_body_layout.addLayout(self.batch_layout, 3, 0, 1, 4)

        self.filter_body_layout.setColumnStretch(1, 1)
        self.filter_body_layout.setColumnStretch(3, 1)

        self.root_layout.addWidget(self.filter_body_f)

        self.images_lv = QListView(Dataset)
        self.images_lv.setObjectName(u"images_lv")
        self.images_lv.setMinimumSize(QSize(0, 150))
        sizePolicy1 = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        sizePolicy1.setHorizontalStretch(0)
        sizePolicy1.setVerticalStretch(1)
        sizePolicy1.setHeightForWidth(self.images_lv.sizePolicy().hasHeightForWidth())
        self.images_lv.setSizePolicy(sizePolicy1)

        self.root_layout.addWidget(self.images_lv)


        self.retranslateUi(Dataset)

        QMetaObject.connectSlotsByName(Dataset)
    # setupUi

    def retranslateUi(self, Dataset):
        Dataset.setWindowTitle(QCoreApplication.translate("Dataset", u"\u6570\u636e\u96c6\u7b5b\u9009", None))
        self.nav_index_l.setText(QCoreApplication.translate("Dataset", u"\u5e8f\u53f7\uff1a", None))
        self.nav_slash_l.setText(QCoreApplication.translate("Dataset", u"/", None))
        self.total_count_l.setText(QCoreApplication.translate("Dataset", u"0", None))
        self.tp_total_l.setText(QCoreApplication.translate("Dataset", u"TP:0", None))
        self.fp_total_l.setText(QCoreApplication.translate("Dataset", u"FP:0", None))
        self.fn_total_l.setText(QCoreApplication.translate("Dataset", u"FN:0", None))
        self.search_le.setPlaceholderText(QCoreApplication.translate("Dataset", u"\u641c\u7d22\u6587\u4ef6\u540d...", None))
        self.dataset_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"\u603b\u6837\u672c\u96c6", None))
        self.dataset_cbb.setItemText(1, QCoreApplication.translate("Dataset", u"\u8bad\u7ec3\u96c6", None))
        self.dataset_cbb.setItemText(2, QCoreApplication.translate("Dataset", u"\u9a8c\u8bc1\u96c6", None))
        self.dataset_cbb.setItemText(3, QCoreApplication.translate("Dataset", u"\u975e\u8bad\u7ec3\u96c6", None))

        self.filter_annotated_l.setText(QCoreApplication.translate("Dataset", u"\u6807\u6ce8\uff1a", None))
        self.annotated_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))
        self.annotated_cbb.setItemText(1, QCoreApplication.translate("Dataset", u"\u5df2\u6807\u6ce8", None))
        self.annotated_cbb.setItemText(2, QCoreApplication.translate("Dataset", u"\u672a\u6807\u6ce8", None))

#if QT_CONFIG(tooltip)
        self.annotated_cbb.setToolTip(QCoreApplication.translate("Dataset", u"\u6709\u79cd\u7c7b\u4e3a\u5df2\u6807\u6ce8\uff0c\u65e0\u79cd\u7c7b\u4e3a\u672a\u6807\u6ce8", None))
#endif // QT_CONFIG(tooltip)
#if QT_CONFIG(tooltip)
        self.refresh_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u5237\u65b0\u56fe\u50cf\u5217\u8868", None))
#endif // QT_CONFIG(tooltip)
        self.refresh_pb.setText(QCoreApplication.translate("Dataset", u"\u21ba", None))
#if QT_CONFIG(tooltip)
        self.toggle_filter_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u7b5b\u9009", None))
#endif // QT_CONFIG(tooltip)
        self.toggle_filter_pb.setText(QCoreApplication.translate("Dataset", u"\u25b8", None))
        self.filter_time_l.setText(QCoreApplication.translate("Dataset", u"\u65f6\u95f4\uff1a", None))
        self.date_start_de.setSpecialValueText(QCoreApplication.translate("Dataset", u"\u8d77\u59cb\u65e5\u671f", None))
        self.date_start_de.setDisplayFormat(QCoreApplication.translate("Dataset", u"yyyy-M-d", None))
        self.date_to_l.setText(QCoreApplication.translate("Dataset", u"\u2014", None))
        self.date_end_de.setSpecialValueText(QCoreApplication.translate("Dataset", u"\u7ed3\u675f\u65e5\u671f", None))
        self.date_end_de.setDisplayFormat(QCoreApplication.translate("Dataset", u"yyyy-M-d", None))
        self.filter_class_l.setText(QCoreApplication.translate("Dataset", u"\u79cd\u7c7b\uff1a", None))
        self.class_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.filter_pred_cls_l.setText(QCoreApplication.translate("Dataset", u"\u9884\u6d4b\u7c7b\u522b\uff1a", None))
        self.pred_cls_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.filter_metric_l.setText(QCoreApplication.translate("Dataset", u"TP/FP/FN\uff1a", None))
        self.metric_cbb.setItemText(0, QCoreApplication.translate("Dataset", u"all", None))

        self.filter_tags_l.setText(QCoreApplication.translate("Dataset", u"\u6807\u7b7e\uff1a", None))
        self.batch_label.setText(QCoreApplication.translate("Dataset", u"ALL:", None))
#if QT_CONFIG(tooltip)
        self.del_all_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u5220\u9664\u5f53\u524d\u7b5b\u9009\u7684\u5168\u90e8\u56fe\u50cf", None))
#endif // QT_CONFIG(tooltip)
        self.del_all_pb.setText(QCoreApplication.translate("Dataset", u"\u5220\u9664", None))
#if QT_CONFIG(tooltip)
        self.to_train_all_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u5c06\u5f53\u524d\u7b5b\u9009\u7684\u5168\u90e8\u56fe\u50cf\u8f6c\u4e3a\u8bad\u7ec3\u96c6", None))
#endif // QT_CONFIG(tooltip)
        self.to_train_all_pb.setText(QCoreApplication.translate("Dataset", u"\u8f6c\u8bad\u7ec3\u96c6", None))
#if QT_CONFIG(tooltip)
        self.to_val_all_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u5c06\u5f53\u524d\u7b5b\u9009\u7684\u5168\u90e8\u56fe\u50cf\u8f6c\u4e3a\u9a8c\u8bc1\u96c6", None))
#endif // QT_CONFIG(tooltip)
        self.to_val_all_pb.setText(QCoreApplication.translate("Dataset", u"\u8f6c\u9a8c\u8bc1\u96c6", None))
#if QT_CONFIG(tooltip)
        self.to_not_train_all_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u5c06\u5f53\u524d\u7b5b\u9009\u7684\u5168\u90e8\u56fe\u50cf\u8f6c\u4e3a\u975e\u8bad\u7ec3\u96c6", None))
#endif // QT_CONFIG(tooltip)
        self.to_not_train_all_pb.setText(QCoreApplication.translate("Dataset", u"\u8f6c\u975e\u8bad\u7ec3\u96c6", None))
#if QT_CONFIG(tooltip)
        self.reset_pb.setToolTip(QCoreApplication.translate("Dataset", u"\u91cd\u7f6e\u6240\u6709\u7b5b\u9009\u6761\u4ef6", None))
#endif // QT_CONFIG(tooltip)
        self.reset_pb.setText(QCoreApplication.translate("Dataset", u"\u91cd\u7f6e", None))
    # retranslateUi

