# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'annotation_panelQT.ui'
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
from PySide6.QtWidgets import (QApplication, QFrame, QGridLayout, QHBoxLayout,
    QPushButton, QRadioButton, QSizePolicy, QSpacerItem,
    QVBoxLayout, QWidget)

class Ui_AnnotationPanel(object):
    def setupUi(self, AnnotationPanel):
        if not AnnotationPanel.objectName():
            AnnotationPanel.setObjectName(u"AnnotationPanel")
        AnnotationPanel.resize(800, 600)
        self.panel_root_layout = QVBoxLayout(AnnotationPanel)
        self.panel_root_layout.setSpacing(0)
        self.panel_root_layout.setObjectName(u"panel_root_layout")
        self.panel_root_layout.setContentsMargins(0, 0, 0, 0)
        self.annotation_toolbar = QWidget(AnnotationPanel)
        self.annotation_toolbar.setObjectName(u"annotation_toolbar")
        self.annotation_toolbar.setMinimumSize(QSize(0, 36))
        self.annotation_toolbar.setMaximumSize(QSize(16777215, 36))
        self.toolbar_layout = QHBoxLayout(self.annotation_toolbar)
        self.toolbar_layout.setSpacing(4)
        self.toolbar_layout.setObjectName(u"toolbar_layout")
        self.toolbar_layout.setContentsMargins(6, 2, 6, 2)
        self.Tool_pencil_pb = QPushButton(self.annotation_toolbar)
        self.Tool_pencil_pb.setObjectName(u"Tool_pencil_pb")
        self.Tool_pencil_pb.setMaximumSize(QSize(64, 28))
        self.Tool_pencil_pb.setMinimumSize(QSize(64, 28))
        font = QFont()
        font.setFamilies([u"Arial"])
        font.setPointSize(9)
        self.Tool_pencil_pb.setFont(font)
        self.Tool_pencil_pb.setCheckable(True)

        self.toolbar_layout.addWidget(self.Tool_pencil_pb)

        self.Tool_pen_pb = QPushButton(self.annotation_toolbar)
        self.Tool_pen_pb.setObjectName(u"Tool_pen_pb")
        self.Tool_pen_pb.setMaximumSize(QSize(64, 28))
        self.Tool_pen_pb.setMinimumSize(QSize(64, 28))
        self.Tool_pen_pb.setFont(font)
        self.Tool_pen_pb.setCheckable(True)

        self.toolbar_layout.addWidget(self.Tool_pen_pb)

        self.toolbar_separator_1 = QFrame(self.annotation_toolbar)
        self.toolbar_separator_1.setObjectName(u"toolbar_separator_1")
        self.toolbar_separator_1.setMinimumSize(QSize(2, 0))
        self.toolbar_separator_1.setMaximumSize(QSize(2, 16777215))
        self.toolbar_separator_1.setFrameShape(QFrame.Shape.VLine)
        self.toolbar_separator_1.setFrameShadow(QFrame.Shadow.Sunken)

        self.toolbar_layout.addWidget(self.toolbar_separator_1)

        self.Tool_fast_select_pb = QPushButton(self.annotation_toolbar)
        self.Tool_fast_select_pb.setObjectName(u"Tool_fast_select_pb")
        self.Tool_fast_select_pb.setMaximumSize(QSize(88, 28))
        self.Tool_fast_select_pb.setMinimumSize(QSize(88, 28))
        self.Tool_fast_select_pb.setFont(font)

        self.toolbar_layout.addWidget(self.Tool_fast_select_pb)

        self.Tool_levels_augment_pb = QPushButton(self.annotation_toolbar)
        self.Tool_levels_augment_pb.setObjectName(u"Tool_levels_augment_pb")
        self.Tool_levels_augment_pb.setMaximumSize(QSize(64, 28))
        self.Tool_levels_augment_pb.setMinimumSize(QSize(64, 28))
        self.Tool_levels_augment_pb.setFont(font)

        self.toolbar_layout.addWidget(self.Tool_levels_augment_pb)

        self.toolbar_separator_2 = QFrame(self.annotation_toolbar)
        self.toolbar_separator_2.setObjectName(u"toolbar_separator_2")
        self.toolbar_separator_2.setMinimumSize(QSize(2, 0))
        self.toolbar_separator_2.setMaximumSize(QSize(2, 16777215))
        self.toolbar_separator_2.setFrameShape(QFrame.Shape.VLine)
        self.toolbar_separator_2.setFrameShadow(QFrame.Shadow.Sunken)

        self.toolbar_layout.addWidget(self.toolbar_separator_2)

        self.Tool_show_pred_pb = QPushButton(self.annotation_toolbar)
        self.Tool_show_pred_pb.setObjectName(u"Tool_show_pred_pb")
        self.Tool_show_pred_pb.setMinimumSize(QSize(32, 28))
        self.Tool_show_pred_pb.setMaximumSize(QSize(32, 28))
        self.Tool_show_pred_pb.setFont(font)
        self.Tool_show_pred_pb.setCheckable(True)

        self.toolbar_layout.addWidget(self.Tool_show_pred_pb)

        self.Tool_show_true_pb = QPushButton(self.annotation_toolbar)
        self.Tool_show_true_pb.setObjectName(u"Tool_show_true_pb")
        self.Tool_show_true_pb.setMinimumSize(QSize(32, 28))
        self.Tool_show_true_pb.setMaximumSize(QSize(32, 28))
        self.Tool_show_true_pb.setFont(font)
        self.Tool_show_true_pb.setCheckable(True)
        self.Tool_show_true_pb.setChecked(True)

        self.toolbar_layout.addWidget(self.Tool_show_true_pb)

        self.Tool_pred_to_true_pb = QPushButton(self.annotation_toolbar)
        self.Tool_pred_to_true_pb.setObjectName(u"Tool_pred_to_true_pb")
        self.Tool_pred_to_true_pb.setMaximumSize(QSize(56, 28))
        self.Tool_pred_to_true_pb.setMinimumSize(QSize(56, 28))
        self.Tool_pred_to_true_pb.setFont(font)

        self.toolbar_layout.addWidget(self.Tool_pred_to_true_pb)

        self.toolbar_spacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.toolbar_layout.addItem(self.toolbar_spacer)

        self.Mode_disable_rb = QRadioButton(self.annotation_toolbar)
        self.Mode_disable_rb.setObjectName(u"Mode_disable_rb")
        self.Mode_disable_rb.setFont(font)
        self.Mode_disable_rb.setChecked(True)

        self.toolbar_layout.addWidget(self.Mode_disable_rb)

        self.Mode_edit_rb = QRadioButton(self.annotation_toolbar)
        self.Mode_edit_rb.setObjectName(u"Mode_edit_rb")
        self.Mode_edit_rb.setFont(font)

        self.toolbar_layout.addWidget(self.Mode_edit_rb)

        self.Mode_create_rb = QRadioButton(self.annotation_toolbar)
        self.Mode_create_rb.setObjectName(u"Mode_create_rb")
        self.Mode_create_rb.setFont(font)

        self.toolbar_layout.addWidget(self.Mode_create_rb)


        self.panel_root_layout.addWidget(self.annotation_toolbar)

        self.annotation_main_area = QWidget(AnnotationPanel)
        self.annotation_main_area.setObjectName(u"annotation_main_area")
        self.main_area_layout = QHBoxLayout(self.annotation_main_area)
        self.main_area_layout.setSpacing(0)
        self.main_area_layout.setObjectName(u"main_area_layout")
        self.main_area_layout.setContentsMargins(0, 0, 0, 0)
        self.Canvas_container = QWidget(self.annotation_main_area)
        self.Canvas_container.setObjectName(u"Canvas_container")
        self.label_grid_layout = QGridLayout(self.Canvas_container)
        self.label_grid_layout.setObjectName(u"label_grid_layout")
        self.label_grid_layout.setContentsMargins(2, 2, 2, 2)
        self.Classes_toggle_pb = QPushButton(self.Canvas_container)
        self.Classes_toggle_pb.setObjectName(u"Classes_toggle_pb")
        self.Classes_toggle_pb.setMinimumSize(QSize(20, 50))
        self.Classes_toggle_pb.setMaximumSize(QSize(20, 50))
        self.Classes_toggle_pb.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.Classes_toggle_pb.setFlat(True)

        self.label_grid_layout.addWidget(self.Classes_toggle_pb, 0, 1, 1, 1, Qt.AlignRight|Qt.AlignVCenter)


        self.main_area_layout.addWidget(self.Canvas_container)


        self.panel_root_layout.addWidget(self.annotation_main_area)


        self.retranslateUi(AnnotationPanel)

        QMetaObject.connectSlotsByName(AnnotationPanel)
    # setupUi

    def retranslateUi(self, AnnotationPanel):
        AnnotationPanel.setWindowTitle(QCoreApplication.translate("AnnotationPanel", u"Annotation Panel", None))
#if QT_CONFIG(tooltip)
        self.Tool_pencil_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u94c5\u7b14\u6a21\u5f0f (\u5206\u5272\u4efb\u52a1)", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_pencil_pb.setText(QCoreApplication.translate("AnnotationPanel", u"\u94c5\u7b14", None))
#if QT_CONFIG(tooltip)
        self.Tool_pen_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u94a2\u7b14\u6a21\u5f0f (\u5206\u5272\u63cf\u70b9)", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_pen_pb.setText(QCoreApplication.translate("AnnotationPanel", u"\u94a2\u7b14", None))
#if QT_CONFIG(tooltip)
        self.Tool_fast_select_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u5feb\u901f\u9009\u62e9\u5de5\u5177 (\u9608\u503c/floodfill)", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_fast_select_pb.setText(QCoreApplication.translate("AnnotationPanel", u"\u5feb\u901f\u9009\u62e9", None))
#if QT_CONFIG(tooltip)
        self.Tool_levels_augment_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u8272\u9636\u589e\u5f3a", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_levels_augment_pb.setText(QCoreApplication.translate("AnnotationPanel", u"\u8272\u9636", None))
#if QT_CONFIG(tooltip)
        self.Tool_show_pred_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u663e\u793a/\u9690\u85cf\u9884\u6d4b\u6807\u7b7e", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_show_pred_pb.setText(QCoreApplication.translate("AnnotationPanel", u"P", None))
#if QT_CONFIG(tooltip)
        self.Tool_show_true_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u663e\u793a/\u9690\u85cf\u771f\u5b9e\u6807\u7b7e", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_show_true_pb.setText(QCoreApplication.translate("AnnotationPanel", u"T", None))
#if QT_CONFIG(tooltip)
        self.Tool_pred_to_true_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u5c06\u9884\u6d4b\u7ed3\u679c\u8f6c\u4e3a\u771f\u5b9e\u6807\u7b7e", None))
#endif // QT_CONFIG(tooltip)
        self.Tool_pred_to_true_pb.setText(QCoreApplication.translate("AnnotationPanel", u"P\u2192T", None))
        self.Mode_disable_rb.setText(QCoreApplication.translate("AnnotationPanel", u"\u7981\u6b62", None))
        self.Mode_edit_rb.setText(QCoreApplication.translate("AnnotationPanel", u"\u7f16\u8f91", None))
        self.Mode_create_rb.setText(QCoreApplication.translate("AnnotationPanel", u"\u65b0\u589e", None))
#if QT_CONFIG(tooltip)
        self.Classes_toggle_pb.setToolTip(QCoreApplication.translate("AnnotationPanel", u"\u663e\u793a\u7c7b\u522b\u9762\u677f", None))
#endif // QT_CONFIG(tooltip)
        self.Classes_toggle_pb.setText(QCoreApplication.translate("AnnotationPanel", u"\u25c0", None))
    # retranslateUi

