"""QSizeLabel —— 支持缩放、平移的基础图像显示控件。"""

import copy
import shutil
from pathlib import Path
from typing import List, Union

import cv2
import numpy as np
import torch
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.utils.instance import Bboxes, Instances

from openly.modules.annotation.contracts.AnnotationInstances import QBboxes, QInstances
from openly.ui.widgets.geometry import (
    cvImg2Qpix,
    generate_distinct_colors,
    segment2Box,
    segmentArea,
    twoPoints2box,
)
from openly.ui.commons.widget_utils import getcat
from openly.ui.commons.debounce_qt import debounce
from openly.ui.widgets.labels._common import LabelPainterMixin


class QSizeLabel(LabelPainterMixin, QLabel):
    """支持缩放、平移和区域放大的图像显示控件。

    Attributes:
        pix (QPixmap): 原图像
        pix_half_height (float): 显示图像高度的一半
        pix_half_width (float): 显示图像宽度的一半
        pix_scale_x (float): 原图像变换至显示图像的宽度比例
        pix_scale_y (float): 原图像变换至显示图像的高度比例
        translate_x (int): 移动显示图像的 x 距离
        translate_y (int): 移动显示图像的 y 距离
        center (tuple): 显示图像中心点
        start (QPoint): 鼠标点击的开始点
        scale_left_w (float): 缩放后左侧距中心距离
        scale_right_w (float): 缩放后右侧距中心距离
        scale_down_h (float): 缩放后底边距中心距离
        scale_up_h (float): 缩放后顶边距中心距离
        image_rect (QRect): 显示图像矩形区域
        mouse_point (QPoint): 实时鼠标位置
        zoom_zone (list): 指定缩放区域 [x1, y1, x2, y2]
        zoom_finish (bool): 放大区域绘制完成信号
    """

    def __init__(self, parent):
        super().__init__(parent)
        self._init_label_common()
        self.setCursor(Qt.ArrowCursor)
        self.im_file = ""
        self.pix = None
        self.pix_half_height = 0
        self.pix_half_width = 0
        self.pix_scale_x = 0
        self.pix_scale_y = 0
        self.translate_x = 0
        self.translate_y = 0
        self.center = (0, 0)
        self.start = QPoint(0, 0)
        self.scale_left_w = 0
        self.scale_right_w = 0
        self.scale_down_h = 0
        self.scale_up_h = 0
        self.image_rect = None
        self.mouse_point = QPoint(0, 0)
        self.zoom_zone = []
        self.zoom_finish = True

    # region 焦点事件

    def focusInEvent(self, ev):
        self.grabKeyboard()

    def focusOutEvent(self, ev):
        self.releaseKeyboard()

    # endregion

    def setImageSize(self, width, height):
        if self.pix:
            self.center = (width / 2, height / 2)
            s = min(width / self.pix.width(), height / self.pix.height())
            self.scale_left_w = (self.pix.width() * s) / 2
            self.scale_right_w = (self.pix.width() * s) / 2
            self.scale_down_h = (self.pix.height() * s) / 2
            self.scale_up_h = (self.pix.height() * s) / 2
            self.translate_x = 0
            self.translate_y = 0
            self.pix_half_height = (self.pix.height() * s) / 2
            self.pix_half_width = (self.pix.width() * s) / 2
            self.start = QPoint(0, 0)
            self.update()

    def load_image(self, image: Union[str, Path], img_info=None):
        self.im_file = str(Path(image))
        self.pix = QPixmap(self.im_file)
        self.pix_scale_x = self.pix.width() / (self.pix.width() + self.height())
        self.pix_scale_y = self.pix.height() / (self.pix.width() + self.height())
        self.fit()
        self.update()

    def fit(self):
        """自适应图像"""
        self.setImageSize(self.width(), self.height())

    def getLabelSizePoint(self, x, y):
        """将 pix 坐标系的点转换为 Label 坐标系的点"""
        x *= self.image_rect.width() / self.pix.width()
        y *= self.image_rect.height() / self.pix.height()
        x += self.image_rect.x()
        y += self.image_rect.y()
        return np.array([x, y], dtype=np.float32)

    def getPixSizePoint(self, x, y):
        """将 label 坐标系的点转换为 pix 坐标系的点"""
        x -= self.image_rect.x()
        y -= self.image_rect.y()
        x *= self.pix.width() / self.image_rect.width()
        y *= self.pix.height() / self.image_rect.height()
        return np.array([x, y], dtype=np.float32)

    def resizeEvent(self, event):
        self.fit()

    def paintEvent(self, event):
        self.center = (
            self.center[0] + self.translate_x,
            self.center[1] + self.translate_y,
        )
        point_lu = QPoint(
            self.center[0] - self.scale_left_w, self.center[1] - self.scale_up_h
        )
        point_rd = QPoint(
            self.center[0] + self.scale_right_w, self.center[1] + self.scale_down_h
        )
        self.image_rect = QRect(point_lu, point_rd)
        w = point_rd.x() - point_lu.x()
        h = point_rd.y() - point_lu.y()
        self.center = (point_lu.x() + w / 2, point_lu.y() + h / 2)
        self.scale_left_w = w / 2
        self.scale_right_w = w / 2
        self.scale_down_h = h / 2
        self.scale_up_h = h / 2

        painter = QPainter(self)
        try:
            if self.pix is not None:
                painter.drawPixmap(self.image_rect, self.pix)
            if not self.zoom_finish and self.zoom_zone:
                zone_l = min(self.zoom_zone[0], self.zoom_zone[2])
                zone_u = min(self.zoom_zone[1], self.zoom_zone[3])
                zone_r = max(self.zoom_zone[0], self.zoom_zone[2])
                zone_d = max(self.zoom_zone[1], self.zoom_zone[3])
                zoom_rect = QRect(
                    QPoint(int(zone_l), int(zone_u)),
                    QPoint(int(zone_r), int(zone_d)),
                )
                painter.setPen(
                    QPen(Qt.GlobalColor.blue, 3, Qt.PenStyle.DashDotLine)
                )
                painter.drawRect(QRect(zoom_rect))

            self.draw(painter)
        except Exception as e:
            QMessageBox.warning(None, "警告", str(e))
        painter.end()

    def draw(self, painter):
        """绘制钩子 —— 子类重写。"""
        pass

    def resizing(self, event: QMouseEvent):
        """处于指定放大范围状态"""
        return (
            event.modifiers() == Qt.KeyboardModifier.AltModifier
            and not self.zoom_finish
        ) or event.modifiers() == Qt.KeyboardModifier.ControlModifier

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = event.position()
            if event.modifiers() == Qt.KeyboardModifier.AltModifier:
                self.zoom_zone = [
                    self.start.x(),
                    self.start.y(),
                    self.start.x(),
                    self.start.y(),
                ]
                self.zoom_finish = False

    def mouseMoveEvent(self, event: QMouseEvent):
        x = event.position().x()
        y = event.position().y()
        if (
            event.modifiers() == Qt.KeyboardModifier.AltModifier
            and event.buttons() == Qt.MouseButton.LeftButton
            and not self.zoom_finish
        ):
            self.zoom_zone[2] = x
            self.zoom_zone[3] = y
            self.update()
        elif (
            event.modifiers() != Qt.KeyboardModifier.AltModifier
            and event.buttons() == Qt.MouseButton.LeftButton
            and not self.zoom_finish
        ):
            self.cancelZoom()
        elif (
            event.buttons() == Qt.MouseButton.LeftButton
            and event.modifiers() == Qt.KeyboardModifier.ControlModifier
        ):
            self.translate_x = x - self.start.x()
            self.translate_y = y - self.start.y()
            self.start = QPoint(x, y)
            self.update()
        else:
            self.translate_x = 0
            self.translate_y = 0
        self.mouse_point = QPoint(x, y)

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if (
            ev.button() == Qt.MouseButton.LeftButton
            and ev.modifiers() == Qt.KeyboardModifier.AltModifier
        ):
            self.finishZoom()

    def keyReleaseEvent(self, ev: QKeyEvent) -> None:
        if ev.key() == Qt.Key.Key_Alt:
            if not self.zoom_finish and self.zoom_zone:
                self.cancelZoom()
        super().keyReleaseEvent(ev)

    def cancelZoom(self):
        """取消缩放操作"""
        self.zoom_zone = []
        self.zoom_finish = True
        self.update()

    def finishZoom(self):
        center_x = (self.zoom_zone[0] + self.zoom_zone[2]) / 2
        center_y = (self.zoom_zone[1] + self.zoom_zone[3]) / 2
        w = abs(self.zoom_zone[2] - self.zoom_zone[0])
        h = abs(self.zoom_zone[3] - self.zoom_zone[1])
        if w < 0.01 or h < 0.01:
            self.zoom_finish = True
            self.update()
            return
        scale = max(w / self.width(), h / self.height())
        half_w = self.pix_half_width / scale
        x = (half_w - self.pix_half_width) / self.pix_scale_x
        half_h = self.pix_half_height + x * self.pix_scale_y
        self.scalePix(half_w, half_h, center_x, center_y)
        self.zoom_finish = True
        self.update()

    def wheelEvent(self, event: QWheelEvent):
        if self.pix is None:
            return

        if (self.pix_half_height > 24 and self.pix_half_width > 24) or event.angleDelta().y() > 0:
            half_w = (
                self.pix_half_width + event.angleDelta().y() / 5 * self.pix_scale_x
            )
            half_h = (
                self.pix_half_height + event.angleDelta().y() / 5 * self.pix_scale_y
            )
            x = (
                event.position().x()
                if event.angleDelta().y() > 0
                else self.width() / 2
            )
            y = (
                event.position().y()
                if event.angleDelta().y() > 0
                else self.height() / 2
            )
            self.scalePix(half_w, half_h, x, y)

    def scalePix(self, half_w, half_h, center_x, center_y):
        """对显示图像进行缩放

        Args:
            half_w: 缩放后宽的一半
            half_h: 缩放后高的一半
            center_x: 缩放中心 x
            center_y: 缩放中心 y
        """
        old_w = self.pix_half_width
        old_h = self.pix_half_height
        self.pix_half_width = half_w if half_w != 0 else self.pix_half_width
        self.pix_half_height = half_h if half_h != 0 else self.pix_half_height
        new_w = self.pix_half_width
        new_h = self.pix_half_height
        x = center_x
        y = center_y
        x1 = self.center[0] - x
        y1 = self.center[1] - y
        sx = new_w / old_w
        sy = new_h / old_h
        x2 = (old_w - x1) * sx
        y2 = (old_h - y1) * sy
        self.scale_left_w = int(x1 + x2)
        self.scale_right_w = self.pix_half_width * 2 - self.scale_left_w
        self.scale_up_h = int(y1 + y2)
        self.scale_down_h = self.pix_half_height * 2 - self.scale_up_h
        self.update()

    def contextMenuEvent(self, ev: QContextMenuEvent) -> None:
        main_menu = QMenu(self)
        main_menu.setObjectName("right_menu")
        auto_fit_a = QAction(text="自适应", parent=main_menu)
        main_menu.addActions([auto_fit_a])
        req = main_menu.exec(self.mapToGlobal(ev.pos()))
        if req == auto_fit_a:
            self.fit()
        self.update()
