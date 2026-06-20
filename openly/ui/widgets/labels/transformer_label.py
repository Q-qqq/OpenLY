"""QTransformerLabel —— 带标签数据结构、信号和多任务绘制基础设施的标注控件基类。"""

import copy
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from ultralytics.data.utils import IMG_FORMATS

from openly.modules.annotation.contracts.AnnotationInstances import QBboxes, QInstances
from openly.ui.widgets.geometry import cvImg2Qpix, generate_distinct_colors
from ultralytics.utils.instance import Instances
from openly.ui.widgets.labels.size_label import QSizeLabel


class QTransformerLabel(QSizeLabel):
    """带标签编辑基础设施的图像标注控件。

    提供信号系统、标签数据结构、十字光标、键盘导航、预测标签显示等通用能力。
    子类重写 drawLabel / setInstanceCursor 等方法实现具体任务类型的标注交互。

    Signals:
        Change_Label_Signal(dict, dict): 标签改变
        Next_Image_Signal(): 下一张图像
        Last_Image_Signal(): 上一张图像
        Create_Select_Signal(): 创建选区完成
        Create_Mask_Signal(): 创建掩膜完成
        Show_Status_Signal(str): 显示图像坐标状态
        Show_Classes_Signal(int): 显示种类信号
        Compute_Levels_Signal(): 计算色阶信号
        Show_Pred_Signal(): 显示预测标签信号
        Init_Signal(): 初始化信号
    """

    Change_Label_Signal = Signal(dict, dict)
    Next_Image_Signal = Signal()
    Last_Image_Signal = Signal()
    Create_Select_Signal = Signal()
    Create_Mask_Signal = Signal()
    Show_Status_Signal = Signal(str)
    Show_Classes_Signal = Signal(int)
    Compute_Levels_Signal = Signal()
    Show_Pred_Signal = Signal()
    Init_Signal = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.label = None
        self.pred_label = None
        self.image_rect = None
        self.index = -1
        self.point_ind1 = -1
        self.point_ind2 = -1
        self.paint = False
        self.painting = False
        self.cls = 0
        self.cross_cursor = True
        self.bounding_rect = False
        self.show_cls = True
        self.old_size = min(self.width(), self.height())
        self.show_pred = False
        self.show_true = True
        self.red = QColor(Qt.red)
        self.red.setAlpha(150)
        self.task = ""
        self.img = None
        self.levels_img = None
        self.colors = []
        self.img_info = None
        self.modify_patint = False
        self.tips = []

    # ── 公开 API ─────────────────────────────────────────────

    def init(self):
        """初始化 / 重置所有状态。"""
        self.img = None
        self.levels_img = None
        self.label = None
        self.im_file = ""
        self.pix = None
        self.paint = False
        self.painting = False
        self.img_info = None
        self.Init_Signal.emit()
        self.update()

    def generateColors(self):
        """根据标签类别名称数量生成可区分颜色。"""
        self.colors = generate_distinct_colors(len(self.label["names"]))

    def load_image(self, image: Union[str, Path], img_info=None):
        """加载图像并解析标签 / 预测标签信息。"""
        if Path(image).exists() and Path(image).suffix[1:].lower() in IMG_FORMATS:
            self.img_info = img_info
            self.label = img_info.pop("true_label_")
            self.pred_label = img_info.pop("pred_label_")

            if (
                self.label
                and self.label.get("instances")
                and self.label["instances"].keypoints
            ):
                n, nkpt, ndim = self.label["instances"].keypoints.shape
                self.label["nkpt"] = nkpt
                self.label["ndim"] = ndim
            if self.task != "classify" and self.label.get("instances"):
                self.label["instances"].denormalize(
                    self.label["ori_shape"][1], self.label["ori_shape"][0]
                )
            self.label["cls"] = (
                [int(c) for c in self.label["cls"]]
                if isinstance(self.label["cls"], (list, tuple))
                else int(self.label["cls"])
            )
            if self.pred_label:
                self.pred_label["cls"] = (
                    [int(c) for c in self.pred_label["cls"]]
                    if isinstance(
                        self.pred_label["cls"],
                        (list, tuple, torch.Tensor, np.ndarray),
                    )
                    else int(self.pred_label["cls"])
                )
            self.generateColors()
            self.index = -1
            self.point_ind1 = -1
            self.point_ind2 = -1
            self.painting = False
            self.img = cv2.imread(image)
            if self.levels_img is not None:
                self.Compute_Levels_Signal.emit()

            if self.cls >= len(self.label["names"]):
                self.cls = self.cls - 1 if len(self.label["names"]) > 0 else 0
            super().load_image(image, img_info)
        else:
            self.init()

    def load_pred_label(self, pred_label):
        self.pred_label = pred_label
        self.pred_label["cls"] = (
            [int(c) for c in self.pred_label["cls"]]
            if isinstance(
                self.pred_label["cls"],
                (list, tuple, torch.Tensor, np.ndarray),
            )
            else int(self.pred_label["cls"])
        )
        self.update()

    def update_img_info(self, img_info):
        img_info.pop("true_label", None)  # 修复 Bug 2: "ture_label" → "true_label"
        pred_label = img_info.pop("pred_label", None)
        self.img_info.update(img_info)
        self.im_file = self.img_info.get("image_path")
        self.update_pred_label(pred_label)

    def update_pred_label(self, pred_label):
        """加载预测标签。"""
        if pred_label:
            pred_label["cls"] = (
                [int(c) for c in pred_label["cls"]]
                if isinstance(
                    pred_label["cls"],
                    (list, tuple, torch.Tensor, np.ndarray),
                )
                else int(pred_label["cls"])
            )
            self.pred_label = pred_label

    def addTip(self, tip):
        self.tips.append(tip)

    def clearTips(self):
        self.tips.clear()

    def setCls(self, cls):
        self.cls = cls

    def clearLabel(self):
        """清空标签 —— 子类重写。"""
        pass

    # ── 坐标变换 ──────────────────────────────────────────────

    def getLabelSizeInstance(self, instance: Instances) -> Instances:
        """返回变换到 Label 坐标系的实例副本（不修改原对象）。"""
        instance = copy.deepcopy(instance)
        if len(instance):
            if instance.normalized:
                instance.denormalize(self.pix.width(), self.pix.height())
            old_format = instance._bboxes.format
            instance.scale(
                self.image_rect.width() / self.pix.width(),
                self.image_rect.height() / self.pix.height(),
            )
            instance.convert_bbox("xyxy")
            instance.add_padding(self.image_rect.x(), self.image_rect.y())
            instance.convert_bbox(old_format)
        return instance

    def getPixSizeInstance(self, instance: Instances) -> Instances:
        """返回变换到像素坐标系的实例副本（不修改原对象）。"""
        instance = copy.deepcopy(instance)
        if len(instance):
            if instance.normalized:
                instance.denormalize(self.pix.width(), self.pix.height())
            old_format = instance._bboxes.format
            instance.convert_bbox("xyxy")
            instance.add_padding(-self.image_rect.x(), -self.image_rect.y())
            instance.convert_bbox(old_format)
            instance.scale(
                self.pix.width() / self.image_rect.width(),
                self.pix.height() / self.image_rect.height(),
            )
        return instance

    # ── 信号辅助方法 ──────────────────────────────────────────

    def _emit_label_changed(self) -> None:
        """发射标签变更信号（自动深拷贝 img_info 和 label）。"""
        self.Change_Label_Signal.emit(
            copy.deepcopy(self.img_info), copy.deepcopy(self.label)
        )

    def _should_skip_event(self, event) -> bool:
        """事件守卫：无图像或在缩放/平移操作中时返回 True。

        子类（如 QFastSelectLabel）可重写以添加额外条件。
        """
        return self.pix is None or self.resizing(event)

    # ── 绘制 ──────────────────────────────────────────────────

    def draw(self, painter):
        if self.levels_img is not None:
            pix = cvImg2Qpix(self.levels_img)
            painter.drawPixmap(self.image_rect, pix)
        if self.cross_cursor:
            self.drawCrossLine(painter)
        if self.task != "classify":
            if self.show_true and self.label:
                true_label = self.handle_label(self.label)
                if true_label.get("instances") is not None:
                    true_label["instances"] = self.getLabelSizeInstance(
                        true_label["instances"]
                    )
                self.drawLabel(painter, true_label)
                if self.bounding_rect and true_label:
                    self.drawBoxes(painter, true_label)
            if self.show_pred and self.pred_label:
                pred_label = self.handle_label(self.pred_label)
                if pred_label.get("instances") is not None:
                    pred_label["instances"] = self.getLabelSizeInstance(
                        pred_label["instances"]
                    )
                    self.drawLabel(painter, pred_label, True)
                    if self.bounding_rect:
                        self.drawBoxes(painter, pred_label, True)
        else:
            if self.show_true and self.label:
                self.drawLabel(painter, self.label)
            if self.show_pred and self.pred_label:
                self.drawLabel(painter, self.pred_label)

        self.drawTips(painter)

    def handle_label(self, label):
        """返回清理后的标签副本，不修改原始数据。

        执行：零面积框过滤（非绘制中时）、坐标裁剪、格式转换。
        """
        label = copy.deepcopy(label)
        instance = label["instances"]
        instance.getBoundingRect()
        if instance._bboxes is not None and len(instance._bboxes) > 0:
            if not self.painting and self.cursor().shape() == Qt.CrossCursor:
                good = instance.remove_zero_area_boxes()
                good = np.array(good) if isinstance(good, torch.Tensor) else good
                clss = np.array(label["cls"], dtype=np.int32)
                label["cls"] = clss[good].tolist()
            instance.clip(self.pix.width(), self.pix.height())
            instance.convert_bbox("xyxy")
        return label

    def drawLabel(self, painter, label, pred=False):
        """绘制标签 —— 子类重写。"""
        pass

    def drawCrossLine(self, painter):
        """绘制十字光标线。"""
        pen = QPen(QColor(198, 247, 111), 2, Qt.DashLine)
        painter.setPen(pen)
        painter.drawLine(
            QLine(self.mouse_point.x(), 0, self.mouse_point.x(), self.height())
        )
        painter.drawLine(
            QLine(0, self.mouse_point.y(), self.width(), self.mouse_point.y())
        )

    def drawBoxes(self, painter, label, pred=False):
        """绘制矩形框和类别标签。"""
        instance = label["instances"]
        if instance._bboxes is not None and len(instance._bboxes):
            if instance._bboxes.format != "xyxy":
                instance.convert_bbox("xyxy")
            boxes = instance.bboxes
            cls = label["cls"]
            for i, (box, c) in enumerate(zip(boxes, cls)):
                box = box.tolist()
                box = [int(b) for b in box]
                lu = QPoint(box[0], box[1])
                ru = QPoint(box[2], box[1])
                ld = QPoint(box[0], box[3])
                rd = QPoint(box[2], box[3])
                rect = QRect(lu, rd)
                painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                color = QColor(
                    self.colors[c][0], self.colors[c][1], self.colors[c][2]
                )
                painter.setPen(
                    QPen(
                        color if not pred else self.red,
                        3,
                        Qt.PenStyle.SolidLine,
                    )
                )
                painter.drawRect(rect)
                painter.setPen(
                    QPen(
                        Qt.GlobalColor.green if not pred else self.red,
                        5,
                        Qt.PenStyle.SolidLine,
                    )
                )
                painter.drawPoints([lu, ru, ld, rd])
                if self.show_cls and self.task == "detect":
                    if not pred:
                        self.drawText(
                            painter,
                            QPoint(box[0], box[1] - 4),
                            self.label["names"][int(c)],
                            12,
                            color=Qt.GlobalColor.green,
                        )
                    else:
                        self.drawText(
                            painter,
                            QPoint(box[2], box[3] + 12),
                            self.pred_label["names"][int(c)]
                            + f" {self.pred_label['conf'][i]:3.2f}",
                            12,
                            color=Qt.GlobalColor.white,
                        )

    def drawText(self, painter, point, text, font_size=8, color=Qt.GlobalColor.green):
        """带半透明背景的文本绘制。"""
        font = QFont("幼圆", font_size)
        font_metrics = QFontMetrics(font)
        text_w = font_metrics.horizontalAdvance(text)
        text_h = font_metrics.height()
        brush = QBrush(Qt.BrushStyle.SolidPattern)
        brush.setColor(QColor(255, 0, 0, 150))
        painter.setBrush(brush)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(
            QRect(point.x() - 2, point.y() - text_h, text_w + 8, text_h + 2)
        )
        painter.setPen(QPen(color))
        painter.setFont(font)
        painter.drawText(point, text)

    def drawTips(self, painter: QPainter):
        """在右下角绘制提示信息（最多 5 行）。"""
        if not self.tips:
            return
        tips = self.tips[-5:] if len(self.tips) > 5 else self.tips

        font = QFont("微软雅黑", 8)
        painter.setFont(font)
        font_metrics = QFontMetrics(font)
        text_height = font_metrics.height()

        margin = 10
        line_spacing = 5

        max_width = 0
        for tip in tips:
            width = font_metrics.horizontalAdvance(tip)
            if width > max_width:
                max_width = width

        tip_width = max_width + 50
        tip_height = len(tips) * text_height + (len(tips) - 1) * line_spacing + 10

        tip_x = self.width() - tip_width - margin
        tip_y = self.height() - tip_height - margin

        background_color = QColor(128, 128, 128, 100)
        painter.setBrush(background_color)
        painter.setPen(Qt.NoPen)
        painter.drawRect(tip_x, tip_y, tip_width, tip_height)

        painter.setPen(Qt.GlobalColor.yellow)
        for i, tip in enumerate(tips):
            y_pos = tip_y + (i + 1) * text_height + i * line_spacing
            painter.drawText(tip_x + 10, y_pos, tip)

    # ── 事件处理 ──────────────────────────────────────────────

    def cancelPaint(self):
        """取消当前绘制 —— 子类重写。"""
        pass

    def mouseMoveEvent(self, event: QMouseEvent):
        super().mouseMoveEvent(event)

        # 右侧边缘悬停 → 显示种类
        rect = QRect(self.width() - 5, 0, 5, self.height())
        if (
            rect.contains(event.pos())
            and not self.painting
            and self.cursor().shape() == Qt.CursorShape.CrossCursor
        ):
            self.Show_Classes_Signal.emit(self.cls)

        # 显示像素值
        if self.img is not None:
            x = event.x()
            y = event.y()
            p = self.getPixSizePoint(x, y)
            h, w = self.img.shape[:2]
            if 0 <= p[0] < w and 0 <= p[1] < h:
                if self.levels_img is not None:
                    color = self.levels_img[int(p[1]), int(p[0]), :]
                else:
                    color = self.img[int(p[1]), int(p[0]), :]
                tip = f"x:{p[0]:0.2f} y:{p[1]:0.2f}, BGR:({int(color[0]), int(color[1]), int(color[2])})"
            else:
                tip = ""
            self.Show_Status_Signal.emit(tip)

        # 标签悬停检测
        if (
            self.paint
            and not self.painting
            and event.buttons() != Qt.MouseButton.LeftButton
        ):
            if self.label.get("instances", None) and len(self.label["instances"]):
                for i, inst in enumerate(self.label["instances"]):
                    instance = self.getLabelSizeInstance(copy.deepcopy(inst))
                    self.setInstanceCursor(instance, self.mouse_point)
                    if self.cursor().shape() != Qt.CursorShape.CrossCursor:
                        if self.index != i:
                            self.index = i
                        break
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def setInstanceCursor(self, instance, pos):
        """设置光标落在标签上的样式 —— 子类重写。"""
        pass

    def keyPressEvent(self, ev: QKeyEvent) -> None:
        if ev.key() == Qt.Key.Key_Down or ev.key() == Qt.Key.Key_Right:
            self.Next_Image_Signal.emit()
        elif ev.key() == Qt.Key.Key_Up or ev.key() == Qt.Key.Key_Left:
            self.Last_Image_Signal.emit()
        elif ev.key() in (
            Qt.Key.Key_0,
            Qt.Key.Key_1,
            Qt.Key.Key_2,
            Qt.Key.Key_3,
            Qt.Key.Key_4,
            Qt.Key.Key_5,
            Qt.Key.Key_6,
            Qt.Key.Key_7,
            Qt.Key.Key_8,
            Qt.Key.Key_9,
        ):
            if int(ev.text()) < len(self.label["names"]):
                self.cls = int(ev.text())
        elif ev.key() == Qt.Key.Key_Return and self.paint and not self.painting:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif ev.key() == Qt.Key.Key_Space:
            self.Show_Pred_Signal.emit()

    def contextMenuEvent(self, ev: QContextMenuEvent) -> None:
        if not self.pix:
            return
        main_menu = QMenu(self)
        main_menu.setObjectName("right_menu")
        clear_all_a = QAction(text="清空", parent=main_menu)
        auto_fit_a = QAction(text="自适应", parent=main_menu)
        bounding_rect_a = QAction(
            text="矩形框",
            parent=main_menu,
            checkable=True,
            checked=self.bounding_rect,
        )
        show_cls_a = QAction(
            text="显示种类",
            parent=main_menu,
            checkable=True,
            checked=self.show_cls,
        )
        show_area_a = QAction(text="显示面积", parent=main_menu, checkable=True)
        cross_a = QAction(
            text="十字线",
            parent=main_menu,
            checkable=True,
            checked=self.cross_cursor,
        )
        clear_tips_a = QAction(text="清空提示", parent=main_menu)
        main_menu.addActions([auto_fit_a, cross_a])

        class_menu = None
        if self.label:
            class_menu = self._build_class_submenu(main_menu)
            main_menu.addMenu(class_menu)
            main_menu.addActions([bounding_rect_a, clear_all_a])
            if self.task != "classify":
                main_menu.addAction(show_cls_a)
                if self.task == "segment":
                    show_area_a.setChecked(getattr(self, "show_area", False))
                    main_menu.addAction(show_area_a)

        main_menu.addAction(clear_tips_a)

        req = main_menu.exec_(self.mapToGlobal(ev.pos()))
        if req == auto_fit_a:
            self.fit()
        elif req == bounding_rect_a:
            self.bounding_rect = bounding_rect_a.isChecked()
        elif req == show_cls_a:
            self.show_cls = show_cls_a.isChecked()
        elif req == show_area_a:
            self.show_area = show_area_a.isChecked()
        elif req == clear_all_a:
            self.clearLabel()
            self._emit_label_changed()
        elif req == cross_a:
            self.cross_cursor = cross_a.isChecked()
        elif req == clear_tips_a:
            self.clearTips()

        if self.label and class_menu:
            for i in range(len(class_menu.actions())):
                if req == class_menu.actions()[i]:
                    self.cls = i
        self.update()

    def _build_class_submenu(self, parent_menu: QMenu) -> QMenu:
        """构建『种类』子菜单。"""
        class_menu = QMenu(title="种类", parent=parent_menu)
        for cls_idx, name in self.label["names"].items():
            action = class_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(name == self.label["names"][self.cls])
        return class_menu

    def resizeEvent(self, event):
        if abs(min(self.width(), self.height()) - self.old_size) > 200:
            self.old_size = min(self.width(), self.height())
            self.fit()
