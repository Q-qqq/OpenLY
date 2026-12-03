"""AnnotationCanvas —— 图像标注画布。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from openly.share import IMG_FORMATS, LOGGER
from openly.ui.framework.dialogs import MessageDialog
from openly.ui.widgets.canvas.transform import CoordinateTransform

if TYPE_CHECKING:
    from openly.modules.annotation.tools.annotation_tool import AnnotationTool


class _LabelPainterMixin:
    def _init_label_common(self):
        self.setMouseTracking(True); self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            self.draw(painter)
        except Exception as e:
            LOGGER.exception("画布渲染失败")
            MessageDialog.warning(self, self.tr("警告"), str(e))
        painter.end()
    def draw(self, painter): pass


class AnnotationCanvas(_LabelPainterMixin, QLabel):
    """图像标注画布。只负责图像显示 + 缩放/平移，Instances 由 Tool 管理。"""

    # ── 信号 ────────────────────────────────────────────────
    next_requested = Signal()                    # 请求下一张图像
    last_requested = Signal()                    # 请求上一张图像
    status_message = Signal(str)                 # 状态栏: 像素坐标 + BGR 值
    edge_hovered = Signal(str)                   # 鼠标在控件边缘: direction
                                                 # direction ∈ {"top","bottom","left","right"}
    class_shortcut_requested = Signal(int)       # 数字键选种类 → Panel → VM
    toggle_pred_requested = Signal()             # 空格切换预测显示 → Panel → VM

    EDGE_THRESHOLD: int = 5  # 边缘触发阈值（像素）
    WHEEL_ZOOM_BASE: float = 1.1  # 标准滚轮一格（angleDelta=120）的缩放倍率
    MIN_PIX_HALF: float = 24.0    # 缩小下限（半宽/半高），避免缩到不可见

    def __init__(self, parent=None):
        super().__init__(parent); self._init_label_common()

        # 架构组件
        self._tool: AnnotationTool | None = None      # 当前标注策略 (DetectTool / SegmentTool / ...)
        self._transform = CoordinateTransform()       # pix ↔ screen 坐标映射器，paintEvent 每帧更新

        # 图像数据
        self.pix: QPixmap | None = None               # 当前显示的 QPixmap（从文件加载）
        self.img: np.ndarray | None = None            # 原始图像 cv2 数组 (H, W, 3) BGR，用于像素值查询
        self.im_file: str = ""                        # 当前图像文件路径

        # 缩放/平移 —— 均由 wheelEvent / mouseMove(Ctrl) / mousePress(Alt) 更新，paintEvent 消费
        self.pix_half_width: float = 0.0              # 缩放后显示宽度的一半
        self.pix_half_height: float = 0.0             # 缩放后显示高度的一半
        self.pix_scale_x: float = 0.0                 # 原图宽 → 显示宽的缩放系数（随控件尺寸变化）
        self.pix_scale_y: float = 0.0                 # 原图高 → 显示高的缩放系数
        self.translate_x: float = 0.0                 # Ctrl+拖拽 水平平移量（每帧消耗后归零）
        self.translate_y: float = 0.0                 # Ctrl+拖拽 垂直平移量
        self.center: tuple[float, float] = (0.0, 0.0) # 显示图像中心点 (屏幕坐标)
        self.start: QPointF = QPointF(0, 0)           # 鼠标按下位置，用于计算平移/缩放增量
        self.scale_left_w: float = 0.0                # 中心点到显示区域左边界的距离
        self.scale_right_w: float = 0.0               # 中心点到显示区域右边界的距离
        self.scale_down_h: float = 0.0                # 中心点到显示区域底边的距离
        self.scale_up_h: float = 0.0                  # 中心点到显示区域顶边的距离
        self.viewport: QRect | None = None          # 图像显示矩形区域 (屏幕坐标)，每帧 paintEvent 重算
        self.mouse_point: QPointF = QPointF(0, 0)     # 当前鼠标位置 (屏幕坐标)
        self.zoom_zone: list[float] = []              # Alt+框选 放大区域 [x1, y1, x2, y2]
        self.zoom_finish: bool = True                 # Alt+框选 是否完成（False 时拖拽中）

        # 十字光标
        self.cross_cursor: bool = True                 # 十字光标线

        self.old_size: int = 0                         # 上次控件尺寸，用于 resize 自适应阈值
        self.tips: list[str] = []                      # 右下角提示信息（最多 5 行）

        self.setCursor(Qt.CursorShape.CrossCursor)

    # ── Tool ────────────────────────────────────────────────

    def set_tool(self, tool: AnnotationTool | None) -> None:
        """设置当前标注工具。"""
        self._tool = tool

    # ── 初始化 ──────────────────────────────────────────────

    def init(self):
        self.img = self.pix = None
        self.im_file = ""
        if self._tool: self._tool.on_init()
        self.update()

    def load_image(self, image: str | Path):
        """加载图像。Instances 通过 tool.load_instances() 单独设置。"""
        image = Path(image)
        if not (image.exists() and image.suffix[1:].lower() in IMG_FORMATS):
            self.init(); return
        
        self.img = cv2.imread(str(image))
        self.im_file = str(image)
        self.pix = QPixmap(self.im_file)
        self.pix_scale_x = self.pix.width() / (self.pix.width() + self.height())
        self.pix_scale_y = self.pix.height() / (self.pix.width() + self.height())
        self.fit(); 
        self.update()
        if self._tool: self._tool.on_load_image(self.img)

    def addTip(self, tip): self.tips.append(tip)
    def clearTips(self): self.tips.clear()

    def fit(self): self._setImageSize(self.width(), self.height())

    def _setImageSize(self, w, h):
        if not self.pix: return
        self.center = (w/2, h/2)
        s = min(w/self.pix.width(), h/self.pix.height())
        self.pix_half_width = self.pix.width() * s / 2
        self.pix_half_height = self.pix.height() * s / 2
        self.scale_left_w = self.scale_right_w = self.pix_half_width
        self.scale_down_h = self.scale_up_h = self.pix_half_height
        self.translate_x = self.translate_y = 0; self.update()

    def scalePix(self, hw, hh, cx, cy):
        """以屏幕锚点 (cx, cy) 缩放，锚点下的图像像素保持不动。

        中心在本次调用内立刻更新。滚轮在一次绘制前会连续进入多次，
        若把中心修正留到 paintEvent，下一次缩放仍沿用旧中心，画面会跳开。
        """
        if self.pix is None or self.pix_half_width <= 0 or self.pix_half_height <= 0:
            return
        ow, oh = self.pix_half_width, self.pix_half_height
        if hw:
            self.pix_half_width = float(hw)
        if hh:
            self.pix_half_height = float(hh)
        sx = self.pix_half_width / ow
        sy = self.pix_half_height / oh
        self.center = (
            cx + (self.center[0] - cx) * sx,
            cy + (self.center[1] - cy) * sy,
        )
        self.scale_left_w = self.scale_right_w = self.pix_half_width
        self.scale_up_h = self.scale_down_h = self.pix_half_height
        self.update()

    def finishZoom(self):
        cx = (self.zoom_zone[0] + self.zoom_zone[2]) / 2
        cy = (self.zoom_zone[1] + self.zoom_zone[3]) / 2
        w, h = abs(self.zoom_zone[2]-self.zoom_zone[0]), abs(self.zoom_zone[3]-self.zoom_zone[1])
        if w < 0.01 or h < 0.01: self.zoom_finish = True; self.update(); return
        s = max(w/self.width(), h/self.height())
        hw = self.pix_half_width / s
        hh = self.pix_half_height + (hw - self.pix_half_width) / self.pix_scale_x * self.pix_scale_y
        self.scalePix(hw, hh, cx, cy); self.zoom_finish = True; self.update()

    def cancelZoom(self): self.zoom_zone = []; self.zoom_finish = True; self.update()

    def resizing(self, ev):
        return (ev.modifiers() == Qt.KeyboardModifier.AltModifier and not self.zoom_finish
                ) or ev.modifiers() == Qt.KeyboardModifier.ControlModifier

    def _should_skip_event(self, ev):
        return self.pix is None or (isinstance(ev, QMouseEvent) and self.resizing(ev))

    # ── 边缘触发 ────────────────────────────────────────────

    def _emit_edge_signals(self, x: float, y: float) -> None:
        """检测鼠标是否在控件边缘，发送 edge_hovered(direction)。"""
        w, h = self.width(), self.height()
        t = self.EDGE_THRESHOLD
        if w - t <= x <= w:
            self.edge_hovered.emit("right")
        elif 0 <= x <= t:
            self.edge_hovered.emit("left")
        elif h - t <= y <= h:
            self.edge_hovered.emit("bottom")
        elif 0 <= y <= t:
            self.edge_hovered.emit("top")

    # ── 绘制 ────────────────────────────────────────────────

    def paintEvent(self, event):
        if not self.pix: super().paintEvent(event); return
        self.center = (self.center[0]+self.translate_x, self.center[1]+self.translate_y)
        pu = QPointF(self.center[0]-self.scale_left_w, self.center[1]-self.scale_up_h)
        pr = QPointF(self.center[0]+self.scale_right_w, self.center[1]+self.scale_down_h)
        w, h = pr.x()-pu.x(), pr.y()-pu.y()
        # QRect(topLeft, bottomRight) 会把右下角算进矩形，宽高多 1px，锚点会偏
        self.viewport = QRect(
            int(round(pu.x())), int(round(pu.y())),
            max(1, int(round(w))), max(1, int(round(h))),
        )
        self.center = (pu.x()+w/2, pu.y()+h/2)
        self.scale_left_w = self.scale_right_w = w/2
        self.scale_down_h = self.scale_up_h = h/2
        if self.pix: self._transform.update(self.pix.width(), self.pix.height(), self.viewport)
        super().paintEvent(event)

    def draw(self, painter):
        # 抗锯齿渲染：配合 QPointF/QRectF/QPolygonF 实现子像素精度绘制
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # 原始图像
        if self.pix and self.viewport:
            painter.drawPixmap(self.viewport, self.pix)
        # Tool 绘制（含 LevelsMixin.draw_levels 色阶 + 标注叠加）
        if self._tool and self.pix:
            try:
                self._tool.draw(
                    painter, self._transform,
                    pix_w=self.pix.width(), pix_h=self.pix.height(),
                    show_true=self._tool.show_true,
                    show_pred=self._tool.show_pred,
                    bounding_rect=self._tool.bounding_rect,
                    show_cls=self._tool.show_cls,
                )
            except Exception:
                LOGGER.exception(f"tool.draw 渲染异常 task={self._tool.task}")
        # 缩放框选（上层）
        if not self.zoom_finish and self.zoom_zone:
            z = self.zoom_zone
            painter.setPen(QPen(Qt.GlobalColor.blue, 3, Qt.PenStyle.DashDotLine))
            painter.drawRect(QRect(QPoint(int(min(z[0],z[2])), int(min(z[1],z[3]))),
                                   QPoint(int(max(z[0],z[2])), int(max(z[1],z[3])))))
        # 十字线（最上层）
        if self.cross_cursor:
            self._draw_crosshair(painter)
        self._draw_tips(painter)

    def _draw_crosshair(self, painter):
        pen = QPen(QColor(198,247,111), 2, Qt.PenStyle.DashLine); painter.setPen(pen)
        x, y = int(self.mouse_point.x()), int(self.mouse_point.y())
        painter.drawLine(QLine(x,0,x,self.height())); painter.drawLine(QLine(0,y,self.width(),y))

    def _draw_tips(self, painter):
        if not self.tips: return
        tips = self.tips[-5:]; font = QFont("微软雅黑", 8); painter.setFont(font)
        fm = QFontMetrics(font); th = fm.height(); m, ls = 10, 5
        tw = max((fm.horizontalAdvance(t) for t in tips), default=0) + 50
        tip_h = len(tips)*th + (len(tips)-1)*ls + 10
        tx, ty = self.width()-tw-m, self.height()-tip_h-m
        painter.setBrush(QColor(128,128,128,100)); painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(tx, ty, tw, tip_h); painter.setPen(Qt.GlobalColor.yellow)
        for i, tip in enumerate(tips):
            painter.drawText(int(tx+10), int(ty+(i+1)*th + i*ls), tip)

    # ── 事件 ────────────────────────────────────────────────

    def focusInEvent(self, ev): self.grabKeyboard()
    def focusOutEvent(self, ev): self.releaseKeyboard()

    def resizeEvent(self, event):
        if abs(min(self.width(), self.height()) - self.old_size) > 200:
            self.old_size = min(self.width(), self.height()); self.fit()

    def wheelEvent(self, event):
        if not self.pix or self.pix_half_width <= 0 or self.pix_half_height <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        zoom_in = delta > 0
        if not zoom_in and (
            self.pix_half_width <= self.MIN_PIX_HALF
            or self.pix_half_height <= self.MIN_PIX_HALF
        ):
            return
        # 按滚轮格数缩放：一格 120，不足一格按比例，避免高精度滚轮每次都跳 10%
        factor = self.WHEEL_ZOOM_BASE ** (delta / 120.0)
        if not zoom_in:
            factor = max(
                factor,
                self.MIN_PIX_HALF / self.pix_half_width,
                self.MIN_PIX_HALF / self.pix_half_height,
            )
        pos = event.position()
        self.scalePix(
            self.pix_half_width * factor,
            self.pix_half_height * factor,
            pos.x(), pos.y(),
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = event.position()
            if event.modifiers() == Qt.KeyboardModifier.AltModifier:
                self.zoom_zone = [self.start.x(), self.start.y(), self.start.x(), self.start.y()]
                self.zoom_finish = False; return
        if self._tool and not self._should_skip_event(event):
            self._tool.on_mouse_press(event, self._transform)
        self.update()

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        self.mouse_point = QPointF(x, y)
        if (event.modifiers() == Qt.KeyboardModifier.AltModifier
            and event.buttons() == Qt.MouseButton.LeftButton and not self.zoom_finish):
            self.zoom_zone[2], self.zoom_zone[3] = x, y; self.update(); return
        if (event.buttons() == Qt.MouseButton.LeftButton
            and event.modifiers() == Qt.KeyboardModifier.ControlModifier):
            self.translate_x, self.translate_y = x - self.start.x(), y - self.start.y()
            self.start = QPointF(x, y); self.update(); return
        self.translate_x = self.translate_y = 0
        self._emit_edge_signals(x, y)
        if self.img is not None and self.viewport:
            px, py = self._transform.point_screen2pix(x, y)
            h, w = self.img.shape[:2]
            if 0 <= px < w and 0 <= py < h:
                src = self.img
                c = src[int(py), int(px), :]
                tip = f"x:{px:0.2f} y:{py:0.2f}, BGR:({int(c[0])},{int(c[1])},{int(c[2])})"
            else: tip = ""
            self.status_message.emit(tip)
        if self._tool and not self._should_skip_event(event):
            if not self._tool.on_mouse_move(event, self._transform):
                self._hit_test()
        self.update()

    def _hit_test(self):
        if not self._tool: self.setCursor(Qt.CursorShape.CrossCursor); return
        cur = self._tool.find_hit(
            (self.mouse_point.x(), self.mouse_point.y()), self._transform)
        self.setCursor(cur)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and ev.modifiers() == Qt.KeyboardModifier.AltModifier:
            self.finishZoom(); return
        if self._tool and not self._should_skip_event(ev):
            self._tool.on_mouse_release(ev, self._transform)
        self.update()

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key.Key_Alt and not self.zoom_finish and self.zoom_zone: self.cancelZoom()
        super().keyReleaseEvent(ev)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key.Key_Down, Qt.Key.Key_Right):
            self.next_requested.emit()
            return
        if ev.key() in (Qt.Key.Key_Up, Qt.Key.Key_Left):
            self.last_requested.emit()
            return
        digit_keys = (
            Qt.Key.Key_0, Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4,
            Qt.Key.Key_5, Qt.Key.Key_6, Qt.Key.Key_7, Qt.Key.Key_8, Qt.Key.Key_9,
        )
        if ev.key() in digit_keys:
            if self._tool and self._tool.has_instances and ev.text().isdigit():
                self.class_shortcut_requested.emit(int(ev.text()))
            return
        if ev.key() == Qt.Key.Key_Space:
            if self._tool is not None:
                self.toggle_pred_requested.emit()
            return
        if self._tool and not self._should_skip_event(ev):
            if self._tool.on_key_press(ev, self._transform):
                self.update()
                return
        self.update()

    def contextMenuEvent(self, ev):
        if not self.pix: return
        if self._tool and not self._tool.is_context_menu_enabled(): return
        menu = QMenu(self); menu.setObjectName("right_menu")
        # Canvas 自有项目
        a_fit = QAction(text=self.tr("自适应"), parent=menu)
        a_cross = QAction(text=self.tr("十字线"), parent=menu, checkable=True, checked=self.cross_cursor)
        a_ct = QAction(text=self.tr("清空提示"), parent=menu)
        menu.addActions([a_fit, a_cross])
        # Tool 负责 instances 相关项目
        if self._tool:
            tm = self._tool.build_context_menu()
            if tm:
                for action in tm.actions():
                    menu.addAction(action)
        menu.addAction(a_ct)
        req = menu.exec_(self.mapToGlobal(ev.pos()))
        # Canvas 自有项目
        if req == a_fit: self.fit()
        elif req == a_cross: self.cross_cursor = a_cross.isChecked()
        elif req == a_ct: self.clearTips()
        # Tool instances 项目
        if self._tool and req is not None:
            self._tool.handle_context_action(req)
        self.update()
