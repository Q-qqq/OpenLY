"""双端范围滑块 —— 一条杆两端各一个拖动块，设定 min/max。

替代成对的 QSlider（lo + up），用单个控件同时设定上/下限。
样式由 QSS 主题控制::

    QRangeSlider {
        qproperty-handleColor: #4A90D9;
        qproperty-trackColor: #2A2A2A;
    }

使用示例::

    rs = QRangeSlider()
    rs.setRange(0, 255)
    rs.setValue((50, 200))
    rs.setTrackStops([(0.0, QColor(255,0,0)), (1.0, QColor(0,0,255))])
    rs.lowerChanged.connect(lambda v: print(f"lower={v}"))
    rs.upperChanged.connect(lambda v: print(f"upper={v}"))
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal, Property, QRectF
from PySide6.QtGui import (
    QPainter, QColor, QBrush, QPen, QMouseEvent, QLinearGradient,
)
from PySide6.QtWidgets import QWidget


class QRangeSlider(QWidget):
    """双端范围滑块。

    一条水平轨道的左右两端各有一个可拖动手柄，
    分别控制范围的下限和上限。

    支持多色阶渐变轨道（setTrackStops），
    适合 HSV 通道的颜色范围选取。

    属性:
        lowerChanged: 下限值变更时发射 (int)。
        upperChanged: 上限值变更时发射 (int)。
        minimum: 最小值（可通过 ``setRange`` 设定）。
        maximum: 最大值。
    """

    lowerChanged = Signal(int)
    upperChanged = Signal(int)

    # ── 布局常量 ──
    _TRACK_H: int = 8       # 轨道高度
    _HANDLE_D: int = 14     # 手柄圆形直径
    _HANDLE_R: int = 7      # 手柄半径
    _BORDER_W: int = 2      # 手柄边框宽度

    def __init__(self, parent: QWidget | None = None) -> None:
        """初始化范围滑块。

        Args:
            parent: 父控件。
        """
        super().__init__(parent)

        # ── 数值状态 ──
        self._minimum: int = 0
        self._maximum: int = 100
        self._lower: int = 0
        self._upper: int = 100

        # ── 拖拽状态 ──
        self._dragging: str | None = None  # 'lower' | 'upper' | None
        self._hovering: str | None = None

        # ── 样式属性（QSS qproperty-* 可覆写）──
        self._handle_color: QColor = QColor("#4A90D9")
        self._track_color: QColor = QColor("#2A2A2A")

        # ── 轨道渐变色阶（None 表示不使用渐变）──
        self._track_stops: list[tuple[float, QColor]] | None = None

        self.setFixedHeight(32)
        self.setMouseTracking(True)

    # ═══════════════════════════════════════════════════════
    # Property（供 QSS qproperty-* 样式）
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _qcolor(value: str | QColor) -> QColor:
        """将字符串转为 QColor，已为 QColor 时原样返回。"""
        return QColor(value) if isinstance(value, str) else value

    @Property(QColor)
    def handleColor(self) -> QColor:
        """手柄颜色（同时用于边框和拖动时的填充）。"""
        return self._handle_color

    @handleColor.setter
    def handleColor(self, value: QColor | str) -> None:
        self._handle_color = self._qcolor(value)
        self.update()

    @Property(QColor)
    def trackColor(self) -> QColor:
        """轨道底色（渐变未设置或渐变下方的底色）。"""
        return self._track_color

    @trackColor.setter
    def trackColor(self, value: QColor | str) -> None:
        self._track_color = self._qcolor(value)
        self.update()

    # ═══════════════════════════════════════════════════════
    # 轨道渐变（Python API，非 Q_PROPERTY）
    # ═══════════════════════════════════════════════════════

    def setTrackStops(self, stops: list[tuple[float, QColor]]) -> None:
        """设定多色阶渐变轨道。

        Args:
            stops: (position, QColor) 列表，position 在 0.0~1.0。
                   传入空列表则清除渐变，回退到 trackColor 纯色轨道。
        """
        if not stops:
            self._track_stops = None
        else:
            self._track_stops = [(max(0.0, min(1.0, p)), c) for p, c in stops]
        self.update()

    # ═══════════════════════════════════════════════════════
    # 公共 API
    # ═══════════════════════════════════════════════════════

    def setRange(self, minimum: int, maximum: int) -> None:
        """设定滑块范围。

        Args:
            minimum: 最小值。
            maximum: 最大值。
        """
        self._minimum = minimum
        self._maximum = maximum
        self._lower = max(self._lower, minimum)
        self._upper = min(self._upper, maximum)
        self.update()

    def setLower(self, value: int) -> None:
        """设定下限值（钳制到 [minimum, upper] 内），值变更时发射 lowerChanged。"""
        v = max(self._minimum, min(value, self._upper))
        if v != self._lower:
            self._lower = v
            self.lowerChanged.emit(v)
            self.update()

    def setUpper(self, value: int) -> None:
        """设定上限值（钳制到 [lower, maximum] 内），值变更时发射 upperChanged。"""
        v = min(self._maximum, max(value, self._lower))
        if v != self._upper:
            self._upper = v
            self.upperChanged.emit(v)
            self.update()

    def setValue(self, value: tuple[int, int]) -> None:
        """同时设定上下限（不发射信号，仅更新视图）。

        用于以编程方式同步值而不触发重算。
        """
        lo, up = value
        if lo <= up:
            self._lower = max(self._minimum, lo)
            self._upper = min(self._maximum, up)
        self.update()

    def lower(self) -> int:
        """返回当前下限值。"""
        return self._lower

    def upper(self) -> int:
        """返回当前上限值。"""
        return self._upper

    def value(self) -> tuple[int, int]:
        """返回 (lower, upper) 元组。"""
        return (self._lower, self._upper)

    def minimum(self) -> int:
        """返回最小值。"""
        return self._minimum

    def maximum(self) -> int:
        """返回最大值。"""
        return self._maximum

    # ═══════════════════════════════════════════════════════
    # 坐标映射
    # ═══════════════════════════════════════════════════════

    def _to_pos(self, value: int) -> int:
        """将值映射为 X 像素坐标（手柄中心点）。"""
        margin = self._HANDLE_D
        w = self.width()
        usable = w - self._HANDLE_D  # 手柄可在 [margin/2, w - margin/2] 之间
        if usable <= 0 or self._maximum == self._minimum:
            return w // 2
        ratio = (value - self._minimum) / (self._maximum - self._minimum)
        return margin // 2 + int(ratio * usable)

    def _from_pos(self, x: int) -> int:
        """将 X 像素坐标映射回值。"""
        margin = self._HANDLE_D
        w = self.width()
        usable = w - self._HANDLE_D
        if usable <= 0:
            return self._minimum
        ratio = max(0.0, min(1.0, (x - margin // 2) / usable))
        return self._minimum + round(ratio * (self._maximum - self._minimum))

    def _hit_handle(self, x: int) -> str | None:
        """检测鼠标 X 坐标命中了哪个手柄。

        Returns:
            'lower' | 'upper' | 'range' | None。
        """
        lo_pos = self._to_pos(self._lower)
        up_pos = self._to_pos(self._upper)
        touch_r = self._HANDLE_R + 4  # 触摸区域比视觉圆稍大
        if abs(x - lo_pos) <= touch_r:
            return 'lower'
        if abs(x - up_pos) <= touch_r:
            return 'upper'
        if lo_pos < x < up_pos:
            return 'range'
        return None

    # ═══════════════════════════════════════════════════════
    # 绘制
    # ═══════════════════════════════════════════════════════

    def paintEvent(self, event) -> None:
        """自绘：轨道底色 → 渐变 → 非选区遮暗 → 手柄。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        track_y = (h - self._TRACK_H) // 2  # (32-8)/2 = 12
        track_r = min(self._TRACK_H // 2, 4)

        lo_pos = self._to_pos(self._lower)
        up_pos = self._to_pos(self._upper)
        handle_r = self._HANDLE_R  # 圆半径 7
        handle_cy = h // 2         # 圆心 Y

        has_gradient = bool(self._track_stops)
        gradient: QLinearGradient | None = None
        if has_gradient:
            gradient = QLinearGradient(0, 0, w, 0)
            for pos, color in self._track_stops:  # type: ignore[union-attr]
                gradient.setColorAt(pos, color)

        # ── Layer 1: 轨道底色（深色条）──
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._track_color)
        rect = QRectF(0, track_y, w, self._TRACK_H)
        painter.drawRoundedRect(rect, track_r, track_r)

        # ── Layer 2: 渐变（若有）──
        if gradient is not None:
            painter.setBrush(QBrush(gradient))
            painter.drawRoundedRect(rect, track_r, track_r)

        # ── Layer 3: 非选区遮暗 ──
        dim = QColor(0, 0, 0, 90)
        painter.setBrush(dim)
        # 左侧（lo 以左）
        if lo_pos > 0:
            painter.drawRoundedRect(QRectF(0, track_y, lo_pos, self._TRACK_H), track_r, track_r)
        # 右侧（up 以右）
        if up_pos < w:
            painter.drawRoundedRect(QRectF(up_pos, track_y, w - up_pos, self._TRACK_H), track_r, track_r)

        # ── Layer 4: 手柄（白底圆 + 彩色边框 + 微阴影）──
        for pos in [lo_pos, up_pos]:
            cx = pos
            cy = handle_cy
            d = handle_r * 2
            # 阴影
            shadow = QColor(0, 0, 0, 40)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(shadow)
            painter.drawEllipse(QRectF(cx - handle_r + 1, cy - handle_r + 2, d, d))
            # 手柄主体
            is_dragging = self._dragging in ('lower', 'upper') and (
                (self._dragging == 'lower' and pos == lo_pos) or
                (self._dragging == 'upper' and pos == up_pos)
            )
            if is_dragging:
                painter.setBrush(self._handle_color)
            else:
                painter.setBrush(QColor(255, 255, 255))
            pen = QPen(self._handle_color, self._BORDER_W)
            painter.setPen(pen)
            painter.drawEllipse(QRectF(cx - handle_r, cy - handle_r, d, d))

    # ═══════════════════════════════════════════════════════
    # 鼠标交互
    # ═══════════════════════════════════════════════════════

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """按下时检测命中手柄并开始拖拽。"""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        hit = self._hit_handle(event.pos().x())
        if hit in ('lower', 'upper'):
            self._dragging = hit
            self.update()  # 重绘手柄（拖拽态变色）
            event.accept()
        elif hit == 'range':
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """拖拽手柄更新值并发射信号；无拖拽时更新悬停状态。"""
        if self._dragging is not None:
            v = self._from_pos(event.pos().x())
            if self._dragging == 'lower':
                v = max(self._minimum, min(v, self._upper))
                if v != self._lower:
                    self._lower = v
                    self.lowerChanged.emit(v)
                    self.update()
            elif self._dragging == 'upper':
                v = min(self._maximum, max(v, self._lower))
                if v != self._upper:
                    self._upper = v
                    self.upperChanged.emit(v)
                    self.update()
            event.accept()
        else:
            self._update_cursor(event.pos().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """释放时结束拖拽。"""
        if self._dragging is not None:
            self._dragging = None
            self.update()  # 重绘手柄（恢复白色）
            event.accept()

    def _update_cursor(self, x: int) -> None:
        """根据鼠标位置更新悬停状态（不改变光标）。"""
        hit = self._hit_handle(x)
        if hit != self._hovering:
            self._hovering = hit
