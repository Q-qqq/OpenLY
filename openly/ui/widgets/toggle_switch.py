"""自定义开关控件 —— 自绘胶囊轨道 + 圆形手柄。

替代 ``QCheckBox`` 用于参数配置中的布尔开关场景。
样式通过 QSS ``qproperty-*`` 换肤，轨道支持纯色与渐变::

    ToggleSwitch {
        qproperty-trackColor: #2A2A2A;
        qproperty-onBrush: qlineargradient(
            x1:0, y1:0, x2:1, y2:0, stop:0 #2e9aff, stop:1 #6ee7ff
        );
        qproperty-handleColor: #FFFFFF;
    }

使用示例::

    sw = ToggleSwitch()
    sw.setChecked(True)
    sw.toggled.connect(lambda on: print(f"开关={on}"))
"""

from __future__ import annotations

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGradient,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPaintEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget


class ToggleSwitch(QWidget):
    """自绘开关控件。

    胶囊轨道 + 圆形手柄，点击切换开/关；手柄位移带短动画。
    仅用户点击时发射 ``toggled``；``setChecked`` 不发射信号。

    Attributes:
        toggled: 用户切换时发射，携带新的布尔状态。
    """

    toggled = Signal(bool)

    # ── 布局常量 ──
    _W: int = 44
    _H: int = 22
    _MARGIN: float = 2.0
    _ANIM_MS: int = 140

    def __init__(self, parent: QWidget | None = None) -> None:
        """初始化开关控件。

        Args:
            parent: 父控件。
        """
        super().__init__(parent)

        self._checked: bool = False
        self._offset: float = 0.0  # 0.0=关，1.0=开（动画插值）

        # ── 样式属性（QSS qproperty-* 可覆写）──
        self._track_brush: QBrush = QBrush(QColor("#555555"))
        self._on_brush: QBrush = QBrush(QColor("#4A90D9"))
        self._handle_color: QColor = QColor("#FFFFFF")

        self.setFixedSize(self._W, self._H)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._anim = QPropertyAnimation(self, b"offset", self)
        self._anim.setDuration(self._ANIM_MS)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)

    # ═══════════════════════════════════════════════════════
    # Property（供 QSS qproperty-* / 动画）
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _qcolor(value: str | QColor) -> QColor:
        """将字符串转为 QColor，已为 QColor 时原样返回。"""
        return QColor(value) if isinstance(value, str) else value

    @staticmethod
    def _qbrush(value: QBrush | QColor | str) -> QBrush:
        """把纯色 / 画刷 / 字符串统一转成 QBrush。"""
        if isinstance(value, QBrush):
            return value
        return QBrush(ToggleSwitch._qcolor(value))

    @staticmethod
    def _lerp_color(a: QColor, b: QColor, t: float) -> QColor:
        """按 t（0~1）在两个颜色间线性插值。"""
        return QColor(
            int(a.red() + (b.red() - a.red()) * t),
            int(a.green() + (b.green() - a.green()) * t),
            int(a.blue() + (b.blue() - a.blue()) * t),
            int(a.alpha() + (b.alpha() - a.alpha()) * t),
        )

    @staticmethod
    def _brush_stops(brush: QBrush) -> tuple[QPointF, QPointF, list[tuple[float, QColor]]]:
        """把 brush 归一化成（起点、终点、色标列表）。

        纯色 brush 视为「两端同色」的渐变，便于与渐变 brush 统一插值。
        """
        gradient = brush.gradient()
        if gradient is None:
            color = QColor(brush.color())
            return QPointF(0, 0), QPointF(1, 0), [(0.0, color), (1.0, QColor(color))]
        stops = [(float(pos), QColor(color)) for pos, color in gradient.stops()]
        if not stops:
            color = QColor(brush.color())
            stops = [(0.0, color), (1.0, QColor(color))]
        return gradient.start(), gradient.finalStop(), stops

    @staticmethod
    def _sample_stops(stops: list[tuple[float, QColor]], pos: float) -> QColor:
        """在色标列表上按位置取色（线性插值）。"""
        if pos <= stops[0][0]:
            return QColor(stops[0][1])
        if pos >= stops[-1][0]:
            return QColor(stops[-1][1])
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if p0 <= pos <= p1:
                span = p1 - p0
                return ToggleSwitch._lerp_color(c0, c1, 0.0 if span <= 0 else (pos - p0) / span)
        return QColor(stops[-1][1])

    def _current_track_brush(self) -> QBrush:
        """按当前 offset 混合关/开两端的轨道 brush。"""
        t = self._offset

        # 完全处在某一端时直接返回原始 brush，避免每帧重建渐变
        if t <= 0.0:
            return self._track_brush
        if t >= 1.0:
            return self._on_brush

        start0, final0, stops0 = self._brush_stops(self._track_brush)
        start1, final1, stops1 = self._brush_stops(self._on_brush)

        # 两端都是纯色时不构造渐变，直接插值单色（渲染更快、边缘更干净）
        if self._track_brush.gradient() is None and self._on_brush.gradient() is None:
            return QBrush(self._lerp_color(self._track_brush.color(), self._on_brush.color(), t))

        # 渐变方向也插值，避免中途从垂直渐变突变成水平渐变
        gradient = QLinearGradient(
            QPointF(
                start0.x() + (start1.x() - start0.x()) * t,
                start0.y() + (start1.y() - start0.y()) * t,
            ),
            QPointF(
                final0.x() + (final1.x() - final0.x()) * t,
                final0.y() + (final1.y() - final0.y()) * t,
            ),
        )
        gradient.setCoordinateMode(QGradient.CoordinateMode.ObjectBoundingMode)

        # 在两侧色标位置的并集上逐点混合
        positions = sorted({pos for pos, _ in stops0} | {pos for pos, _ in stops1})
        for pos in positions:
            color = self._lerp_color(
                self._sample_stops(stops0, pos),
                self._sample_stops(stops1, pos),
                t,
            )
            gradient.setColorAt(pos, color)
        return QBrush(gradient)

    @Property(float)
    def offset(self) -> float:
        """手柄插值位置 0.0~1.0（动画驱动）。"""
        return self._offset

    @offset.setter
    def offset(self, value: float) -> None:
        self._offset = max(0.0, min(1.0, float(value)))
        self.update()

    @Property(QBrush)
    def trackBrush(self) -> QBrush:
        """关闭态轨道画刷（支持 QSS 纯色或 qlineargradient）。"""
        return self._track_brush

    @trackBrush.setter
    def trackBrush(self, value: QBrush | QColor | str) -> None:
        self._track_brush = self._qbrush(value)
        self.update()

    @Property(QBrush)
    def onBrush(self) -> QBrush:
        """开启态轨道画刷（支持 QSS 纯色或 qlineargradient）。"""
        return self._on_brush

    @onBrush.setter
    def onBrush(self, value: QBrush | QColor | str) -> None:
        self._on_brush = self._qbrush(value)
        self.update()

    @Property(QColor)
    def trackColor(self) -> QColor:
        """关闭态轨道代表色（兼容旧 QSS 的纯色写法）。"""
        return self._track_brush.color()

    @trackColor.setter
    def trackColor(self, value: QColor | str) -> None:
        self._track_brush = QBrush(self._qcolor(value))
        self.update()

    @Property(QColor)
    def onColor(self) -> QColor:
        """开启态轨道代表色（兼容旧 QSS 的纯色写法）。

        需要渐变时改用 ``onBrush``。
        """
        return self._on_brush.color()

    @onColor.setter
    def onColor(self, value: QColor | str) -> None:
        self._on_brush = QBrush(self._qcolor(value))
        self.update()

    @Property(QColor)
    def handleColor(self) -> QColor:
        """手柄颜色。"""
        return self._handle_color

    @handleColor.setter
    def handleColor(self, value: QColor | str) -> None:
        self._handle_color = self._qcolor(value)
        self.update()

    # ═══════════════════════════════════════════════════════
    # 公共 API
    # ═══════════════════════════════════════════════════════

    def isChecked(self) -> bool:
        """返回当前开关状态。"""
        return self._checked

    def setChecked(self, checked: bool) -> None:
        """程序化设置开关状态（不发射 ``toggled``）。

        Args:
            checked: 目标状态。
        """
        checked = bool(checked)
        if checked == self._checked:
            # 仍同步动画终点，避免外部强制重绘时位置不一致
            self._anim.stop()
            self._offset = 1.0 if checked else 0.0
            self.update()
            return
        self._checked = checked
        self._animate_to(1.0 if checked else 0.0)

    def toggle(self) -> None:
        """切换开关状态并发射 ``toggled``（仅在未被 signalsBlocked 时）。"""
        self._checked = not self._checked
        self._animate_to(1.0 if self._checked else 0.0)
        if not self.signalsBlocked():
            self.toggled.emit(self._checked)

    def sizeHint(self):
        """推荐尺寸。"""
        from PySide6.QtCore import QSize
        return QSize(self._W, self._H)

    # ═══════════════════════════════════════════════════════
    # 绘制
    # ═══════════════════════════════════════════════════════

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        """自绘：轨道 → 手柄。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        radius = h / 2.0

        # ── 轨道（纯色或渐变，关→开按 offset 插值）──
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._current_track_brush())
        painter.drawRoundedRect(QRectF(0, 0, w, h), radius, radius)

        # ── 手柄 ──
        handle_d = h - 2.0 * self._MARGIN
        travel = w - handle_d - 2.0 * self._MARGIN
        hx = self._MARGIN + travel * self._offset
        hy = self._MARGIN
        painter.setBrush(self._handle_color)
        painter.drawEllipse(QRectF(hx, hy, handle_d, handle_d))

    # ═══════════════════════════════════════════════════════
    # 交互
    # ═══════════════════════════════════════════════════════

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """点击释放时切换状态。"""
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.toggle()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        """空格 / 回车切换。"""
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.toggle()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        """忽略滚轮，避免滚动参数列表时误触。"""
        event.ignore()

    def _animate_to(self, target: float) -> None:
        """把手柄偏移动画到目标值。"""
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(target)
        self._anim.start()
