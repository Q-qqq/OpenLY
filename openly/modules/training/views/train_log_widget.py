"""终端风格训练日志控件 —— QPainter 自绘 CRT 终端界面。

模拟复古终端监视器外观：暗色背景、扫描线纹理、
按日志级别着色、底部闪烁光标。

视觉效果::

    ┌─ 训练日志 ──────────────────────────────▾─┐
    │ 16:23:45 [INFO]  训练开始 task=detect     │ ← #00f3e6 青
    │ 16:23:46 [INFO]  Epoch 1/100 开始        │
    │ 16:24:12 [WARN]  验证集未找到，跳过验证    │ ← #ffa500 橙
    │ 16:24:30 [ERROR] 模型保存失败 disk full   │ ← #ff355e 红
    │ 16:25:00 [METRIC] loss=0.0234 mAP=0.623  │ ← #00ff9d 绿
    │ ...                                       │
    │ > _                                       │ ← 闪烁光标
    └───────────────────────────────────────────┘
"""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Property, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import QWidget


class TrainLogWidget(QWidget):
    """终端风格训练日志控件，QPainter 自绘。

    特性：
    - 暗色终端背景 + CRT 扫描线纹理
    - 按日志级别着色（INFO=青, WARN=橙, ERROR=红, METRIC=绿, DEBUG=灰）
    - 顶部标题栏（绿色圆点 + 标题文字）
    - 底部闪烁光标 ``> _``
    - 自动滚动到最新行
    - 最大保留 500 行
    """

    MAX_LINES = 500
    LINE_HEIGHT = 18
    HEADER_HEIGHT = 26
    FOOTER_HEIGHT = 22

    # ── 日志级别默认配色 ──
    DEFAULT_LEVEL_COLORS: dict[str, QColor] = {
        "INFO": QColor(0, 243, 230),
        "WARNING": QColor(255, 165, 0),
        "ERROR": QColor(255, 53, 94),
        "METRIC": QColor(0, 255, 157),
        "DEBUG": QColor(136, 136, 136),
        "CRITICAL": QColor(255, 53, 94),
    }

    # ── 级别显示名缩写 ──
    LEVEL_LABELS: dict[str, str] = {
        "INFO": "INFO",
        "WARNING": "WARN",
        "ERROR": "ERROR",
        "METRIC": "METRIC",
        "DEBUG": "DEBUG",
        "CRITICAL": "CRIT",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        """初始化终端日志控件。

        Args:
            parent: 父控件。
        """
        super().__init__(parent)
        self.setMinimumHeight(120)

        # ── 内部状态 ──
        self._lines: list[tuple[str, str, str]] = []  # (timestamp, level, message)
        self._cursor_visible = True

        # ── 字体 ──
        self._log_font = QFont("Consolas", 9)
        self._header_font = QFont("Consolas", 9, QFont.Weight.Bold)

        # ── 背景色 ──
        self._bg_color = QColor(10, 14, 23)
        self._header_bg = QColor(12, 18, 30)

        # ── 日志级别颜色（可由 QSS qproperty-* 覆写） ──
        self._info_color = QColor(self.DEFAULT_LEVEL_COLORS["INFO"])
        self._warn_color = QColor(self.DEFAULT_LEVEL_COLORS["WARNING"])
        self._error_color = QColor(self.DEFAULT_LEVEL_COLORS["ERROR"])
        self._metric_color = QColor(self.DEFAULT_LEVEL_COLORS["METRIC"])
        self._debug_color = QColor(self.DEFAULT_LEVEL_COLORS["DEBUG"])
        self._cursor_color = QColor(0, 243, 230)       # 闪烁光标色
        self._scanline_color = QColor(0, 243, 230, 8)  # 扫描线色
        self._header_accent = QColor(0, 255, 157)      # 标题栏绿色圆点

        # ── 运行时级别 → 颜色查找表 ──
        self._level_colors: dict[str, QColor] = {}
        self._rebuild_level_colors()

        # ── 光标闪烁定时器 ──
        self._cursor_timer = QTimer(self)
        self._cursor_timer.timeout.connect(self._toggle_cursor)
        self._cursor_timer.start(530)  # 经典终端闪烁间隔

    # ═══════════════════════════════════════════════════════
    # QSS 可设置的颜色属性（qproperty-* 语法）
    # ═══════════════════════════════════════════════════════

    @Property(QColor)
    def infoColor(self) -> QColor:
        """INFO 级别日志颜色（可由 QSS 覆写）。"""
        return self._info_color

    @infoColor.setter
    def infoColor(self, color: QColor) -> None:
        self._info_color = QColor(color)
        self._rebuild_level_colors()

    @Property(QColor)
    def warnColor(self) -> QColor:
        """WARNING 级别日志颜色。"""
        return self._warn_color

    @warnColor.setter
    def warnColor(self, color: QColor) -> None:
        self._warn_color = QColor(color)
        self._rebuild_level_colors()

    @Property(QColor)
    def errorColor(self) -> QColor:
        """ERROR / CRITICAL 级别日志颜色。"""
        return self._error_color

    @errorColor.setter
    def errorColor(self, color: QColor) -> None:
        self._error_color = QColor(color)
        self._rebuild_level_colors()

    @Property(QColor)
    def metricColor(self) -> QColor:
        """METRIC 级别日志颜色。"""
        return self._metric_color

    @metricColor.setter
    def metricColor(self, color: QColor) -> None:
        self._metric_color = QColor(color)
        self._rebuild_level_colors()

    @Property(QColor)
    def debugColor(self) -> QColor:
        """DEBUG 级别日志颜色。"""
        return self._debug_color

    @debugColor.setter
    def debugColor(self, color: QColor) -> None:
        self._debug_color = QColor(color)
        self._rebuild_level_colors()

    @Property(QColor)
    def cursorColor(self) -> QColor:
        """闪烁光标颜色。"""
        return self._cursor_color

    @cursorColor.setter
    def cursorColor(self, color: QColor) -> None:
        self._cursor_color = QColor(color)

    @Property(QColor)
    def scanlineColor(self) -> QColor:
        """CRT 扫描线颜色。"""
        return self._scanline_color

    @scanlineColor.setter
    def scanlineColor(self, color: QColor) -> None:
        self._scanline_color = QColor(color)

    @Property(QColor)
    def headerAccentColor(self) -> QColor:
        """标题栏绿色圆点颜色。"""
        return self._header_accent

    @headerAccentColor.setter
    def headerAccentColor(self, color: QColor) -> None:
        self._header_accent = QColor(color)

    # ═══════════════════════════════════════════════════════
    # 颜色工具
    # ═══════════════════════════════════════════════════════

    def _rebuild_level_colors(self) -> None:
        """从各属性色重建级别 → 颜色查找表。"""
        self._level_colors = {
            "INFO": self._info_color,
            "WARNING": self._warn_color,
            "ERROR": self._error_color,
            "CRITICAL": self._error_color,
            "METRIC": self._metric_color,
            "DEBUG": self._debug_color,
        }
        self.update()

    # ═══════════════════════════════════════════════════════
    # 公开 API
    # ═══════════════════════════════════════════════════════

    def append(self, level: str, message: str) -> None:
        """追加日志行并刷新显示。

        Args:
            level: 日志级别（INFO / WARNING / ERROR / METRIC / DEBUG）。
            message: 日志消息文本。
        """
        ts = datetime.now().strftime("%H:%M:%S")
        self._lines.append((ts, level.upper(), message))
        if len(self._lines) > self.MAX_LINES:
            self._lines = self._lines[-self.MAX_LINES:]
        self.update()

    def clear(self) -> None:
        """清空所有日志行。"""
        self._lines.clear()
        self.update()

    # ═══════════════════════════════════════════════════════
    # 绘制入口
    # ═══════════════════════════════════════════════════════

    def paintEvent(self, event) -> None:
        """QPainter 绘制终端界面。"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()

        # ── 背景 ──
        painter.fillRect(0, 0, w, h, self._bg_color)

        # ── 扫描线纹理 ──
        self._draw_scanlines(painter, w, h)

        # ── 顶部标题栏 ──
        self._draw_header(painter, w)

        # ── 日志行 ──
        self._draw_log_lines(painter, w, h)

        # ── 底部光标 ──
        self._draw_cursor(painter, w, h)

    # ═══════════════════════════════════════════════════════
    # 子绘制方法
    # ═══════════════════════════════════════════════════════

    def _draw_scanlines(self, painter: QPainter, w: int, h: int) -> None:
        """绘制 CRT 扫描线纹理（半透明横线）。

        Args:
            painter: QPainter 实例。
            w: 控件宽度。
            h: 控件高度。
        """
        painter.setPen(QPen(self._scanline_color, 1))
        for y in range(0, h, 3):
            painter.drawLine(0, y, w, y)

    def _draw_header(self, painter: QPainter, w: int) -> None:
        """绘制顶部标题栏。

        Args:
            painter: QPainter 实例。
            w: 控件宽度。
        """
        header_rect = QRectF(0, 0, w, self.HEADER_HEIGHT)

        # ── 标题栏背景渐变 ──
        header_gradient = QLinearGradient(0, 0, 0, self.HEADER_HEIGHT)
        header_gradient.setColorAt(0, self._header_bg)
        header_gradient.setColorAt(1, self._bg_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(header_gradient))
        painter.drawRect(header_rect)

        # ── 底部分隔线 ──
        sep_line = QColor(self._scanline_color)
        sep_line.setAlpha(40)
        painter.setPen(QPen(sep_line, 1))
        painter.drawLine(0, self.HEADER_HEIGHT, w, self.HEADER_HEIGHT)

        # ── 绿色圆点（状态指示） ──
        dot_x, dot_y = 10, 13
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self._header_accent))
        painter.drawEllipse(dot_x, dot_y, 6, 6)

        # ── 标题文字 ──
        painter.setPen(self._info_color)
        painter.setFont(self._header_font)
        painter.drawText(dot_x + 14, 18, "训练日志")

    def _draw_log_lines(self, painter: QPainter, w: int, h: int) -> None:
        """绘制日志行区域。

        Args:
            painter: QPainter 实例。
            w: 控件宽度。
            h: 控件高度。
        """
        body_top = self.HEADER_HEIGHT
        body_bottom = h - self.FOOTER_HEIGHT
        visible_lines = max(1, (body_bottom - body_top) // self.LINE_HEIGHT)

        if not self._lines:
            return

        start = max(0, len(self._lines) - visible_lines)
        painter.setFont(self._log_font)

        for i, (ts, level, msg) in enumerate(self._lines[start:]):
            y = body_top + (i + 1) * self.LINE_HEIGHT
            if y > body_bottom:
                break

            # ── 时间戳 ──
            painter.setPen(QColor(100, 100, 100))
            painter.drawText(8, y, ts)

            # ── 级别标签 ──
            level_label = self.LEVEL_LABELS.get(level, level)
            color = self._level_colors.get(level, self._level_colors.get("INFO", QColor(0, 243, 230)))
            painter.setPen(color)
            level_text = f"[{level_label:6s}]"
            painter.drawText(72, y, level_text)

            # ── 消息内容 ──
            msg_x = 136
            available_w = w - msg_x - 8
            # 简单截断，QPainter.drawText 不会自动换行
            elided = self._elide_text(painter, msg, available_w)
            painter.drawText(msg_x, y, elided)

    def _draw_cursor(self, painter: QPainter, w: int, h: int) -> None:
        """绘制底部闪烁光标。

        Args:
            painter: QPainter 实例。
            w: 控件宽度。
            h: 控件高度。
        """
        if self._cursor_visible:
            cursor_y = h - self.FOOTER_HEIGHT + 16
            painter.setPen(self._cursor_color)
            painter.setFont(self._log_font)
            painter.drawText(8, cursor_y, "> _")

        # ── 顶部分隔线（光标行上边界） ──
        sep_y = h - self.FOOTER_HEIGHT
        sep_c = QColor(self._cursor_color)
        sep_c.setAlpha(25)
        painter.setPen(QPen(sep_c, 1))
        painter.drawLine(0, sep_y, w, sep_y)

    # ═══════════════════════════════════════════════════════
    # 工具方法
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _elide_text(painter: QPainter, text: str, max_width: int) -> str:
        """截断文本使其适应指定宽度。

        Args:
            painter: QPainter 实例（已设置字体）。
            text: 原始文本。
            max_width: 最大像素宽度。

        Returns:
            截断后的文本，超出部分用 "…" 替代。
        """
        metrics = painter.fontMetrics()
        if metrics.horizontalAdvance(text) <= max_width:
            return text
        # 二分查找最佳截断位置
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if metrics.horizontalAdvance(text[:mid] + "…") <= max_width:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo] + "…"

    def _toggle_cursor(self) -> None:
        """切换光标可见状态。"""
        self._cursor_visible = not self._cursor_visible
        self.update()
