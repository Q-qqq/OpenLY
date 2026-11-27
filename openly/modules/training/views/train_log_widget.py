"""终端风格训练日志控件 —— QPainter 自绘 CRT 终端界面。

模拟复古终端监视器外观：暗色背景、扫描线纹理、
按日志级别着色、底部闪烁光标。

视觉效果::

    ┌─ 训练日志 ──────────────────────────────▾─┐
    │ 训练开始 task=detect                      │ ← #00f3e6 青
    │ Epoch 1/100 开始                         │
    │ 验证集未找到，跳过验证                     │ ← #ffa500 橙
    │ 模型保存失败 disk full                    │ ← #ff355e 红
    │ loss=0.0234 mAP=0.623                    │ ← #00ff9d 绿
    │ ...                                       │
    │ > _                                       │ ← 闪烁光标
    └───────────────────────────────────────────┘
"""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Property, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import QWidget


class TrainLogWidget(QWidget):
    """终端风格训练日志控件，QPainter 自绘。

    特性：
    - 暗色终端背景 + CRT 扫描线纹理
    - 按日志级别着色（INFO=青, WARN=橙, ERROR=红, METRIC=绿, DEBUG=灰）
    - 底部闪烁光标 ``> _``
    - 超长消息自动折行
    - 鼠标滚轮滚动查看历史，新日志到来自动滚到底部
    - 最大保留 500 行
    """

    MAX_LINES = 500
    LINE_HEIGHT = 18
    FOOTER_HEIGHT = 22

    # ── 信号 ──
    log_appended = Signal(str, str, str)  # (timestamp, level, message)
    log_replaced = Signal(str, str, str)  # 就地替换最后一条进度行

    # ── 日志级别默认配色 ──
    DEFAULT_LEVEL_COLORS: dict[str, QColor] = {
        "INFO": QColor(0, 243, 230),
        "WARNING": QColor(255, 165, 0),
        "ERROR": QColor(255, 53, 94),
        "METRIC": QColor(0, 255, 157),
        "PROGRESS": QColor(0, 255, 157),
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
        self.setMinimumHeight(200)  # 给日志区域更多垂直空间
        self.setMouseTracking(True)  # 启用鼠标追踪，用于 hover 显示完整消息

        # ── 内部状态 ──
        self._lines: list[tuple[str, str, str]] = []  # (timestamp, level, message)
        self._entry_rects: list[tuple[int, int, str]] = []  # (top, bottom, raw_message)
        self._scroll_offset: int = 0  # 向上滚动的物理行数（0=底部）
        self._cursor_visible = True

        # ── 字体 ──
        self._log_font = QFont("Consolas", 9)

        # ── 背景色 ──
        self._bg_color = QColor(10, 14, 23)

        # ── 日志级别颜色（可由 QSS qproperty-* 覆写） ──
        self._info_color = QColor(self.DEFAULT_LEVEL_COLORS["INFO"])
        self._warn_color = QColor(self.DEFAULT_LEVEL_COLORS["WARNING"])
        self._error_color = QColor(self.DEFAULT_LEVEL_COLORS["ERROR"])
        self._metric_color = QColor(self.DEFAULT_LEVEL_COLORS["METRIC"])
        self._debug_color = QColor(self.DEFAULT_LEVEL_COLORS["DEBUG"])
        self._cursor_color = QColor(0, 243, 230)       # 闪烁光标色
        self._scanline_color = QColor(0, 243, 230, 8)  # 扫描线色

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
            "PROGRESS": self._metric_color,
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
        level_upper = level.upper()
        self._lines.append((ts, level_upper, message))
        if len(self._lines) > self.MAX_LINES:
            self._lines = self._lines[-self.MAX_LINES:]
        self._scroll_offset = 0  # 新日志到来自动滚到底部
        self.log_appended.emit(ts, level_upper, message)  # 通知弹窗实时更新
        self.update()

    def update_progress(self, message: str, *, done: bool = False) -> None:
        """就地更新最后一条进度；结束后定格为普通指标行。

        最后一行不是进行中的进度时新开一行，避免盖掉穿插进来的其他日志。

        Args:
            message: 当前进度文本。
            done: 为 True 时把该行定格，下一条进度会另起一行。
        """
        level = "METRIC" if done else "PROGRESS"
        if self._lines and self._lines[-1][1] == "PROGRESS":
            ts = self._lines[-1][0]
            self._lines[-1] = (ts, level, message)
            self.log_replaced.emit(ts, level, message)
        else:
            ts = datetime.now().strftime("%H:%M:%S")
            self._lines.append((ts, level, message))
            if len(self._lines) > self.MAX_LINES:
                self._lines = self._lines[-self.MAX_LINES:]
            self.log_appended.emit(ts, level, message)
        self._scroll_offset = 0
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

    def _draw_log_lines(self, painter: QPainter, w: int, h: int) -> None:
        """绘制日志行区域，支持自动换行和滚轮滚动。

        从底部向上逐条收集可见行，超长消息自动折行，
        续行缩进显示以区分不同条目。
        ``_scroll_offset`` 控制向上滚动的物理行数。

        Args:
            painter: QPainter 实例。
            w: 控件宽度。
            h: 控件高度。
        """
        body_top = 0
        body_bottom = h - self.FOOTER_HEIGHT

        if not self._lines:
            self._entry_rects.clear()
            return

        painter.setFont(self._log_font)
        metrics = painter.fontMetrics()

        # ── 布局常量 ──
        msg_x = 8         # 消息起始 x（不显示时间戳，从左侧直接排）
        msg_w = max(60, w - msg_x - 8)  # 消息可用宽度
        cont_indent = 16  # 续行缩进

        # ── 从下往上收集可见的物理行，跳过 _scroll_offset 行 ──
        visible: list[tuple[int, str, str, bool]] = []
        entry_rects: list[tuple[int, int, str]] = []
        y = body_bottom - self.LINE_HEIGHT
        skip = self._scroll_offset
        total_lines = 0  # 用于 clamp _scroll_offset

        for _ts, level, msg in reversed(self._lines):
            wrapped = self._wrap_text(metrics, msg, msg_w)
            wlen = len(wrapped)
            total_lines += wlen

            # 跳过滚轮偏移的行
            if skip > 0:
                if skip >= wlen:
                    skip -= wlen
                    continue
                wrapped = wrapped[:wlen - skip]
                wlen = len(wrapped)
                skip = 0

            entry_top = y - (wlen - 1) * self.LINE_HEIGHT
            prev_count = len(visible)

            for wi in range(wlen - 1, -1, -1):
                if y < body_top:
                    break
                visible.append((
                    y,
                    level,
                    wrapped[wi],
                    wi > 0,  # is_cont
                ))
                y -= self.LINE_HEIGHT

            # 记录当前 entry 的 y 范围（用于 hover tooltip）
            if len(visible) > prev_count:
                entry_bottom = visible[prev_count][0] + self.LINE_HEIGHT
                entry_rects.append((
                    max(body_top, entry_top),
                    min(body_bottom, entry_bottom),
                    msg,
                ))

            if y < body_top:
                break

        # clamp 滚动偏移
        max_scroll = max(0, total_lines - max(1, (body_bottom - body_top) // self.LINE_HEIGHT))
        if self._scroll_offset > max_scroll:
            self._scroll_offset = max_scroll

        self._entry_rects = list(reversed(entry_rects))

        # ── 从上往下绘制 ──
        for y, level, text, is_cont in reversed(visible):
            color = self._level_colors.get(
                level,
                self._level_colors.get("INFO", QColor(0, 243, 230)),
            )

            # 消息内容（仅用颜色区分级别，续行缩进）
            painter.setPen(color)
            if not is_cont:
                draw_x = msg_x
            elif text and text[0] == ' ':
                draw_x = msg_x  # 固定宽度文本自带空格对齐，不加额外缩进
            else:
                draw_x = msg_x + cont_indent  # 自然语言续行加缩进区分
            painter.drawText(draw_x, y, text)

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
    # 文本换行
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _wrap_text(
        metrics, text: str, max_width: int,
    ) -> list[str]:
        """按像素宽度自动换行，保留原有换行符。

        先按 ``\\n`` 切分段落，每个段落独立处理换行。
        不含换行符的短文本直接返回，长文本委托 ``_wrap_single_line``。

        Args:
            metrics: QFontMetrics 实例。
            text: 原始文本（可能包含 ``\\n``）。
            max_width: 最大像素宽度。

        Returns:
            换行后的文本行列表。
        """
        if not text:
            return [""]

        result: list[str] = []
        for paragraph in text.split('\n'):
            if not paragraph:
                result.append("")
                continue
            if metrics.horizontalAdvance(paragraph) <= max_width:
                result.append(paragraph)
            else:
                result.extend(
                    TrainLogWidget._wrap_single_line(metrics, paragraph, max_width),
                )
        return result

    @staticmethod
    def _wrap_single_line(
        metrics, text: str, max_width: int,
    ) -> list[str]:
        """对不含换行符的长文本按像素宽度断行，优先在空格处断开。

        Args:
            metrics: QFontMetrics 实例。
            text: 单行文本（不含 ``\\n``）。
            max_width: 最大像素宽度。

        Returns:
            换行后的文本行列表。
        """
        lines: list[str] = []
        start = 0
        while start < len(text):
            # 找最后一个在宽度内的字符位置
            end = start + 1
            while end <= len(text) and metrics.horizontalAdvance(text[start:end]) <= max_width:
                end += 1
            end -= 1
            if end <= start:
                end = start + 1  # 至少显示一个字符

            # 尝试在空格处断行（不在行首且非极端情况）
            break_at = end
            if end < len(text):
                space = text.rfind(' ', start, end)
                if space > start:
                    break_at = space  # 断在空格之前，空格留给续行保留列对齐

            lines.append(text[start:break_at].rstrip())
            start = break_at
            # 不跳过后续空格 —— 固定宽度格式的多空格是列对齐标记，不能吃掉

        return lines

    # ═══════════════════════════════════════════════════════
    # 鼠标交互
    # ═══════════════════════════════════════════════════════

    def mouseMoveEvent(self, event) -> None:
        """鼠标悬停时显示当前日志行的完整消息 tooltip。"""
        y = event.position().y()
        for top, bottom, msg in self._entry_rects:
            if top <= y < bottom:
                if msg != self.toolTip():
                    self.setToolTip(msg)
                return
        self.setToolTip("")

    def mouseDoubleClickEvent(self, event) -> None:
        """双击打开独立日志详情窗口（实时同步新日志）。"""
        from openly.modules.training.views.log_detail_dialog import LogDetailDialog
        dialog = LogDetailDialog(self, self.window())
        dialog.show()

    def wheelEvent(self, event) -> None:
        """滚轮滚动日志历史，每次滚动 3 行。"""
        delta = event.angleDelta().y()
        self._scroll_offset = max(0, self._scroll_offset + delta // 40)
        self.update()

    def _toggle_cursor(self) -> None:
        """切换光标可见状态。"""
        self._cursor_visible = not self._cursor_visible
        self.update()
