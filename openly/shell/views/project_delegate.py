"""项目列表项委托 —— 路径 + 右下角任务类型徽章。

背景、选中与悬停效果仍交给主题 QSS（``CE_ItemViewItem``）绘制，
文字与徽章颜色全部取自 ``QStyleOptionViewItem.palette``，因此
technology / cute 等不同主题下自动适配，不硬编码具体配色。
"""

from __future__ import annotations

from PySide6.QtCore import QModelIndex, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QApplication,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

# 任务显示文本（View 写入，delegate 只负责绘制；UserRole 已用于存路径）
TASK_TEXT_ROLE = Qt.ItemDataRole.UserRole + 1

_ITEM_HEIGHT = 68
_PATH_PADDING_X = 14
_PATH_PADDING_TOP = 8
_BADGE_MARGIN = 10
_BADGE_PADDING_X = 8
_BADGE_PADDING_Y = 2
_BADGE_RADIUS = 4


class ProjectDelegate(QStyledItemDelegate):
    """项目列表项委托。

    每个列表项分两层绘制：

    - 第一行左侧：项目路径（超长时中间省略，保留盘符与项目名）。
    - 第二行右下角：任务类型徽章；路径失效的条目改为「路径不存在」。
    """

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        """绘制单个列表项。

        Args:
            painter: 绘制上下文。
            option: 绘制选项（含矩形、状态与调色板）。
            index: 数据模型索引。
        """
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)

        # 文本自行排版，基类只负责按主题绘制背景 / 选中 / 悬停
        opt.text = ""
        enabled = bool(opt.state & QStyle.StateFlag.State_Enabled)
        if not enabled:
            # CE_ItemViewItem 不检查 ItemIsEnabled，禁用项不应画出高亮背景
            opt.state &= ~(
                QStyle.StateFlag.State_Selected
                | QStyle.StateFlag.State_HasFocus
                | QStyle.StateFlag.State_MouseOver
            )

        style = opt.widget.style() if opt.widget else QApplication.style()
        painter.save()
        try:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

            path_color = self._path_color(opt, enabled)
            path_text = index.data(Qt.ItemDataRole.DisplayRole) or ""
            if not enabled:
                path_text = f"{path_text}（路径不存在）"
            self._draw_path(painter, opt, path_text, path_color)

            task_text = index.data(TASK_TEXT_ROLE) or ""
            if task_text:
                self._draw_badge(painter, opt, task_text, path_color)
        finally:
            painter.restore()

    def sizeHint(self, option, index) -> QSize:
        """列表项固定高度，宽度由视图拉伸。"""
        return QSize(240, _ITEM_HEIGHT)

    # ── 绘制辅助 ──────────────────────────────────────

    @staticmethod
    def _path_color(opt: QStyleOptionViewItem, enabled: bool) -> QColor:
        """按状态取主文本颜色（禁用 / 选中 / 普通）。"""
        if not enabled:
            return opt.palette.color(
                QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text
            )
        if opt.state & QStyle.StateFlag.State_Selected:
            return opt.palette.color(QPalette.ColorRole.HighlightedText)
        return opt.palette.color(QPalette.ColorRole.Text)

    @staticmethod
    def _draw_path(
        painter: QPainter,
        opt: QStyleOptionViewItem,
        text: str,
        color: QColor,
    ) -> None:
        """绘制第一行路径文本。"""
        font = QFont(opt.font)
        fm = QFontMetrics(font)
        rect = QRect(
            opt.rect.left() + _PATH_PADDING_X,
            opt.rect.top() + _PATH_PADDING_TOP,
            max(0, opt.rect.width() - 2 * _PATH_PADDING_X),
            fm.height(),
        )

        painter.setFont(font)
        painter.setPen(color)
        elided = fm.elidedText(text, Qt.TextElideMode.ElideMiddle, rect.width())
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided,
        )

    @staticmethod
    def _draw_badge(
        painter: QPainter,
        opt: QStyleOptionViewItem,
        text: str,
        color: QColor,
    ) -> None:
        """在右下角绘制任务类型徽章。

        徽章底色、描边和文字都由主题前景色派生（半透明叠加），
        深色与浅色主题下都能保持可读。

        Args:
            painter: 绘制上下文。
            opt: 绘制选项。
            text: 徽章文字。
            color: 当前状态的主题前景色。
        """
        font = QFont(opt.font)
        font.setPointSizeF(max(8.0, font.pointSizeF() - 3))
        font.setBold(False)
        fm = QFontMetrics(font)

        max_width = max(0, opt.rect.width() - 2 * _BADGE_MARGIN)
        text_width = fm.horizontalAdvance(text)
        width = min(text_width + 2 * _BADGE_PADDING_X, max_width)
        height = fm.height() + 2 * _BADGE_PADDING_Y
        rect = QRect(
            opt.rect.right() - _BADGE_MARGIN - width + 1,
            opt.rect.bottom() - _BADGE_MARGIN - height + 1,
            width,
            height,
        )

        fill = QColor(color)
        fill.setAlpha(28)
        border = QColor(color)
        border.setAlpha(90)

        painter.setPen(QPen(border, 1))
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, _BADGE_RADIUS, _BADGE_RADIUS)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(color)
        painter.setFont(font)
        elided = fm.elidedText(
            text, Qt.TextElideMode.ElideRight, max(0, width - 2 * _BADGE_PADDING_X)
        )
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, elided)
