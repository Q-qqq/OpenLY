"""实验列表委托 —— 自定义绘制 + 行内重命名编辑器。

从 ``APP.Ops.experiments.ExperimentsDelegate`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QSize, QModelIndex, QRect
from PySide6.QtGui import QPen, QFont, QColor, QPalette
from PySide6.QtWidgets import (
    QStyledItemDelegate, QStyle, QApplication,
    QLineEdit, QStyleOptionViewItem,
)


class ExperimentDelegate(QStyledItemDelegate):
    """实验列表项自定义委托。

    每个列表项显示：
    - 左侧：实验名称（粗体）。
    - 右侧：任务类型（小号字体）。
    - 选中/悬停时高亮边框。
    - 双击行内重命名编辑器。
    """

    def paint(
        self,
        painter,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        """绘制单个列表项。

        绘制顺序：
        1. 系统风格背景（支持主题）。
        2. 边框（选中/悬停时使用调色板 Text 颜色）。
        3. 实验名称（左对齐、粗体）。
        """
        style = option.widget.style() if option.widget else QApplication.style()
        palette = option.palette
        # 列表失焦后 Qt 会清掉 State_Active，Inactive 组的 Highlight 与背景接近，
        # 选中边框和背景会一起看不见。选中项始终按 Active 调色板绘制。
        if option.state & QStyle.StateFlag.State_Selected:
            option.state |= QStyle.StateFlag.State_Active
            palette.setCurrentColorGroup(QPalette.ColorGroup.Active)
            option.palette = palette
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, option, painter, option.widget)

        # ── 边框 ──
        if option.state & QStyle.StateFlag.State_Selected:
            border_color = palette.color(QPalette.ColorRole.Highlight)
        elif option.state & QStyle.StateFlag.State_MouseOver:
            border_color = palette.color(QPalette.ColorRole.Highlight).lighter(130)
        else:
            border_color = palette.color(QPalette.ColorRole.Mid)
        painter.setPen(QPen(border_color, 1))
        painter.drawRect(option.rect.adjusted(1, 1, -1, -1))

        # ── 实验名称（左对齐、粗体） ──
        text_color = palette.color(QPalette.ColorRole.Text)
        painter.setPen(text_color)

        name_font = QFont(painter.font())
        name_font.setBold(True)
        name_font.setPointSize(10)
        painter.setFont(name_font)

        name_text = index.data(Qt.ItemDataRole.DisplayRole) or ""
        name_rect = QRect(
            option.rect.left() + 10,
            option.rect.top() + 5,
            option.rect.width() - 20,
            option.rect.height() - 10,
        )
        painter.drawText(
            name_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            name_text,
        )

    def sizeHint(
        self,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> QSize:
        """返回列表项的推荐尺寸。"""
        return QSize(100, 35)

    # ── 行内重命名编辑器 ──

    def createEditor(
        self,
        parent,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ):
        """创建重命名编辑器（无边框 QLineEdit）。"""
        line_edit = QLineEdit(parent)
        line_edit.setStyleSheet("QLineEdit { border: none; }")
        return line_edit

    def setEditorData(self, editor: QLineEdit, index: QModelIndex) -> None:
        """将当前实验名称填入编辑器。"""
        value = index.model().data(index, Qt.ItemDataRole.DisplayRole)
        editor.setText(value)
        editor.selectAll()

    def setModelData(
        self,
        editor: QLineEdit,
        model,
        index: QModelIndex,
    ) -> None:
        """将编辑器文本保存到 Model。"""
        model.setData(index, editor.text())

    def updateEditorGeometry(
        self,
        editor: QLineEdit,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> None:
        """调整编辑器几何位置。"""
        editor.setGeometry(
            QRect(
                option.rect.left() + 10,
                option.rect.top() + 5,
                option.rect.width() - 20,
                option.rect.height() - 10,
            )
        )
