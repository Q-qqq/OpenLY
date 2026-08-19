"""通用可编辑列表控件 —— 纯显示+选中。

不内建增删改 UI。增删改由外部控制，通过 ``set_items()`` 刷新显示。

用法::

    widget = EditableListWidget()
    widget.set_items(["cat", "dog"], [QColor(255,0,0), QColor(0,255,0)])
    widget.item_selected.connect(lambda row: print(f"选中: {row}"))
    widget.select_item(0)  # 编程式选中
"""

from __future__ import annotations

from PySide6.QtCore import (
    QEvent, Qt, Signal, QPropertyAnimation, QEasingCurve,
)
from PySide6.QtGui import (
    QStandardItemModel, QStandardItem, QColor, QPainter, QPalette,
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QListView, QStyledItemDelegate,
    QStyle, QApplication, QAbstractItemView,
)

from openly.ui.widgets.geometry import generate_distinct_colors


# ═══════════════════════════════════════════════════════════
# _EditableListModel — 纯数据模型
# ═══════════════════════════════════════════════════════════

class _EditableListModel(QStandardItemModel):
    """纯数据模型 —— 存储名称和颜色，不支持拖放。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

    def set_items(
        self,
        names: list[str],
        colors: list[QColor],
        disabled_rows: set[int] = frozenset(),
    ) -> None:
        """替换全部数据。

        Args:
            names: 名称列表。
            colors: 颜色列表。
            disabled_rows: 禁用的行索引集合（清除 ``ItemIsEnabled`` 标志，
                对应条目不可点击选中、置灰显示）。
        """
        self.removeRows(0, self.rowCount())
        for i, name in enumerate(names):
            item = QStandardItem(name)
            if i < len(colors):
                item.setData(colors[i], Qt.ItemDataRole.UserRole)
            if i in disabled_rows:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.appendRow(item)

    def get_color(self, row: int) -> QColor | None:
        """获取指定行的颜色。"""
        item = self.item(row)
        if item:
            return item.data(Qt.ItemDataRole.UserRole)
        return None


# ═══════════════════════════════════════════════════════════
# _EditableListDelegate — 颜色块 + 序号 + 名称绘制
# ═══════════════════════════════════════════════════════════

class _EditableListDelegate(QStyledItemDelegate):
    """自定义绘制：左侧颜色块 + 序号 → 右侧名称。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.hover_row = -1

    def paint(self, painter: QPainter, option, index) -> None:
        if option.widget is not None and not option.rect.intersects(option.widget.viewport().rect()):
            return
        if not index.isValid():
            return

        row = index.row()
        painter.save()

        # 背景（含选中高亮）
        widget = option.widget
        style = widget.style() if widget else QApplication.style()
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        if not enabled:
            # 禁用行：清除选中/聚焦/悬停状态，避免画出高亮背景
            # （CE_ItemViewItem 不检查 ItemIsEnabled，需在此手动排除）
            option.state &= ~(
                QStyle.StateFlag.State_Selected
                | QStyle.StateFlag.State_HasFocus
                | QStyle.StateFlag.State_MouseOver
            )
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, widget)
        palette = option.palette

        # 颜色块（禁用条目置灰）
        color: QColor = index.data(Qt.ItemDataRole.UserRole) or QColor(128, 128, 128)
        if not enabled:
            color = color.darker(200)
        color_rect = option.rect.adjusted(5, 5, -option.rect.width() + 45, -5)
        painter.fillRect(color_rect, color)

        # 序号
        font = painter.font()
        font.setPointSize(12)
        painter.setFont(font)
        painter.setPen(Qt.GlobalColor.black)
        painter.drawText(
            color_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            str(row),
        )

        # 名称（禁用条目使用灰色文字）
        text_rect = option.rect.adjusted(50, 0, 0, 0)
        text_color = (
            palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
            if not enabled else palette.color(QPalette.ColorRole.Text)
        )
        painter.setPen(text_color)
        name = index.data(Qt.ItemDataRole.DisplayRole) or ""
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            name,
        )

        painter.restore()

    def sizeHint(self, option, _index):
        from PySide6.QtCore import QSize
        return QSize(150, 30)


# ═══════════════════════════════════════════════════════════
# EditableListWidget — 通用名称列表控件
# ═══════════════════════════════════════════════════════════

class EditableListWidget(QWidget):
    """通用名称列表控件 —— 纯显示+选中。

    功能：
    - 颜色块 + 序号 + 名称显示
    - 单击 / 双击选中
    - 编程式选中（select_item）
    - 滑动动画（可选）

    不内建增删改操作。增删改由外部通过 ``set_items()`` 刷新。
    """

    item_selected = Signal(int)         # 单击选中行
    item_double_clicked = Signal(int)   # 双击行

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._names: list[str] = []
        self._colors: list[QColor] = []
        self._disabled_rows: set[int] = set()
        self._fixed = False

        # ── 布局 ──
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # ── QListView ──
        self._list_view = QListView()
        self._model = _EditableListModel(self)
        self._list_view.setModel(self._model)
        layout.addWidget(self._list_view)

        # ── 委托 ──
        self._delegate = _EditableListDelegate(self)
        self._list_view.setItemDelegate(self._delegate)

        # ── 配置 ──
        self._list_view.setMaximumWidth(0)
        self._list_view.horizontalScrollBar().hide()
        self._list_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._list_view.installEventFilter(self)
        self._list_view.clicked.connect(self._on_clicked)
        self._list_view.doubleClicked.connect(self._on_double_clicked)

        # ── 动画 ──
        self._open_anim: QPropertyAnimation | None = None
        self._close_anim: QPropertyAnimation | None = None

    # ── 属性 ──

    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    def count(self) -> int:
        return len(self._names)

    @property
    def fixed(self) -> bool:
        """面板是否固定展开（鼠标离开不自动收起）。"""
        return self._fixed

    @fixed.setter
    def fixed(self, value: bool) -> None:
        self._fixed = value

    # ── 公共方法 ──

    def set_items(
        self,
        names: list[str],
        colors: list[QColor] | None = None,
        disabled_rows: set[int] | None = None,
    ) -> None:
        """设置全部条目。

        Args:
            names: 名称列表。
            colors: 颜色列表，长度应与 names 一致。为 None 时自动生成。
            disabled_rows: 禁用的行索引集合（不可选中、置灰显示）。
        """
        self._names = list(names)
        self._disabled_rows = set(disabled_rows or ())
        if colors is None or len(colors) < len(names):
            # 自动生成颜色
            n = max(len(names), 1)
            rgb_list = generate_distinct_colors(n)
            self._colors = [QColor(r, g, b) for r, g, b in rgb_list]
        else:
            self._colors = list(colors)
        self._model.set_items(self._names, self._colors, self._disabled_rows)
        # 填充后 QListView 的 currentIndex 默认落在第 0 行（可能是禁用行），
        # 移动到第一个可用行，避免高亮停在 background 上
        current = self._list_view.currentIndex()
        if not current.isValid() or current.row() in self._disabled_rows:
            for i in range(self._model.rowCount()):
                if i not in self._disabled_rows:
                    self._list_view.setCurrentIndex(self._model.index(i, 0))
                    break

    def select_item(self, row: int) -> None:
        """选中并滚动到指定行（禁用行忽略）。"""
        if row in self._disabled_rows:
            return
        index = self._model.index(row, 0)
        if index.isValid():
            self._list_view.setCurrentIndex(index)
            self._list_view.scrollTo(index, QListView.ScrollHint.PositionAtCenter)

    def toggle_panel(self, expand: bool) -> None:
        """展开或收起面板。

        Args:
            expand: True 展开面板（固定显示），False 收起面板。
        """
        if expand:
            self._fixed = True
            self._open()
        else:
            self._fixed = False
            self._close()

    def set_animated(self, enabled: bool, expanded_width: int = 170) -> None:
        """启用/禁用滑动动画。"""
        if enabled:
            self._list_view.setMaximumWidth(0)
        else:
            self._list_view.setMaximumWidth(expanded_width)

    # ── 内部槽 ──

    def _on_clicked(self, index) -> None:
        if index.isValid():
            self.item_selected.emit(index.row())

    def _on_double_clicked(self, index) -> None:
        if index.isValid():
            self.item_double_clicked.emit(index.row())

    # ── 动画 ──

    def _open(self) -> None:
        self._open_anim = QPropertyAnimation(
            self._list_view, b"maximumWidth", self
        )
        self._open_anim.setStartValue(self._list_view.maximumWidth())
        self._open_anim.setEndValue(170)
        self._open_anim.setDuration(500)
        self._open_anim.setEasingCurve(QEasingCurve.Type.OutCirc)
        self._open_anim.finished.connect(lambda: setattr(self, '_open_anim', None))
        self._open_anim.start()

    def _close(self) -> None:
        if self._fixed:
            return
        self._close_anim = QPropertyAnimation(
            self._list_view, b"maximumWidth", self
        )
        self._close_anim.setStartValue(self._list_view.maximumWidth())
        self._close_anim.setEndValue(0)
        self._close_anim.setDuration(200)
        self._close_anim.setEasingCurve(QEasingCurve.Type.OutCirc)
        self._close_anim.finished.connect(lambda: setattr(self, '_close_anim', None))
        self._close_anim.start()

    # ── EventFilter ──

    def eventFilter(self, obj, event) -> bool:
        if (
            obj == self._list_view
            and event.type() == QEvent.Type.Leave
            and self._list_view.maximumWidth() > 120
        ):
            active_popup = QApplication.activePopupWidget()
            if active_popup is None:
                self._close()
        return super().eventFilter(obj, event)
