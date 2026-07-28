"""可折叠分组框和滚轮事件过滤器。

- ``CollapsibleBox`` — 点击标题栏折叠/展开内容区域的通用控件
- ``WheelEventFilter`` — 禁用 QSpinBox / QDoubleSpinBox / QComboBox 滚轮事件
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)


# ═══════════════════════════════════════════════════════════════
# WheelEventFilter
# ═══════════════════════════════════════════════════════════════

class WheelEventFilter(QObject):
    """事件过滤器，用于禁用控件的滚轮事件。

    防止用户在滚动参数列表时意外修改 QSpinBox / QDoubleSpinBox / QComboBox 的值。
    """

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Wheel:
            return True  # 阻止滚轮事件
        return super().eventFilter(obj, event)


# ═══════════════════════════════════════════════════════════════
# CollapsibleBox
# ═══════════════════════════════════════════════════════════════

class CollapsibleBox(QWidget):
    """可折叠的分组框，替代 QGroupBox。

    点击标题栏切换内容区域的展开/折叠，标题前有 ▾/▸ 三角指示符。
    样式通过 QSS ``QPushButton#CollapsibleTitle`` 控制。

    使用示例::

        box = CollapsibleBox(title="超参数")
        box.content_layout().addWidget(some_widget)
        layout.addWidget(box)
    """

    toggled = Signal(bool)

    def __init__(self, title: str = "", collapsed: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._title = title
        self._collapsed = collapsed

        # ── 整体布局 ──
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── 标题栏按钮 ──
        self._title_btn = QPushButton()
        self._title_btn.setObjectName("CollapsibleTitle")
        self._title_btn.setCheckable(True)
        self._title_btn.setChecked(not collapsed)
        self._title_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._update_title_text()
        self._title_btn.toggled.connect(self._on_toggled)

        # ── 内容区 ──
        self._content = QWidget()
        self._content.setVisible(not collapsed)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 4, 8, 4)
        self._content_layout.setSpacing(4)

        main_layout.addWidget(self._title_btn)
        main_layout.addWidget(self._content)

    def _update_title_text(self) -> None:
        arrow = "▸" if self._collapsed else "▾"
        self._title_btn.setText(f"  {arrow}  {self._title}")

    def _on_toggled(self, checked: bool) -> None:
        self._collapsed = not checked
        self._content.setVisible(checked)
        self._update_title_text()
        self.toggled.emit(checked)

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    @collapsed.setter
    def collapsed(self, value: bool) -> None:
        if value != self._collapsed:
            self._title_btn.setChecked(not value)

    def content_layout(self) -> QVBoxLayout:
        """返回内容区的 QVBoxLayout，向其中添加子控件。"""
        return self._content_layout
