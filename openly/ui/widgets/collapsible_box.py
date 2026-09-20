"""可折叠分组框和滚轮事件过滤器。

- ``CollapsibleBox`` — 点击标题栏折叠/展开内容区域的通用控件
- ``WheelEventFilter`` — 禁用 QSpinBox / QDoubleSpinBox / QComboBox 滚轮事件
"""

from __future__ import annotations

from PySide6.QtCore import Property, QEvent, QObject, Qt, Signal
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

    支持 Qt Designer Promote Widget：在 .ui 中提升为 CollapsibleBox，
    内容控件作为其子 widget 放置，setupUi() 后调用 ``content_layout().addWidget()``
    移入内容区即可。

    使用示例::

        # 纯代码
        box = CollapsibleBox(title="超参数")
        box.content_layout().addWidget(some_widget)

        # 配合 Promote Widget（.ui 中 CollapsibleBox 内嵌子控件）
        ui.my_box.content_layout().addWidget(ui.inner_widget)
    """

    toggled = Signal(bool)

    def __init__(self, title: str = "", collapsed: bool = False, parent=None) -> None:
        """初始化可折叠框。

        Args:
            title: 标题文本。配合 Designer Promote 时可留空，后续通过
                   ``setProperty("title", "...")`` 或 ``title`` setter 设置。
            collapsed: 初始折叠状态。
            parent: 父控件。
        """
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
        # 标题栏要铺满分组宽度，只锁高度
        self._title_btn.setFixedHeight(28)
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

    # ═══════════════════════════════════════════════════════
    # title 属性（供 Qt Designer / QSS qproperty-* 设置）
    # ═══════════════════════════════════════════════════════

    @Property(str)
    def title(self) -> str:
        """标题文本（Qt 属性，可由 Designer 或 QSS 设置）。"""
        return self._title

    @title.setter
    def title(self, value: str) -> None:
        if value != self._title:
            self._title = value
            self._update_title_text()

    def setTitle(self, title: str) -> None:
        """供 pyside6-uic 生成的 retranslateUi 调用的 Qt 风格 setter。"""
        self.title = title

    def _update_title_text(self) -> None:
        arrow = "▸" if self._collapsed else "▾"
        self._title_btn.setText(f"  {arrow}  {self._title}")

    def _on_toggled(self, checked: bool) -> None:
        self._collapsed = not checked
        self._content.setVisible(checked)
        if checked:
            self._content.setMaximumHeight(16777215)
        else:
            self._content.setMaximumHeight(0)
        self._update_title_text()
        self.updateGeometry()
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
