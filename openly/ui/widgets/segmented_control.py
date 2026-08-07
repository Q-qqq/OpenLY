"""分段控件 —— 互斥 pill 按钮组。

替代 ``QTabWidget`` 用于 2-5 个平级选项的场景。
两个选项始终可见，无标签栏 chrome，视觉更轻量。

样式由 QSS 主题文件控制，选择器::

    SegmentedControl QPushButton { ... }
    SegmentedControl QPushButton:checked { ... }
    SegmentedControl QPushButton[position="first"] { ... }
    SegmentedControl QPushButton[position="last"] { ... }
    SegmentedControl QPushButton[position="only"] { ... }

使用示例::

    sc = SegmentedControl()
    sc.add_segment("阈值分割")
    sc.add_segment("漫水填充")
    sc.currentChanged.connect(lambda i: print(f"切换到 {i}"))
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QWidget


class SegmentedControl(QWidget):
    """分段控件 —— 互斥 pill 按钮组。

    属性:
        currentChanged: 选中分段改变时发射，携带当前索引 (int)。
        current_index: 当前选中分段的索引，-1 表示无选中。
        count: 分段数量。
    """

    currentChanged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        """初始化分段控件。

        Args:
            parent: 父控件。
        """
        super().__init__(parent)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._group.buttonClicked.connect(self._on_button_clicked)

    # ── 公开 API ──────────────────────────────────────────

    def add_segment(self, text: str) -> QPushButton:
        """添加一个分段按钮。

        Args:
            text: 按钮文本。

        Returns:
            创建的 QPushButton，方便调用方进一步配置。
        """
        btn = QPushButton(text, self)
        btn.setCheckable(True)

        idx = self._layout.count()
        self._group.addButton(btn, idx)
        self._layout.addWidget(btn)

        if idx == 0:
            btn.setChecked(True)

        self._update_positions()
        return btn

    def set_current_index(self, index: int) -> None:
        """设置当前选中分段。

        Args:
            index: 目标分段索引。
        """
        btn = self._group.button(index)
        if btn is not None:
            btn.setChecked(True)

    @property
    def current_index(self) -> int:
        """当前选中分段索引，-1 表示无选中。"""
        return self._group.checkedId()

    @property
    def count(self) -> int:
        """分段数量。"""
        return self._layout.count()

    # ── 内部方法 ──────────────────────────────────────────

    def _on_button_clicked(self, button: QPushButton) -> None:
        """按钮点击 → 发射 currentChanged 信号。"""
        self.currentChanged.emit(self._group.id(button))

    def _update_positions(self) -> None:
        """更新每个按钮的 position 属性，供 QSS 圆角选择器使用。"""
        n = self._layout.count()
        for i in range(n):
            item = self._layout.itemAt(i)
            if item is None:
                continue
            btn = item.widget()
            if not isinstance(btn, QPushButton):
                continue
            # 清除旧 position，确保样式刷新
            btn.setProperty("position", None)
            if n == 1:
                btn.setProperty("position", "only")
            elif i == 0:
                btn.setProperty("position", "first")
            elif i == n - 1:
                btn.setProperty("position", "last")
            else:
                btn.setProperty("position", "middle")
            # 强制 QSS 重新求值
            btn.style().unpolish(btn)
            btn.style().polish(btn)
