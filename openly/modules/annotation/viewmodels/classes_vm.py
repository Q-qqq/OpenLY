"""类别管理 ViewModel —— 类别的增删改查和颜色管理。

从 ``openly.modules.datasets.viewmodels.classes_vm`` 迁移，
移除对 ``DatasetModel`` 的直接依赖，改用信号通知外部持久化。

**MVVM 原则**：ViewModel 不持有任何 Model 引用。
所有 CRUD 操作更新本地状态后 emit signal，由 shell 层连接到 DatasetModel 执行持久化。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor

from openly.core.observable import Observable
from openly.ui.widgets.geometry import generate_distinct_colors


class ClassesViewModel(Observable):
    """类别管理的 ViewModel —— 管理类别列表和颜色。

    不依赖 DatasetModel。外部通过 ``set_class_names()`` 初始化列表，
    通过信号 ``class_added`` / ``class_removed`` / ``class_renamed``
    通知 shell 层执行持久化操作。

    属性变更通过继承的 ``property_changed(str, object)`` 统一通知。
    CRUD 操作保留专用信号（它们是动作，不是属性）。
    """

    classes_changed = Signal(list)       # 类别名称列表
    class_added = Signal(str, QColor)    # 类名, 颜色
    class_removed = Signal(str)          # 类名
    class_renamed = Signal(str, str)     # old_name, new_name
    class_reordered = Signal(int, int)   # from_row, to_row
    class_inserted = Signal(int, str)    # index, name
    colors_updated = Signal(dict)        # {class_name: QColor}

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._class_names: list[str] = []
        self._colors: dict[str, QColor] = {}

    # ── 初始化 ──

    def set_class_names(self, names: list[str]) -> None:
        """外部设置初始类别列表（由 shell 在打开项目时调用）。"""
        self._class_names = list(names)
        self._generate_colors()
        self.set_prop("class_names", list(self._class_names))

    # ── 类别列表 ──

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

    @property
    def class_count(self) -> int:
        return len(self._class_names)

    # ── CRUD（操作本地状态 + emit signal，不调用任何 dataset） ──

    def add_class(self, name: str) -> bool:
        """添加新类别。"""
        if not name or name in self._class_names:
            return False
        self._class_names.append(name)
        color = self._generate_colors()
        self.class_added.emit(name, color.get(name, QColor(255, 0, 0)))
        self.set_prop("class_names", list(self._class_names))
        return True

    def remove_class(self, name: str) -> bool:
        """按名称删除类别。"""
        if name not in self._class_names:
            return False
        self._class_names.remove(name)
        if name in self._colors:
            del self._colors[name]
        self.class_removed.emit(name)
        self.set_prop("class_names", list(self._class_names))
        return True

    def remove_class_at(self, row: int) -> bool:
        """按行号删除类别。"""
        if 0 <= row < len(self._class_names):
            name = self._class_names[row]
            return self.remove_class(name)
        return False

    def rename_class(self, old_name: str, new_name: str) -> bool:
        """重命名类别。"""
        if old_name not in self._class_names or new_name in self._class_names:
            return False
        idx = self._class_names.index(old_name)
        self._class_names[idx] = new_name
        if old_name in self._colors:
            self._colors[new_name] = self._colors.pop(old_name)
        self.class_renamed.emit(old_name, new_name)
        self.set_prop("class_names", list(self._class_names))
        return True

    def rename_class_at(self, row: int, new_name: str) -> bool:
        """按行号重命名类别。"""
        if 0 <= row < len(self._class_names):
            old_name = self._class_names[row]
            return self.rename_class(old_name, new_name)
        return False

    def insert_class(self, row: int, name: str) -> bool:
        """在指定位置插入类别。"""
        if not name or name in self._class_names:
            return False
        row = min(row, len(self._class_names))
        self._class_names.insert(row, name)
        self._generate_colors()
        self.class_inserted.emit(row, name)
        self.set_prop("class_names", list(self._class_names))
        return True

    def reorder_class(self, from_row: int, to_row: int) -> None:
        """拖拽单个类别从 from_row 到 to_row（本地重排）。"""
        if 0 <= from_row < len(self._class_names) and 0 <= to_row < len(self._class_names):
            name = self._class_names.pop(from_row)
            self._class_names.insert(to_row, name)
            self.class_reordered.emit(from_row, to_row)
            self.set_prop("class_names", list(self._class_names))

    def reorder_classes(self, new_order: list[str]) -> None:
        """重新排序类别（完整列表替换）。"""
        if set(new_order) != set(self._class_names):
            return
        self._class_names = list(new_order)
        self.set_prop("class_names", list(self._class_names))

    # ── 颜色 ──

    def get_color(self, class_name: str) -> QColor:
        return self._colors.get(class_name, QColor(255, 0, 0))

    def get_colors(self) -> dict[str, QColor]:
        return dict(self._colors)

    def _generate_colors(self) -> dict[str, QColor]:
        """为所有类别生成可区分颜色。"""
        n = max(len(self._class_names), 1)
        rgb_list = generate_distinct_colors(n)
        for i, name in enumerate(self._class_names):
            r, g, b = rgb_list[i]
            self._colors[name] = QColor(r, g, b)
        self.colors_updated.emit(dict(self._colors))
        self.set_prop("colors", dict(self._colors))
        return dict(self._colors)
