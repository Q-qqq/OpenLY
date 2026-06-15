"""MVVM Observable 基类 —— 统一属性变更通知。

所有 ViewModel 继承此类，通过 ``set_prop`` / ``notify_prop``
替代手工 guard + 专用 Signal 样板代码。

用法::

    class MyVM(Observable):
        def __init__(self):
            super().__init__()
            self._name = ""

        def set_name(self, value: str) -> None:
            self.set_prop("name", value)

    # View 侧统一监听：
    vm.property_changed.connect(lambda name, val: ...)
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class Observable(QObject):
    """ViewModel 基类 —— 通过 ``property_changed`` 统一通知属性变更。

    两个核心方法：

    - ``set_prop(name, value)``: 守卫 + 存储 ``_{name}`` + 发射信号。
      用于状态存储在 VM 自身的属性。
    - ``notify_prop(name, value)``: 仅发射信号，不存储。
      用于状态委托给 ``_model`` 的场景（如 PencilSetVM）。
    """

    property_changed = Signal(str, object)

    def set_prop(self, name: str, value: object) -> None:
        """设置属性值，仅在变化时发射 ``property_changed``。

        约定：
        - 内部状态存储在 ``self._{name}`` 属性上。
        - 若新旧值相等（``==``），不发射信号。

        Args:
            name: 属性名（如 ``"paint_active"``）。
            value: 新值。
        """
        old = getattr(self, f"_{name}", None)
        if old == value:
            return
        setattr(self, f"_{name}", value)
        self.property_changed.emit(name, value)

    def notify_prop(self, name: str, value: object) -> None:
        """仅发射 ``property_changed`` 信号，不修改内部状态。

        用于状态委托给 ``_model`` / ``_converter`` 等外部对象，
        VM 自身不持有一份副本的场景。

        Args:
            name: 属性名。
            value: 当前值。
        """
        self.property_changed.emit(name, value)
