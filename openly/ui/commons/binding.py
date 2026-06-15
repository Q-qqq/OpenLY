"""MVVM 双向绑定语法糖。

将 View 层手动 signal → slot 样板代码替换为声明式绑定：:

    class MyView(QWidget):
        def __init__(self, vm, ...):
            self._bindings = BindingGroup(self)
            self._wire()

        def _wire(self):
            g = self._bindings
            g.clear()
            # 双向：QLineEdit.text ↔ vm.name
            g.bind(self.ui.name_edit, 'text',
                   to_vm=vm.set_name, vm=vm, vm_prop='name',
                   vm_getter=lambda: vm.name)
            # 双向：QCheckBox.checked ↔ vm.enabled
            g.bind(self.ui.enable_cb, 'checked',
                   to_vm=vm.set_enabled, vm=vm, vm_prop='enabled',
                   vm_getter=lambda: vm.enabled)

支持的 Qt 属性：
    checked, text, plainText, value, currentText, currentIndex,
    enabled, visible, title, html, checkState
"""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QMutex, QObject, Signal


# ── Qt 属性名 → (getter, setter, changed_signal) ──
# signal 为 None 表示单向（仅支持 setter，无法监听 widget 变化）
_WIDGET_META: dict[str, tuple[str, str, str | None]] = {
    "checked":      ("isChecked",     "setChecked",      "toggled"),
    "checkState":   ("checkState",    "setCheckState",   "stateChanged"),
    "text":         ("text",          "setText",         "textChanged"),
    "plainText":    ("toPlainText",   "setPlainText",    "textChanged"),
    "html":         ("toHtml",        "setHtml",         "textChanged"),
    "value":        ("value",         "setValue",        "valueChanged"),
    "currentText":  ("currentText",   "setCurrentText",  "currentTextChanged"),
    "currentIndex": ("currentIndex",  "setCurrentIndex", "currentIndexChanged"),
    "enabled":      ("isEnabled",     "setEnabled",      None),
    "visible":      ("isVisible",     "setVisible",      None),
    "title":        ("title",         "setTitle",        None),
}


def _resolve_widget_api(widget: QObject, prop: str):
    """从属性名推导 widget 的 getter、setter、changed 信号。"""
    meta = _WIDGET_META.get(prop)
    if meta is None:
        raise ValueError(
            f"不支持的属性 '{prop}'。支持: {list(_WIDGET_META.keys())}"
        )
    getter_name, setter_name, signal_name = meta
    getter = getattr(widget, getter_name)
    setter = getattr(widget, setter_name)
    signal = getattr(widget, signal_name) if signal_name else None
    return getter, setter, signal


class _Binding(QObject):
    """单个绑定的内部对象，生命周期跟随 parent。

    每个绑定持有独立的 ``QMutex``，保证跨线程安全 + 防重入。
    """

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._active = True
        self._mutex = QMutex()

    def deactivate(self) -> None:
        """立即停用绑定，阻止后续信号处理。"""
        self._active = False


class BindingGroup(QObject):
    """MVVM 绑定组 —— 管理 View ↔ ViewModel 双向/单向绑定。

    所有内部 QObject 挂载在此 group 下，group 挂载 parent。
    parent 销毁时自动断开所有连接，无需手动 disconnect。

    Args:
        parent: 父 QObject（通常是 View Widget）。
    """

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._bindings: list[_Binding] = []

    # ── 公开 API ──

    def bind(
        self,
        widget: QObject,
        prop: str,
        *,
        to_vm: Callable[[Any], None],
        vm: QObject,
        vm_prop: str | None = None,
        vm_getter: Callable[[], Any] | None = None,
        widget2vm: Callable[[Any], Any] | None = None,
        vm2widget: Callable[[Any], Any] | None = None,
    ) -> _Binding:
        """双向绑定：widget 属性 ↔ ViewModel 属性。

        三条数据流全部自动管理：

        1. **初始同步**: ``vm_getter()`` → vm2widget → widget setter
        2. **widget → VM**: widget signal → widget2vm → ``to_vm(value)``
        3. **VM → widget**: ``vm.property_changed`` 过滤 ``vm_prop``
           → vm2widget → widget setter

        线程安全：每个 ``_Binding`` 持有独立 ``QMutex``，
        ``tryLock`` 防重入，``finally`` 保证锁一定释放。
        写入 widget 前 ``blockSignals`` 切断信号循环。
        写回后重同步：若 VM 拒绝了变更则自动恢复 widget。

        Args:
            widget: Qt 控件。
            prop: Qt 属性名（``'checked'``、``'text'``、``'value'`` 等）。
            to_vm: widget 值 → VM 的回调。
            vm: ViewModel（需是 Observable 子类，有 ``property_changed`` 信号）。
            vm_prop: VM 属性名，用于过滤 ``property_changed``。None 则不监听 VM→widget。
            vm_getter: VM 属性 getter，用于初始同步和写回重同步。None 则跳过。
            widget2vm: widget 值 → VM 值的转换器（如 ``int``、``str``）。
            vm2widget: VM 值 → widget 值的转换器（如 ``str``、``bool``）。

        Returns:
            内部 _Binding 对象。
        """
        getter, setter, widget_signal = _resolve_widget_api(widget, prop)
        binding = _Binding(self)
        self._bindings.append(binding)

        _mutex = binding._mutex
        _w2v = widget2vm if widget2vm is not None else (lambda x: x)
        _v2w = vm2widget if vm2widget is not None else (lambda x: x)

        # vm_getter 优先用显式传入的；未传则通过 vm_prop 访问公开属性
        if vm_getter is None and vm_prop is not None:
            vm_getter = lambda: getattr(vm, vm_prop)

        # ── widget → VM ──
        def _from_widget(value: Any) -> None:
            if not binding._active:
                return
            if not _mutex.tryLock():
                return  # 另一方向正在更新，跳过
            try:
                to_vm(_w2v(value))
            finally:
                _mutex.unlock()

            # 写回后重同步：若 VM 拒绝了变更，恢复 widget
            if vm_getter is not None:
                actual = vm_getter()
                if _w2v(value) != actual:
                    if not _mutex.tryLock():
                        return
                    try:
                        widget.blockSignals(True)
                        setter(_v2w(actual))
                        widget.blockSignals(False)
                    finally:
                        _mutex.unlock()

        if widget_signal is not None:
            widget_signal.connect(_from_widget)

        # ── VM → widget ──
        if vm_prop is not None:

            def _from_vm(name: str, value: Any) -> None:
                if name != vm_prop:
                    return
                if not binding._active:
                    return
                if not _mutex.tryLock():
                    return  # widget→VM 方向正在处理，跳过
                try:
                    widget.blockSignals(True)
                    setter(_v2w(value))
                    widget.blockSignals(False)
                finally:
                    _mutex.unlock()

            vm.property_changed.connect(_from_vm)

        # ── 初始同步 VM → widget ──
        if vm_getter is not None:
            setter(_v2w(vm_getter()))

        return binding

    def bind_one_way(
        self,
        signal: Signal,
        *,
        to: Callable[[Any], None],
        init: Any | Callable[[], Any] | None = None,
    ) -> _Binding:
        """单向绑定：信号 → 回调。

        纳入 ``BindingGroup`` 生命周期管理，``clear()`` 时自动 deactivate。

        Args:
            signal: Qt 信号。
            to: 接收信号参数的回调。
            init: 若可调用，立即以返回值调用 ``to`` 做初始同步。
                  若是普通值，立即以该值调用 ``to``。
                  None 则跳过。

        Returns:
            内部 _Binding 对象。
        """
        binding = _Binding(self)
        self._bindings.append(binding)

        def _forward(value: Any) -> None:
            if binding._active:
                to(value)

        signal.connect(_forward)

        if init is not None:
            if callable(init):
                to(init())
            else:
                to(init)

        return binding

    def clear(self) -> None:
        """移除所有绑定，立即停用信号处理。"""
        for b in self._bindings:
            b.deactivate()
            b.deleteLater()
        self._bindings.clear()

    def sync_all(self) -> None:
        """重新同步所有绑定的初始值（暂无实现，预留接口）。"""
        pass
