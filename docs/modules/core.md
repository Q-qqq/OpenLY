# Core

`openly/core/` 只有两样东西：ViewModel 基类，和一套已经迁走的设置类兼容入口。

总览见 [项目架构](../architecture.md)。

## Observable

`observable.py` 的 `Observable` 继承 `QObject`。所有 ViewModel 继承它。

`property_changed = Signal(str, object)` 统一通知属性变化。`str` 和 `object` 类型不同，不会踩 PySide6 同类型多参数互相覆盖的问题。

- `set_prop(name, value)`：和 `self._<name>` 比较，变了才写入并发信号。状态存在 VM 自己身上时用。
- `notify_prop(name, value)`：只发信号，不写字段。状态在 `_model` 或 session 上、VM 不留副本时用（标注会话、铅笔参数这一类）。

专用业务信号（`label_changed`、`experiment_selected` 等）仍然单独声明。`property_changed` 用来减少「每个布尔开关一个 Signal」的样板，不代替带明确载荷的跨模块信号。

## settings.py

`AppSettings`、`ProjectSettings` 已经在 `openly.shell.contracts`。`ExperimentSettings` 在 `openly.modules.experiments.contracts`。

`core/settings.py` 用 PEP 562 的 `__getattr__` 做懒加载。旧代码 `from openly.core.settings import AppSettings` 仍能跑。新代码直接从现在的 contracts 导入。
