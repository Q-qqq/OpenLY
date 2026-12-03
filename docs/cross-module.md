OpenLY 项目规范的一部分。索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。

## 跨模块交互规范

### 核心原则

**VM 之间仅通过 Signal 交互，不持有彼此引用。** 所有跨模块连线集中在 Shell 层的 ``MainWindowView._wire_all()`` 中完成。

```
模块 A 的 VM ──Signal──→ MainWindowView ──方法调用──→ 模块 B 的 VM
模块 A 的 VM ──Signal──→ 模块 B 的 VM（直接连线，简单场景）
```

### 连线位置

[main_window_view.py](openly/shell/views/main_window_view.py) 的 `_wire_all()` 方法是**唯一**的跨模块信号连线点。各模块的 View/ViewModel 内部连线（View ↔ ViewModel）在各自 View 的 `_connect()` 中完成。

**禁止**在模块内部直接 import 其他模块的 VM 来建立连线。

**禁止**在 Shell / View 层直接访问 VM 的 ``_model`` 属性（如 ``vm._model.xxx_signal.connect(...)``）。所有跨模块信号必须由 VM 层暴露对应的 Signal 作为中转，Model 的 Signal 由 VM 在 ``connect_model()`` 中内部接线后转发。

```
❌ self._training_vm._model.image_metrics_updated.connect(...)
✅ self._training_vm.image_metrics_updated.connect(...)
```

### 两种连线模式

| 模式 | 使用场景 | 示例 |
|---|---|---|
| **VM 直连** | 简单的数据传递，不需要额外逻辑 | `dvm.classes_changed.connect(avm.on_classes_changed)` |
| **Shell 中转** | 需要协调多个 VM、或涉及持久化决策 | `training_vm.level_changed → _on_training_level_changed() → experiment_vm.save_exp_settings()` |

**选择规则**：

- 纯数据传递（A 变了通知 B 刷新）→ VM 直连
- 涉及多 VM 协调、持久化、或业务逻辑判断 → Shell 中转，写一个 `_on_xxx()` 处理方法

### 持久化职责

**每个模块负责自己的持久化。** 当模块 A 的状态变更需要被持久化时：

```
模块 A 的 VM 发出 Signal
        │
        ▼
Shell 层 _wire_all() 中的 handler
        │
        ├── 更新模块 B 的数据（如 exp_settings.level）
        └── 调用模块 B 的保存方法（如 save_exp_settings()）
```

**反例**：

- ❌ 训练模块在 `save_params()` 中直接修改实验设置
- ❌ 模块 A 的 Model 跨过 VM 层直接操作模块 B 的文件

**正例**（[main_window_view.py:234-240](openly/shell/views/main_window_view.py#L234-L240)）：

```python
def _on_training_level_changed(self, level: str) -> None:
    """训练参数对话框中等级变化 → 更新实验设置并持久化到 YAML。"""
    self._experiment_vm.exp_settings.level = level
    self._experiment_vm.save_exp_settings()
```

### Signal 设计原则

| 原则 | 说明 |
|---|---|
| **描述状态变化** | Signal 名描述发生了什么（`level_changed`），而非调用方该做什么 |
| **带必要数据** | Signal 参数携带变更后的值，接收方无需回查 |
| **不假设接收方** | 同一个 Signal 可以被多个接收方监听，发送方不应假设谁会接收 |

### PySide6 Signal 参数类型陷阱

**禁止** 使用多个相同类型的 Python 对象作为 Signal 参数。PySide6 在处理 `Signal(dict, dict)`、`Signal(list, list)` 等同类型多参数时，**第二个及后续参数的值会覆盖前面的参数**，导致接收端拿到错误数据。

```python
# ❌ 两个同类型 dict 参数 —— 第二个会覆盖第一个，接收端拿不到 train_loss
metrics_init_requested = Signal(dict, dict)  # train_loss, val_metrics

# ❌ 同理：多个 str 参数也不安全
something_changed = Signal(str, str, str)

# ✅ 方案一：合并为一个 dict（推荐，无需额外类定义）
metrics_init_requested = Signal(dict)  # {"train_loss": {...}, "val_metrics": {...}}

# ✅ 方案二：使用不同基础类型的参数（不会被覆盖）
metrics_init_requested = Signal(dict, str)  # dict + str 类型不同，安全

# ✅ 方案三：定义 Q_GADGET 封装（需要较多样板代码，复杂场景使用）
```

**规则**：Signal 的参数列表中，相同 Python 类型的参数最多出现一个。需要传递多个同类型数据时，包装成单个 dict 或 tuple。

### 数据保存/加载格式一致性

所有 JSON/YAML 持久化的数据，**保存和加载必须使用相同的格式**。新增字段时同时修改 save 和 load 两端。

**常见错误**：save 写扁平 `{key: value}`，load 读包裹 `{"values": {key: value}}` → 格式不一致导致数据静默丢失。

**检查清单**：

- 新增持久化字段时，同时在 save 和 load 两端添加
- 保存格式变更后，确认加载端能兼容旧格式（或做迁移）
- 首次运行（文件不存在）时的默认值逻辑与加载端对齐

---
