OpenLY 项目规范的一部分。索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。

## Views 层 UI 创建规范

### 目录结构

每个 View 的 `.ui`（Qt Designer 源文件）、`_ui.py`（编译产物）和 `.py`（View 逻辑）**必须放在同一目录**：

```
openly/modules/<module>/views/
├── __init__.py
├── xxx_view.py          # View 逻辑
├── xxxQT.ui             # Qt Designer 可编辑的 UI 布局
└── xxxQT_ui.py          # pyside6-uic 编译生成（勿手动编辑）
```

### 文件命名

| 类型 | 格式 | 示例 |
|---|---|---|
| View 逻辑 | `<name>_view.py` | `fastselect_view.py`, `levels_view.py` |
| Designer UI | `<name>QT.ui` | `fast_selectQT.ui`, `levels_augmentQT.ui` |
| 编译产物 | `<name>QT_ui.py` | `fast_selectQT_ui.py`, `levels_augmentQT_ui.py` |

UI 文件与 view 文件的 `<name>` 部分保持一致（如 `fastselect_view.py` ↔ `fast_selectQT.ui`）。

### 编译命令

修改 `.ui` 文件后，运行以下命令重新生成 `_ui.py`：

```bash
pyside6-uic openly/modules/<module>/views/<name>QT.ui -o openly/modules/<module>/views/<name>QT_ui.py
```

> **注意**: 不要手动编辑 `_ui.py`，它由 `pyside6-uic` 生成，重新编译时会覆盖。

### View 加载 UI 的模式

```python
from openly.modules.xxx.views import xxxQT_ui

class XxxView(QWidget):  # 或 FramelessDialog
    def __init__(self, view_model, parent=None):
        super().__init__(parent)
        self.vm = view_model

        # 1. 创建 UI 对象并加载
        self.ui = xxxQT_ui.Ui_Xxx()
        self.ui.setupUi(self)

        # 2. 连接按钮信号
        self._connect()

        # 3. 加载初始数据
        self._sync_from_vm()

    def _connect(self) -> None:
        """UI 控件 → View 逻辑 → ViewModel。"""
        self.ui.SomeButton.clicked.connect(self._on_something)
        # ViewModel 信号 → View 更新
        self.vm.some_changed.connect(self._on_vm_changed)
```

### 两种 View 模式

| 模式 | 使用场景 | 示例 |
|---|---|---|
| **Designer-backed** | 静态 UI 布局（对话框、面板、工具栏） | `AnnotationPanel`, `FastSelectView`, `LevelsAugmentView`, `PencilSetView` |
| **Pure-code** | 高度动态或简单 UI（列表、画布容器） | `ClassesView` |

- **Designer-backed**: 优先使用。UI 通过 `.ui` 文件定义，Qt Designer 可视化编辑。
- **Pure-code**: UI 在 `__init__` 中手动创建控件树，适用于运行时动态变化的界面。

### MVVM 原则

1. **View** 持有 UI 控件树，负责控件读写和信号桥接
2. **ViewModel** 持有纯数据/状态，通过 Signal 通知 View
3. **View 不直接修改 ViewModel 的数据**，通过方法调用委托
4. **ViewModel 不持有任何 widget 引用**（如 `img_label` 引用只存在于 View 层）

```
UI 事件 → View._on_xxx() → ViewModel.method()
ViewModel.Signal → View._on_vm_changed() → UI 更新
```

### 控件引用

- Designer-backed View：所有控件通过 `self.ui.widget_name` 访问
- Pure-code View：控件存在为 `self._xxx` 私有属性
- 对外暴露的控件通过 `@property` 或 `.widget` 属性提供（兼容旧 API）

### 示例：将 Pure-code View 迁移到 Designer-backed

1. 在 Qt Designer 中设计 UI，保存为 `<name>QT.ui`
2. 运行 `pyside6-uic` 生成 `_ui.py`
3. 修改 View 的 `__init__`：删除手动 `QPushButton(...)`、`QHBoxLayout(...)` 等调用，替换为 `self.ui.setupUi(self)`
4. 将 `self._button_name` 引用改为 `self.ui.ButtonName`
5. 删除 `_create_toolbar()`、`_create_main_area()` 等手动构建方法
6. 动态添加的控件（如条件性创建的 `ClassesView`）保留在代码中，在 `setupUi` 之后追加

---
