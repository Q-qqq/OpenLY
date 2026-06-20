# OpenLY-pro 项目规范

---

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

## 命名规范

### 类命名

| 层 | 命名规则 | 基类 | 示例 |
| --- | --- | --- | --- |
| **View** | `XxxView` | `FramelessDialog`（对话框）/ `QWidget`（嵌入面板）/ `QObject`（容器） | `StartView`, `AnnotationPanel`, `ClassesView` |
| **ViewModel** | `XxxViewModel`（完整拼写，不缩写） | `Observable`（即 `QObject` 子类） | `StartViewModel`, `DatasetViewModel`, `PainterViewModel` |
| **Model** | `XxxModel` | 纯 Python 类（无 Qt 依赖），常用 `@dataclass` | `DatasetModel`, `ProjectSettings`, `AppSettings` |
| **Service** | `XxxService` | `QObject` | `DatasetService`, `ProjectService`, `TrainingService` |
| **Contract/Entity** | 描述性名词，标注类型用 `LY` 前缀 | `object` 或 `@dataclass` | `LYBox`, `LYSegment`, `AnnotationInstances` |
| **Tool（策略模式）** | `XxxTool` | `AnnotationTool` | `DetectTool`, `SegmentTool`, `KeypointTool` |
| **UI 框架** | 描述性名词 | `QWidget` / `QDialog` 等 | `MainWindow`, `FramelessDialog`, `AnnotationCanvas` |
| **Enum** | 类名 PascalCase，成员 `UPPER_CASE` | `Enum` | `TaskType.DETECT`, `TaskType.SEGMENT` |

### 各层文件命名

| 层 | 格式 | 示例 |
| --- | --- | --- |
| View | `xxx_view.py` | `start_view.py`, `args_config_view.py`, `annotation_panel.py` |
| ViewModel | `xxx_vm.py` | `start_vm.py`, `dataset_vm.py`, `painter_vm.py` |
| Model | `xxx_model.py` | `dataset_model.py`, `project_model.py` |
| Service | `xxx_service.py` | `dataset_service.py`, `training_service.py` |
| Contract | `LYXxx.py` 或描述性名称 | `LYBox.py`, `AnnotationInstances.py` |
| Tool | `xxx_tool.py` | `detect_tool.py`, `segment_tool.py`, `annotation_tool.py` |
| Qt Designer UI | `<name>QT.ui` | `fast_selectQT.ui`, `startQT.ui` |
| 编译产物 | `<name>QT_ui.py`（勿手动编辑） | `fast_selectQT_ui.py`, `startQT_ui.py` |
| Widget | `xxx_label.py` / `xxx_widget.py` | `image_label.py`, `detect_label.py`, `plot_widget.py` |
| Core | 描述性名称 | `constants.py`, `settings.py`, `observable.py` |
| Foundation | 描述性名称（与 stdlib 冲突时加 `_` 后缀） | `logging_.py`, `paths.py`, `decorators.py` |

> **注意**: View 的 `<name>` 部分可能使用下划线变体（如 `fastselect_view.py` ↔ `fast_selectQT.ui`），以 Qt Designer 中的命名为准。

### 方法命名

| 类别 | 命名规则 | 示例 |
|---|---|---|
| **公开方法** | `snake_case`，动词-宾语 | `add_project()`, `validate_project()`, `load_schema()`, `get_values()` |
| **私有方法** | `_snake_case` | `_connect()`, `_sync_from_vm()`, `_populate_projects()` |
| **信号槽** | `_on_xxx()` / `_on_xxx_changed()` | `_on_browse()`, `_on_create()`, `_on_ok()`, `_on_train_start()` |
| **UI 初始化** | `_setup_ui()` / `_init_window()` | |
| **信号连接** | `_connect()` / `_connect_signals()` | |
| **VM→View 绑定** | `_wire()` / `_wire_xxx()` | `_wire_painter()` |
| **数据同步** | `_sync_from_vm()` / `_sync_xxx()` | `_sync_show_states()` |
| **重建 UI** | `_rebuild()` / `_refresh()` | |
| **方向性绑定回调** | `_from_vm()` / `_from_widget()` | |
| **静态工具方法** | `@staticmethod` + `snake_case` | `parse_value()`, `get_available_models()`, `load_model()` |
| **类工厂方法** | `@classmethod` + `snake_case` | `AnnotationInstances.concatenate()`, `Bboxes.concatenate()` |

### 变量命名

| 类别 | 命名规则 | 示例 |
|---|---|---|
| **私有实例变量** | `self._xxx` | `self._model`, `self._bindings`, `self._coco_path`, `self._tool` |
| **ViewModel 引用（View 中）** | `self.vm`（公开） | `self.vm.project_paths` |
| **Qt Designer UI 对象** | `self.ui`（公开） | `self.ui.Start_pb`, `self.ui.Proj_dir_le` |
| **Settings 对象** | `self.xxx_settings` | `self.app_settings`, `self.proj_settings`, `self.exp_settings` |
| **Settings Repository** | `self.settings_repo` | |
| **BindingGroup** | `self._bindings` | |
| **根 Widget（嵌入 View）** | `self._widget` | 通过 `@property widget` 暴露 |
| **局部变量** | `snake_case` | `img_infos`, `label_file`, `data_path` |
| **常量** | `UPPER_CASE` | `TOOL_MAP`, `DEFAULT_CONFIG` |

### Signal 命名

| 层级 | 命名规则 | 示例 |
|---|---|---|
| **ViewModel** | `snake_case`，描述状态变化 | `property_changed`, `conversion_started`, `error_occurred`, `progress_updated` |
| **View** | `snake_case`，描述用户意图 | `status_message`, `class_selected`, `experiment_selected`, `next_image_requested` |
| **Model（回调风格）** | `PascalCase` + `_Signal` 后缀（兼容旧代码） | `Add_Images_Signal`, `Next_Image_Signal` |

### Qt Designer 控件命名

控件在 Qt Designer 中以 **后缀** 标识类型：

| 后缀 | 控件类型 | 示例 |
|---|---|---|
| `_pb` | QPushButton | `Start_pb`, `Min_pb`, `Browse_pb` |
| `_l` | QLabel | `Logo_l`, `Status_l` |
| `_le` | QLineEdit | `Proj_dir_le`, `Name_le` |
| `_cb` | QCheckBox / QComboBox | `UseGPU_cb`, `Model_cb` |
| `_lw` | QListWidget | `Projects_lw` |
| `_gb` | QGroupBox | `Params_gb`, `Config_gb` |
| `_f` | QFrame | `Head_f`, `Content_f` |

---

## 注释规范

### Docstring 风格

使用 **Google 风格** 的 docstring，全部使用 **中文** 编写：

```python
def method(arg1: str, arg2: int) -> bool:
    """一句话概述。

    多行详细描述（可选）。

    Args:
        arg1: 参数1的说明。
        arg2: 参数2的说明。

    Returns:
        返回值的说明。

    Raises:
        ValueError: 异常抛出的条件说明。
    """
```

- 模块级 docstring 放在文件顶部，使用 RST 双反引号引用类名：`` ``MainWindow`` ``
- 类级 docstring 放在 `__init__` 之前或类定义第一行
- 私有方法可省略 docstring（方法名自解释时），复杂逻辑必须添加

### 类型注解

```python
from __future__ import annotations  # 必须放在文件第一行（import 之前）
```

- **必须** 在所有新文件中使用 `from __future__ import annotations`
- 联合类型使用 PEP 604 `|` 语法：`str | Path`，`list[str] | None`，`int | float`
- **禁止** 使用 `Optional[X]`、`Union[X, Y]`（旧代码中的除外）
- **禁止** 使用 `List`、`Dict`、`Tuple` 等 `typing` 泛型（Python 3.10+ 内置泛型）
- 公开方法 **必须** 标注返回值类型
- ViewModel 的 `@property` 必须标注返回类型
- `Any` 仅在类型确实无法确定时使用

### 行内注释

- 使用 **中文** 编写
- 解释 **为什么**（why），而非做了什么（what）
- 简短注释放在代码行尾：`self.setVisible(False)  # 按钮在初始化时隐藏`
- 较长的注释放在代码上方独立一行

### 区块分隔

使用 Unicode 框线字符分隔代码区块：

```python
# ═══════════════════════════════════════════════════════
# 区块标题
# ═══════════════════════════════════════════════════════

# ── 子区块标题 ──────────────────────────────────────
```

常用的两种分隔符：

- `══`（双线）：用于顶级区块（类定义内的主要功能区）
- `──`（单线）：用于子区块（方法内的逻辑段落）

### Import 排序

严格按以下顺序排列 import：

```python
# 1. from __future__ import annotations（必须首行）
from __future__ import annotations

# 2. 标准库
import copy
import math
from pathlib import Path
from dataclasses import dataclass

# 3. 第三方库
import numpy as np
import cv2
from PySide6.QtCore import (
    QObject, Qt, Signal, QPropertyAnimation,
)
from PySide6.QtGui import QPainter, QColor
from PySide6.QtWidgets import QWidget, QPushButton

# 4. 本地模块（按层分组）
from openly.core.constants import ...
from openly.core.observable import Observable
from openly.foundation.paths import ...
from openly.ui.widgets.labels import ...
from openly.modules.xxx.views import ...
```

规则：

- 各组之间 **不** 加空行分隔
- 多行 import 使用括号分组，而非反斜杠换行
- 本地模块按 `core` → `foundation` → `ui` → `modules` 顺序排列
- 避免循环导入：必要时在函数/方法体内延迟 import

### 弃用标注

重导出兼容模块使用 docstring 标明：

```python
"""向后兼容 re-export。Xxx 已迁移到 openly.modules.xxx.views.xxx_view。"""
```

运行时弃用警告：

```python
import warnings
warnings.warn("Xxx is deprecated, use Yyy instead.", DeprecationWarning, stacklevel=2)
```
