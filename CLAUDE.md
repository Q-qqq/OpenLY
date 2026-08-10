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

---

## 日志记录规范

### 统一 Logger

项目使用 `openly.share` 模块中预配置的 `LOGGER` 作为唯一日志入口：

```python
from openly.share import LOGGER
```

**禁止** 在项目代码中使用以下来源的 logger：

- ~~`from ultralytics_old.utils import LOGGER`~~（已废弃，仅 `ultralytics_old/` 库内部使用）
- ~~`logging.getLogger(__name__)`~~（分散的 logger 无法接入 SignalLogHandler）
- ~~`print()`~~（调试输出不应提交）

### LOGGER 配置

`import openly.share` 时自动完成以下配置（参见 [share/logging_.py](openly/share/logging_.py)）：

| 组件 | 说明 |
|---|---|
| `LOGGER` | `LYLogger` 实例（logger 名 `"openly.share"`），支持 ``show_popups`` 参数 |
| `FileHandler` | 按日期写入 `ROOT/logs/app_YYYY-MM-DD.log` |
| `SignalLogHandler` | 将日志转换为 Qt 信号 `log_emitted(level, message, timestamp, show_popups)`，桥接到 UI |
| `enable_error_popups()` | 启用后 ERROR/CRITICAL 自动弹窗，show_popups 参数可逐条覆盖 |
| `ultralytics` 桥接 | `ultralytics` logger 的消息也路由到同一个 `SignalLogHandler` |

如需自定义日志路径或级别，调用：

```python
from openly.share import setup_logging
setup_logging("/custom/path.log", level=logging.DEBUG)
```

### 日志级别使用

| 级别 | 使用场景 | 典型示例 | 弹窗行为 |
|---|---|---|---|
| `LOGGER.debug()` | 开发调试信息（默认不写入文件） | 变量值、中间计算结果、缓存命中/未命中 | 不弹窗 |
| `LOGGER.info()` | 关键流程节点、状态变更、用户操作完成 | 项目创建成功、数据加载完成、训练开始/结束、实验切换 | 关键节点传 `show_popups=True`，后台记录不传 |
| `LOGGER.warning()` | 可恢复异常、配置回退、数据异常但可继续 | 文件缺失跳过、yaml 无效用默认值、校验不通过但降级处理 | 需用户决策时传 `show_popups=True`，后台记录不传 |
| `LOGGER.error()` | 操作失败但程序可继续 | 数据库写入失败、文件解析错误 | **必须弹窗**（自动） |
| `LOGGER.exception()` | **在 `except` 块中使用**，自动附带 traceback | 文件 I/O 异常、数据库操作异常 | **必须弹窗**（自动） |

### show_popups 参数

`LOGGER` 是 `LYLogger` 实例，info / warning / error / exception / critical 方法均支持
``show_popups`` 关键字参数，用于逐条控制是否弹窗：

```python
# ERROR 及以上自动弹窗（默认行为，无需传参）
LOGGER.exception(f"保存标签失败 file={filename}")  # 在 except 块中使用，自动附带 traceback

# 禁止弹窗（仅记录日志，用户不被打扰）
LOGGER.error(f"批量操作中单条失败 file={filename}，跳过", show_popups=False)

# INFO / WARNING 需要用户感知时强制弹窗
LOGGER.info(f"数据集导入完成 count={count}", show_popups=True)
LOGGER.warning(f"配置文件为空 path={path}，使用默认值", show_popups=True)
```

**选择规则**：

| 场景 | show_popups |
|---|---|
| ERROR / CRITICAL（默认） | 不传，自动弹窗 |
| except 块中的 `LOGGER.exception()` | 不传，自动弹窗 |
| ERROR 但属于批量操作中的单条，不需要用户感知 | `show_popups=False` |
| INFO 关键节点，需要用户确认知晓 | `show_popups=True` |
| WARNING 需要用户做出决策时 | `show_popups=True` |
| INFO / WARNING 仅作后台记录 | 不传，不弹窗 |

### 日志消息格式

- 使用 **中文** 编写日志消息
- 消息必须包含关键上下文，做到**可追溯**：出问题时能从日志直接定位到具体对象
- 必须携带的上下文（根据场景选择）：

| 场景 | 必须携带 |
|---|---|
| 文件/数据库操作 | `path=` / `filename=` |
| 批量操作 | `count=` （受影响数量） |
| 类别/实验操作 | `name=` / `idx=` / `experiment=` |
| 异常捕获 | 操作描述 + 关键参数（**禁止**拼接 `{e}`，``exception()`` 已自动附带 traceback） |

- 示例对比：

```python
# ❌ 不可追溯
LOGGER.exception("删除种类失败")

# ✅ 可追溯
LOGGER.exception(f"删除种类失败 idx={idx} name={self.class_names[idx]}")
```

- 避免在循环中打 `INFO` 级别日志（大量刷屏），改用 `DEBUG` 或带计数器的定期输出

### except 块日志规则

**在 `except` 块中必须使用 `LOGGER.exception()`，禁止使用 `LOGGER.error()` 或 `LOGGER.warning()`。**

``exception()`` 会自动附带 traceback，能精确定位到出错的代码行；``error()`` 只记录消息，丢失堆栈信息。

```python
# ✅ except 块中正确用法
except Exception:
    LOGGER.exception(f"保存标签失败 file={filename}")  # 自动附带 traceback，无需 as e

# ❌ 错误 —— except 块中不应使用 error()
except Exception as e:
    LOGGER.error(f"保存标签失败 file={filename}: {e}")  # 丢失堆栈，无法定位

# ❌ 错误 —— except 块中不应使用 warning()
except Exception as e:
    LOGGER.warning(f"解析数据集失败 path={dataset_path}: {e}")  # 丢失堆栈
```

**重要**：``LOGGER.exception()`` 自动附带完整 traceback，**禁止**在消息中手动拼接 `{e}` 或 `{exception}` —— 重复且会产生未使用的变量。

```python
# ❌ 错误 —— exception() 不需要手动拼接 {e}
except Exception as e:
    LOGGER.exception(f"保存标签失败 file={filename}: {e}")  # {e} 冗余，且 as e 未使用

# ✅ 正确 —— 移除 as e 和 :{e}
except Exception:
    LOGGER.exception(f"保存标签失败 file={filename}")
```

> **唯一例外**：当异常已被完整处理且 traceback 对排查无价值时（如已知原因的校验失败），
> 可用 `LOGGER.warning()` 替代（不放在 except 块中，而是用 if/else 分支）。
> 除此之外，所有 `except` 块一律使用 `LOGGER.exception()`。

### 日志格式约定

为便于日志检索和过滤，使用 `key=value` 格式嵌入上下文：

```python
# info → 关键流程节点完成
LOGGER.info(f"数据集导入完成 count={len(files)} train_val={train_val}")
LOGGER.info(f"批量更新图像 TP/FP/FN/pred_cls 完成 updated={updated}")
LOGGER.info(f"创建实验成功 name={name}")

# warning → 可恢复异常，自动处理
LOGGER.warning(f"批量操作失败 ops={ops} count={len(infos)}")
LOGGER.warning(f"数据集无效, 不存在yaml参数文件 path={dataset_path}")

# exception → 在 except 块中，自动附带 traceback
LOGGER.exception(f"保存标签失败 file={filename} task={self.task}")
```

### info 日志规范

``LOGGER.info()`` 记录**关键流程节点**，用于回答"系统在什么时候做了什么"。

**必须记录 info 的场景**：

| 场景 | 示例 |
|---|---|
| 用户触发的重要操作完成 | `LOGGER.info(f"创建项目成功 name={name} task={task}")` |
| 数据导入/导出完成 | `LOGGER.info(f"数据集导入完成 count={len(files)} train_val={train_val}")` |
| 长时间任务的开始与结束 | `LOGGER.info(f"开始训练 task={task_name} epochs={epochs}")` |
| 状态切换 | `LOGGER.info(f"切换实验成功 name={name}")` |
| 批量操作汇总 | `LOGGER.info(f"批量删除图像记录完成 deleted={deleted}")` |

**info 消息编写规则**：

```python
# ✅ 清晰 —— 描述完成的操作 + 关键参数
LOGGER.info(f"创建实验成功 name={name}")
LOGGER.info(f"删除实验成功 name={name}")
LOGGER.info(f"重命名实验成功 old={old_name} new={new_name}")
LOGGER.info(f"批量添加图像记录完成 count={len(images)}")

# ❌ 啰嗦 —— 不需要解释每个步骤
LOGGER.info(f"正在验证实验名称...")
LOGGER.info(f"名称验证通过，开始创建目录...")

# ❌ 太频繁 —— 避免在循环中打 info
for file in files:
    LOGGER.info(f"处理文件 {file}")  # 改用 DEBUG 或计数器汇总
```

**info 与 show_popups**：

- 用户直接触发的操作（创建、删除、导入、导出）→ `show_popups=True`
- 后台自动流程（定时刷新、缓存同步）→ 不传，仅记录到文件

### warning 日志规范

``LOGGER.warning()`` 记录**不影响主流程但需要关注的异常情况**，用于回答"系统遇到了什么问题但自动处理了"。

**必须记录 warning 的场景**：

| 场景 | 示例 |
|---|---|
| 文件/目录不存在但可跳过 | `LOGGER.warning(f"数据集 yaml 不存在 path={yaml_path}，使用默认值")` |
| 配置无效回退到默认值 | `LOGGER.warning(f"yaml 无效 path={path}，使用默认值")` |
| 数据内容异常但可继续 | `LOGGER.warning(f"标注为空 file={filename}，跳过")` |
| 校验不通过（业务规则） | `LOGGER.warning(f"不能删除当前打开的实验 name={name}")` |
| 操作前置条件不满足 | `LOGGER.warning(f"切换实验失败，目录不存在 name={name}")` |
| 资源清理失败 | `LOGGER.warning(f"释放 GPU 内存失败")` |
| 名称/ID 冲突 | `LOGGER.warning(f"实验名冲突，创建失败 name={name}")` |

**warning 消息编写规则**：

```python
# ✅ 清晰 —— 说明什么问题 + 关键上下文 + 处理方式
LOGGER.warning(f"数据集 yaml 不存在 path={yaml_path}，使用默认值")
LOGGER.warning(f"重命名实验失败，目标已存在 old={old_name} new={new_name}")

# ✅ 必要时配合弹窗（用户需要知道）
LOGGER.warning(f"classify 任务无可用种类，无法添加图像")
MessageDialog.warning(self.parent(), "无法添加图像",
                      "当前没有可用种类，请先在类别管理中创建种类后再添加图像。")

# ❌ 错误 —— warning 不应放在 except 块中（应改用 exception）
except Exception:
    LOGGER.warning(f"解析数据集失败: {e}")  # 丢失堆栈，无法定位问题
```

**warning vs info 的区分**：

| 维度 | `LOGGER.info()` | `LOGGER.warning()` |
|---|---|---|
| 语义 | 某件事**正常完成**了 | 某件事**没按预期走**但处理了 |
| 示例 | "创建实验成功" | "创建实验失败，名称已存在" |
| 示例 | "数据集导入完成" | "部分文件跳过，格式不支持" |

### 分层记录规则

| 层 | 是否记录 | 说明 |
|---|---|---|
| **Model** | ✅ 记录 | 纯数据/IO 层，记录 I/O 异常（exception）、关键操作完成（info）、数据异常（warning） |
| **ViewModel** | ✅ 记录 | 业务逻辑层，记录关键流程节点（info）、状态变更（info）、校验失败（warning）、异常（exception） |
| **View** | ❌ 不记录 | UI 交互由 ViewModel 信号承载，View 仅做控件读写和信号桥接，异常通过 ViewModel 信号向上传递 |
| **View（paintEvent 渲染）** | ✅ 记录 | `paintEvent` → `draw()` 调用链中的异常会被 Qt 事件循环静默吞掉，必须用 try/except + `LOGGER.exception()` 兜底 |
| **Service** | ✅ 记录 | 跨模块协调层，记录服务启动/停止（info）、跨模块调用失败（exception） |

### 记录时机

**必须记录** 的场景：

| 场景 | 级别 | 示例 |
|---|---|---|
| 外部 I/O 失败（文件读写、网络请求、数据库操作） | `exception` | `LOGGER.exception(f"写入标签文件失败 file={filename}")` |
| 数据格式/内容不符合预期 | `WARNING` | `LOGGER.warning(f"标注为空 file={filename}，跳过")` |
| 用户触发的关键操作（创建项目、开始训练、导出数据） | `INFO` | `LOGGER.info(f"开始训练 task={task_name}")` |
| 长耗时任务的开始与结束 | `INFO` | `LOGGER.info(f"数据集导入完成 count={count}")` |
| 配置回退到默认值 | `WARNING` | `LOGGER.warning(f"yaml 无效 path={path}，使用默认值")` |
| 资源清理失败（关闭文件、释放显存） | `WARNING` | `LOGGER.warning(f"释放 GPU 内存失败")` |

**不需要记录** 的场景：

| 场景 | 原因 |
|---|---|
| 正常的控制流分支（if/else 选择路径） | 不是异常，不需要追踪 |
| getter/setter 的读写 | 太频繁，无诊断价值 |
| UI 按钮点击、页面切换 | View 层不记录，由 VM 信号承载 |
| 参数校验通过的情况 | 只记录失败 |
| 纯内存操作（列表排序、字典查找） | 不会失败，无副作用 |

**判断原则**：问自己"如果这段代码静默失败，能从日志中定位到原因吗？"如果答案是"不能"，就需要加日志。

### ViewModel 错误处理模式

ViewModel 层的错误必须同时做到 **日志 + 信号 + 弹窗** 三层防护：

```python
except Exception:
    LOGGER.exception(...)          # 1. 持久化日志（可追溯，自动附带 traceback）
    self.error_occurred.emit(msg)        # 2. 发射信号（View 可监听）
    MessageDialog.critical/warning(...)  # 3. 弹窗提示（用户即时感知）
```

**弹窗选择**：

| 场景 | 弹窗方法 | 图标 |
|---|---|---|
| 用户操作失败（删除、保存、导出等） | `MessageDialog.critical(parent, title, message)` | 红色 X |
| 可恢复的警告（名冲突、路径不存在） | `MessageDialog.warning(parent, title, message)` | 黄色 ! |
| 异步任务中断（训练/验证/预测） | `MessageDialog.critical(parent, title, message)` | 红色 X |

**示例**：

```python
from openly.ui.framework.dialogs import MessageDialog

# 用户操作失败 —— critical
except Exception:
    LOGGER.exception(f"保存标签失败 file={Path(instances.im_file).name}")
    MessageDialog.critical(self.parent(), "保存标签失败",
                           f"无法保存 {Path(instances.im_file).name} 的标签")

# 业务校验失败 —— warning
if name == current_name:
    LOGGER.warning(f"不能删除当前打开的实验 name={name}")
    MessageDialog.warning(self.parent(), "删除实验失败",
                          f"无法删除 {name}，该实验正在使用中")
```

### 禁止静默空操作

**严禁** 方法在无法完成操作时静默返回（`if not condition: return`）。所有被跳过的操作必须告知用户失败原因。

**三层反馈规则**：

1. **用户触发的操作**（按钮点击、菜单选择）：必须 `MessageDialog.warning()`
   - ViewModel / Service 层额外加 `LOGGER.warning()`
   - View 层 **仅弹窗，不记录日志**（遵循分层记录规则）
2. **程序内部调用**（信号链、自动流程）：至少 `LOGGER.warning()`
3. **参数校验不通过**：弹窗中说明具体原因，ViewModel 层日志中附带上下文参数

**示例对比**：

```python
# ❌ 静默空操作 —— 用户点了按钮但什么都没发生
def toggle_paint(self) -> None:
    if self._tool is None:
        return
    ...

# ✅ ViewModel 层 —— 日志 + 弹窗
def toggle_paint(self) -> None:
    if self._tool is None:
        LOGGER.warning("toggle_paint 调用时 tool 未创建")
        MessageDialog.warning(self.parent(), "操作失败", "请先打开项目或数据集")
        return
    ...

# ✅ View 层 —— 仅弹窗，不记录日志
def _toggle_classes_panel(self) -> None:
    if self.ui.Mode_disable_rb.isChecked():
        from openly.ui.framework.dialogs import MessageDialog
        MessageDialog.warning(self, "操作失败", "禁止模式下无法展开类别面板，请先切换到编辑或新增模式")
        return
    ...
```

**常见需要反馈的场景**：

| 场景 | ViewModel / Service 层 | View 层 |
|---|---|---|
| Tool/资源未初始化 | `LOGGER.warning` + `MessageDialog.warning` ← "请先打开项目或数据集" | `MessageDialog.warning` ← "请先打开项目或数据集" |
| 数据为空 | `LOGGER.warning` + `MessageDialog.warning` ← "当前项目没有类别" | `MessageDialog.warning` ← "当前项目没有类别" |
| 功能不支持 | `LOGGER.warning` + `MessageDialog.warning` ← "当前任务类型不支持此模式" | `MessageDialog.warning` ← "当前任务类型不支持此模式" |
| 模式/状态限制 | — | `MessageDialog.warning` ← "当前模式下无法执行此操作" |


### UI 框架弹窗

项目使用 `openly.ui.framework` 中统一风格的 **无边框对话框**，**禁止** 直接使用 PySide6 自带的 ``QMessageBox`` / ``QInputDialog``：

| 禁止 | 替代 |
|---|---|
| `QMessageBox.information(...)` | `MessageDialog.information(parent, title, message)` |
| `QMessageBox.warning(...)` | `MessageDialog.warning(parent, title, message)` |
| `QMessageBox.critical(...)` | `MessageDialog.critical(parent, title, message)` |
| `QMessageBox.question(...)` | `MessageDialog.question(parent, title, message)` |
| `QInputDialog.getText(...)` | `InputDialog.get_text(parent, title, label)` |
| `QInputDialog.getInt(...)` | `InputDialog.get_int(parent, title, label, value=0)` |
| `QInputDialog.getDouble(...)` | `InputDialog.get_double(parent, title, label, value=0.0)` |
| `QInputDialog.getItem(...)` | `InputDialog.get_item(parent, title, label, items=[])` |
| `QInputDialog.getMultiLineText(...)` | `InputDialog.get_multiline_text(parent, title, label)` |

**``MessageDialog``**（[dialogs.py](openly/ui/framework/dialogs.py)）—— 替代 ``QMessageBox``：

```python
from openly.ui.framework.dialogs import MessageDialog

# 信息提示
MessageDialog.information(parent, "标题", "消息内容")

# 警告
MessageDialog.warning(parent, "标题", "消息内容")

# 错误（用户操作失败、异步任务中断）
MessageDialog.critical(parent, "标题", "消息内容")

# 询问（返回用户点击的按钮）
result = MessageDialog.question(
    parent, "确认删除", "确定要删除吗？",
    buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
)
if result == QDialogButtonBox.Yes:
    ...
```

**``InputDialog``**（[dialogs.py](openly/ui/framework/dialogs.py)）—— 替代 ``QInputDialog``：

```python
from openly.ui.framework.dialogs import InputDialog

# 文本输入 → (text, accepted)
text, ok = InputDialog.get_text(parent, "标题", "标签", default_text="")

# 密码输入
password, ok = InputDialog.get_password(parent, "标题", "标签")

# 整数输入
value, ok = InputDialog.get_int(parent, "标题", "标签", value=0, min_val=0, max_val=100)

# 浮点数输入
value, ok = InputDialog.get_double(parent, "标题", "标签", value=1.0, decimals=2)

# 下拉选择
text, ok = InputDialog.get_item(parent, "标题", "标签", items=["A", "B", "C"], current=0)

# 多行文本
text, ok = InputDialog.get_multiline_text(parent, "标题", "标签", text="")
```

> **注意**: ``MessageDialog`` 和 ``InputDialog`` 基于 ``FramelessDialog``，使用项目统一的无边框风格，与 ``MainWindow`` 视觉一致。

### try/except 保护要求

所有文件 I/O 操作必须包裹在 try/except 中：

| 操作 | 最低保护要求 |
|---|---|
| `read_yaml` / `write_yaml` / `read_json` / `write_json` / `read_csv` / `write_csv` | ✅ 必须 try/except |
| `shutil.copy` / `shutil.move` / `shutil.rmtree` / `shutil.copytree` | ✅ 必须 try/except |
| `Path.mkdir` / `Path.rename` | ✅ 必须 try/except |
| `open(path, "w")` 裸调用 | ✅ 必须改为 try/except 或用 `write_txt` 替代 |
| `cv2.fillPoly` / `cv2.findContours` | ✅ 必须 try/except |

**禁止** 使用裸 `except Exception:` 或 `except Exception: pass` 静默吞异常 —— 至少记录 `LOGGER.exception()`（附带 traceback）。

---

## pip 依赖管理

### 镜像源

由于默认 PyPI 源在国内下载速度慢，所有 `pip install` 命令 **必须** 使用清华镜像源：

```bash
pip install <package> -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **注意**: 使用裸 `pip install <package>` 可能导致下载超时。禁止不加 `-i` 参数直接安装。
