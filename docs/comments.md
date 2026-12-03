OpenLY 项目规范的一部分。索引与始终生效的短规则见 [CLAUDE.md](../CLAUDE.md)。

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
from openly.share.Pathes import PATHES
from openly.ui.widgets.labels import ...
from openly.modules.xxx.views import ...
```

规则：

- 各组之间 **不** 加空行分隔
- 多行 import 使用括号分组，而非反斜杠换行
- 本地模块按 `core` → `share` → `ui` → `modules` 顺序排列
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
