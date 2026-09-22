"""OpenLY 核心模块 —— MVVM 基础设施。

提供 ViewModel 属性变更通知基类 ``Observable``。
设置数据类请从 ``openly.shell.contracts`` /
``openly.modules.experiments.contracts`` 导入。
"""

from openly.core.observable import Observable

__all__ = ["Observable"]
