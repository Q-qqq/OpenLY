"""标注工具插件包 —— 自包含的标注辅助功能。

每个 Plugin 继承 ``FramelessDialog``，捆绑 mixin 状态/逻辑 + ViewModel 参数/计算 + Dialog UI。
Tool 通过 ``plugins = [...]`` 类属性声明，Panel 通过 ``tool.get_plugin("xxx").show()`` 显示弹窗。
"""

from __future__ import annotations

from openly.modules.annotation.views.annotationtools.plugins.base import AnnotationPlugin
from openly.modules.annotation.views.annotationtools.plugins.levels_plugin import LevelsPlugin
from openly.modules.annotation.views.annotationtools.plugins.fast_select_plugin import FastSelectPlugin
from openly.modules.annotation.views.annotationtools.plugins.pencil_plugin import PencilPlugin

__all__ = ["AnnotationPlugin", "LevelsPlugin", "FastSelectPlugin", "PencilPlugin"]
