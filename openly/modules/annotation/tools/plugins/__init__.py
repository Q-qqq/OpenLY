"""标注工具插件包 —— 纯逻辑 QObject 插件。

每个 Plugin 继承 ``AnnotationPlugin``（QObject），UI 对话框位于 ``views/dialogs/``。
Tool 通过 ``plugins = [...]`` 声明插件；Panel 通过 ``_dialog_for`` 创建并显示 Dialog。
"""

from __future__ import annotations

from openly.modules.annotation.tools.plugins.base import AnnotationPlugin
from openly.modules.annotation.tools.plugins.levels_plugin import LevelsPlugin
from openly.modules.annotation.tools.plugins.fast_select_plugin import FastSelectPlugin
from openly.modules.annotation.tools.plugins.pencil_plugin import PencilPlugin

__all__ = ["AnnotationPlugin", "LevelsPlugin", "FastSelectPlugin", "PencilPlugin"]
