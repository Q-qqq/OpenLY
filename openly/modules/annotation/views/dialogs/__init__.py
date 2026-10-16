"""标注模块对话框 —— 与 Plugin 逻辑分离的 FramelessDialog。"""

from __future__ import annotations

from openly.modules.annotation.views.dialogs.fast_select_dialog import FastSelectDialog
from openly.modules.annotation.views.dialogs.levels_dialog import LevelsDialog
from openly.modules.annotation.views.dialogs.pencil_set_dialog import PencilSetDialog

__all__ = ["FastSelectDialog", "LevelsDialog", "PencilSetDialog"]
