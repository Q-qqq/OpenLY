"""标注 View 层。

所有 View 均接受对应的 ViewModel 作为构造函数参数，遵循 MVVM 架构。
"""

from openly.modules.annotation.views.annotation_panel import AnnotationPanel
from openly.modules.annotation.views.pencilset_view import PencilSetDialog
from openly.modules.annotation.views.levels_view import LevelsAugmentDialog
from openly.modules.annotation.views.fastselect_view import FastSelectDialog

__all__ = [
    "AnnotationPanel",
    "PencilSetDialog",
    "LevelsAugmentDialog",
    "FastSelectDialog",
]
