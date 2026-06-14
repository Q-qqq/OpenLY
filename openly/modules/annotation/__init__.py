"""标注模块 —— 图像标注工具（画笔、铅笔、色阶、快速选择、类别管理）。

遵循 MVVM 架构：
- ``models/``: ``PainterModel``, ``FastSelectModel``, ``LevelsModel``, ``PencilSetModel``
- ``viewmodels/``: ``PainterViewModel``, ``PencilSetViewModel``, ``LevelsAugmentViewModel``, ``FastSelectViewModel``, ``ClassesViewModel``
- ``views/``: ``AnnotationCanvasView``, ``AnnotationPanel``, ``PencilSetView``, ``LevelsAugmentView``, ``FastSelectView``, ``ClassesView``
"""

from openly.modules.annotation.models import (
    PainterModel,
    FastSelectModel,
    LevelsModel,
    PencilSetModel,
)
from openly.modules.annotation.viewmodels import (
    PainterViewModel,
    PencilSetViewModel,
    LevelsAugmentViewModel,
    FastSelectViewModel,
    ClassesViewModel,
)
from openly.modules.annotation.views import (
    AnnotationCanvasView,
    AnnotationPanel,
    PencilSetView,
    LevelsAugmentView,
    FastSelectView,
    ClassesView,
)

__all__ = [
    "PainterModel",
    "FastSelectModel",
    "LevelsModel",
    "PencilSetModel",
    "PainterViewModel",
    "PencilSetViewModel",
    "LevelsAugmentViewModel",
    "FastSelectViewModel",
    "ClassesViewModel",
    "AnnotationCanvasView",
    "AnnotationPanel",
    "PencilSetView",
    "LevelsAugmentView",
    "FastSelectView",
    "ClassesView",
]
