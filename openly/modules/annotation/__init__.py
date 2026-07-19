"""标注模块 —— 图像标注工具（画笔、铅笔、色阶、快速选择、类别管理）。

遵循 MVVM 架构：
- ``viewmodels/``: ``AnnotationViewModel``, ``FastSelectViewModel``, ``LevelsAugmentViewModel``, ``PencilSetViewModel``
- ``views/``: ``AnnotationPanel``, ``PencilSetDialog``, ``LevelsAugmentDialog``, ``FastSelectDialog``
"""

from openly.modules.annotation.viewmodels import (
    AnnotationViewModel,
    FastSelectViewModel,
    LevelsAugmentViewModel,
    PencilSetViewModel,
)
from openly.modules.annotation.views import (
    AnnotationPanel,
    PencilSetDialog,
    LevelsAugmentDialog,
    FastSelectDialog,
)

__all__ = [
    "AnnotationViewModel",
    "FastSelectViewModel",
    "LevelsAugmentViewModel",
    "PencilSetViewModel",
    "AnnotationPanel",
    "PencilSetDialog",
    "LevelsAugmentDialog",
    "FastSelectDialog",
]
