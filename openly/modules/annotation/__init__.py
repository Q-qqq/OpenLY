"""标注模块 —— 图像标注工具（画笔、铅笔、色阶、快速选择、类别管理）。

遵循 MVVM 架构：
- ``views/``: ``AnnotationPanel``, ``PencilSetDialog``, ``LevelsAugmentDialog``, ``FastSelectDialog``
"""

from openly.modules.annotation.views import (
    AnnotationPanel,
    PencilSetDialog,
    LevelsAugmentDialog,
    FastSelectDialog,
)
from openly.modules.annotation.annotation_service import AnnotationService

__all__ = [
    "AnnotationPanel",
    "PencilSetDialog",
    "LevelsAugmentDialog",
    "FastSelectDialog",
    "AnnotationService",
]
