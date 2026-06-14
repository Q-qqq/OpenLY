"""标注 View 层。"""

from openly.modules.annotation.views.canvas_view import AnnotationCanvasView
from openly.modules.annotation.views.annotation_panel import AnnotationPanel
from openly.modules.annotation.views.pencilset_view import PencilSetView
from openly.modules.annotation.views.levels_view import LevelsAugmentView
from openly.modules.annotation.views.fastselect_view import FastSelectView
from openly.modules.annotation.views.classes_view import ClassesView

__all__ = [
    "AnnotationCanvasView",
    "AnnotationPanel",
    "PencilSetView",
    "LevelsAugmentView",
    "FastSelectView",
    "ClassesView",
]
