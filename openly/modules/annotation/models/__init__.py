"""标注模型层。"""

from openly.modules.annotation.models.painter_model import PainterModel
from openly.modules.annotation.views.levels_view import LevelsModel
from openly.modules.annotation.views.pencilset_view import PencilSetModel

from openly.modules.annotation.views.fastselect_view import FastSelectModel

__all__ = ["PainterModel", "FastSelectModel", "LevelsModel", "PencilSetModel"]
