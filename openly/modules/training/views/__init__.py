"""训练 View 层。"""

from openly.modules.training.views.ParameSchemaDialog import ArgsConfigDialog
from openly.modules.training.views.progress_view import ProgressView
from openly.modules.training.views.extra_args_view import ExtraArgsView
from openly.modules.training.views.run_view import RunView
from openly.modules.training.views.train_view import TrainView

# 向后兼容别名
ArgsConfigView = ArgsConfigDialog

__all__ = ["ArgsConfigDialog", "ArgsConfigView", "ProgressView", "ExtraArgsView", "RunView", "TrainView"]
