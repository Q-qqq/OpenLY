"""训练 ViewModel 层。"""

from openly.modules.training.viewmodels.training_vm import TrainingViewModel
from openly.modules.training.viewmodels.run_vm import RunViewModel
from openly.modules.training.viewmodels.extra_args_vm import ExtraArgsViewModel
from openly.modules.training.viewmodels.progress_vm import ProgressViewModel

# 向后兼容：ArgsConfigViewModel 已整合到 ArgsConfigDialog
from openly.modules.training.views.ParameSchemaDialog import ArgsConfigDialog as ArgsConfigViewModel  # noqa: F401

__all__ = [
    "TrainingViewModel",
    "RunViewModel",
    "ArgsConfigViewModel",
    "ExtraArgsViewModel",
    "ProgressViewModel",
]
