"""YoloModel Mixin —— 钩子、回调、参数、预测 I/O、SAHI。"""

from __future__ import annotations

from openly.modules.training.models.yolo.mixins.callbacks import YoloCallbackMixin
from openly.modules.training.models.yolo.mixins.hooks import YoloHooksMixin
from openly.modules.training.models.yolo.mixins.params import YoloParamMixin
from openly.modules.training.models.yolo.mixins.predict_io import YoloPredictIoMixin
from openly.modules.training.models.yolo.mixins.sahi import YoloSahiMixin

__all__ = [
    "YoloCallbackMixin",
    "YoloHooksMixin",
    "YoloParamMixin",
    "YoloPredictIoMixin",
    "YoloSahiMixin",
]
