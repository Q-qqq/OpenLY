"""训练模型层 —— 使用 ultralytics 原生 callbacks/threaded/TryExcept/PROGRESS_BAR。

薄包装 ultralytics YOLO/RTDETR，不重新发明回调机制。
"""

from openly.modules.training.models.yolo_model import YoloModel
from openly.modules.training.models.slice_results import SliceResults

__all__ = ["YoloModel", "SliceResults"]
