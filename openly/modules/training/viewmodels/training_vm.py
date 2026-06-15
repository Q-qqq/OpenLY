"""训练 ViewModel —— 将 ultralytics 事件桥接到 Qt。

监听 ``LOGGER`` 信号和 ``PROGRESS_BAR`` 状态，桥接到 Qt 控件。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from openly.core.observable import Observable


class TrainingViewModel(Observable):
    """训练/验证/预测/导出的 ViewModel。

    桥接 ultralytics 原生事件（LOGGER/PROGRESS_BAR）到 Qt 信号。
    """

    progress_updated = Signal(int, str)
    log_message = Signal(str)
    training_finished = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        yolo_model,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = yolo_model

    # 训练/验证/预测/导出方法直接委托给 YoloModel，
    # YoloModel 内部已使用 ultralytics 原生 @threaded / TryExcept / PROGRESS_BAR
