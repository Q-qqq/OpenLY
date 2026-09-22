"""训练运行会话 —— 纯数据，无 Qt 依赖。

一次 train / val / predict / export 的进度与剩余时间唯一数据源。
``task`` / ``level`` 跨运行保留；运行态由 ``reset_run()`` 清零。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingRunSession:
    """训练面板当前运行状态。

    ViewModel 写入，进度 Signal 从这里读，避免 VM 散落一堆 ``_epoch_num`` 字段。
    """

    task: str = "detect"
    level: str = ""
    is_training: bool = False
    epoch_num: int = 0
    current_epoch: int = 0
    batches_per_epoch: int = 0
    val_batch_num: int = 0
    predict_total: int = 0
    cycle_start_time: float = 0.0
    train_time: float = 0.0
    last_cycle_time: float = 0.0
    left_time: str = "-:-:-"

    def reset_run(self) -> None:
        """清运行态，保留 ``task`` / ``level``。"""
        self.is_training = False
        self.epoch_num = 0
        self.current_epoch = 0
        self.batches_per_epoch = 0
        self.val_batch_num = 0
        self.predict_total = 0
        self.cycle_start_time = 0.0
        self.train_time = 0.0
        self.last_cycle_time = 0.0
        self.left_time = "-:-:-"
