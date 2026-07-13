"""YOLO 姿态估计（关键点检测）训练器。

重写预测结果提取钩子以处理关键点数据。
"""

from __future__ import annotations

from typing import Any

from openly.modules.training.models.yolo.yolo_model import YoloModel


class YoloKeypoints(YoloModel):
    """YOLO 姿态估计训练器。

    关键点任务在预测结果中额外提取 keypoints 字段，
    其他逻辑与检测任务一致。
    """
    def _hook_supports_sahi(self) -> bool:
        """关键点任务不支持 SAHI 切片。"""
        return False
