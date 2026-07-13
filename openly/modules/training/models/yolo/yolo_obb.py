"""YOLO 旋转框（OBB）训练器。

重写预测结果提取钩子以处理旋转框数据（使用 obb 字段而非 boxes）。
"""

from __future__ import annotations

from typing import Any

from openly.modules.training.models.yolo.yolo_model import YoloModel


class YoloOBB(YoloModel):
    """YOLO 旋转框（OBB）训练器。

    OBB 任务使用旋转边界框，预测时从 result.obb 字段提取数据。
    """

