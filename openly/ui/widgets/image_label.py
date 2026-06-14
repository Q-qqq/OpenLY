"""已弃用 —— 请改用 ``openly.ui.widgets.labels``。

为保持向后兼容，从新位置重新导出。
"""

import warnings

from openly.ui.widgets.labels.size_label import QSizeLabel
from openly.ui.widgets.labels.transformer_label import QTransformerLabel
from openly.ui.widgets.labels.fast_select_label import QFastSelectLabel

warnings.warn(
    "openly.ui.widgets.image_label 已弃用，请从 openly.ui.widgets.labels 导入",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["QSizeLabel", "QTransformerLabel", "QFastSelectLabel"]
