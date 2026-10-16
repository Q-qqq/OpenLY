"""标注模块 —— 图像标注工具（画笔、铅笔、色阶、快速选择、类别管理）。

遵循 MVVM 架构：
- ``models/``: ``AnnotationSession``
- ``viewmodels/``: ``AnnotationViewModel``
- ``views/``: ``AnnotationPanel``
- ``tools/``: 标注 Tool 与 Plugin（纯逻辑）
- ``views/dialogs/``: 插件弹窗（由 Panel 持有）
"""

from openly.modules.annotation.viewmodels import AnnotationViewModel
from openly.modules.annotation.views import AnnotationPanel

__all__ = [
    "AnnotationViewModel",
    "AnnotationPanel",
]
