"""标注 View 层。

所有 View 均接受对应的 ViewModel 作为构造函数参数，遵循 MVVM 架构。
插件逻辑在 ``tools/plugins/``；弹窗在 ``views/dialogs/``，由 Panel 持有。
"""

from openly.modules.annotation.views.annotation_panel import AnnotationPanel

__all__ = [
    "AnnotationPanel",
]
