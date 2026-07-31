"""标注 View 层。

所有 View 均接受对应的 ViewModel 作为构造函数参数，遵循 MVVM 架构。
弹窗已迁移为 Plugin（annotationtools/plugins/），Panel 直接通过 tool.get_plugin() 显示。
"""

from openly.modules.annotation.views.annotation_panel import AnnotationPanel

__all__ = [
    "AnnotationPanel",
]
