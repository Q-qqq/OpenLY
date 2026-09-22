"""标注模块 ViewModel 层。

提供标注会话状态管理（AnnotationViewModel），会话数据在 ``AnnotationSession``。
子功能参数管理已迁移为 Plugin（annotationtools/plugins/）。
"""

from openly.modules.annotation.viewmodels.annotation_vm import AnnotationViewModel

__all__ = [
    "AnnotationViewModel",
]
