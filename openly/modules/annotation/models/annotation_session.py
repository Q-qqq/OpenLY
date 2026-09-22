"""标注会话纯数据模型 —— 无 Qt 依赖。

``mode`` / ``show_pred`` / ``show_true`` / ``current_cls`` / ``class_names``
的唯一数据源。Tool 只读这些字段，ViewModel 负责写入与校验。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openly.modules.annotation.contracts.enums import AnnotationMode


@dataclass
class AnnotationSession:
    """标注会话状态。

    项目级字段（``task`` / ``class_names``）随项目生命周期保留；
    视图级字段（``mode`` / 显示开关 / ``current_cls`` / ``has_image``）
    在 tool 重建或清空画布时复位。
    """

    task: str = ""
    mode: AnnotationMode = AnnotationMode.DISABLED
    show_pred: bool = False
    show_true: bool = True
    class_names: list[str] = field(default_factory=list)
    current_cls: int = 0
    has_image: bool = False

    def reset_view_state(self) -> None:
        """复位视图级状态，保留 ``task`` 与 ``class_names``。"""
        self.mode = AnnotationMode.DISABLED
        self.show_pred = False
        self.show_true = True
        self.current_cls = 0
        self.has_image = False
