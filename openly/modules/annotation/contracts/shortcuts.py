"""标注面板快捷键表。

集中定义序列与语义，由 ``AnnotationPanel`` 统一注册，
避免快捷键散落在 ``keyPressEvent`` / 各 Tool 中。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShortcutBinding:
    """单条快捷键绑定。

    Attributes:
        key: 稳定标识（日志 / 文档用）。
        sequence: ``QKeySequence`` 可解析的序列。
        handler: ``AnnotationPanel`` 上的槽方法名。
        description: 中文说明（Tooltip / 帮助文案）。
    """

    key: str
    sequence: str
    handler: str
    description: str


# 面板级快捷键（WidgetWithChildrenShortcut）
ANNOTATION_SHORTCUTS: tuple[ShortcutBinding, ...] = (
    ShortcutBinding("undo", "Ctrl+Z", "_on_undo_shortcut", "撤销（绘制中撤回顶点）"),
    ShortcutBinding("redo", "Ctrl+Y", "_on_redo_shortcut", "重做"),
    ShortcutBinding("redo_alt", "Ctrl+Shift+Z", "_on_redo_shortcut", "重做（备选）"),
    ShortcutBinding("mode_disable", "Esc", "_on_shortcut_mode_disable", "禁止模式 / 取消绘制"),
    ShortcutBinding("mode_edit", "E", "_on_shortcut_mode_edit", "编辑模式"),
    ShortcutBinding("mode_create", "W", "_on_shortcut_mode_create", "新增模式"),
    ShortcutBinding("pen", "P", "_on_shortcut_pen", "钢笔模式"),
    ShortcutBinding("pencil", "B", "_on_shortcut_pencil", "铅笔模式"),
    ShortcutBinding("pred_to_true", "Ctrl+T", "_on_shortcut_pred_to_true", "预测转真实 (P→T)"),
    ShortcutBinding("next_image", "Right", "_on_shortcut_next_image", "下一张图像"),
    ShortcutBinding("next_image_alt", "Down", "_on_shortcut_next_image", "下一张图像"),
    ShortcutBinding("last_image", "Left", "_on_shortcut_last_image", "上一张图像"),
    ShortcutBinding("last_image_alt", "Up", "_on_shortcut_last_image", "上一张图像"),
)
