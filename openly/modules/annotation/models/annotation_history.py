"""标注 Undo/Redo 历史栈。

以 ``AnnotationInstances`` 深拷贝为快照；**一步 = 一次完整实例级操作**
（新建完成 / 删除 / 编辑松手 / 清空 / 快速选区提交 / 铅笔笔触结束），
绘制过程中的顶点与拖拽中间态不入栈。
"""

from __future__ import annotations

import copy

from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class AnnotationHistory:
    """标注实例级撤销/重做栈。

    约定：
    - ``reset``：切图或清空会话时调用，以当前实例为基线并清空栈
    - ``record``：仅在实例级操作完成后调用（见 ``AnnotationTool.emit_change(history=True)``）
    - ``undo`` / ``redo``：返回应恢复的快照；调用方负责写回 Tool
    """

    def __init__(self, max_steps: int = 50) -> None:
        """初始化历史栈。

        Args:
            max_steps: 最大可撤销步数。
        """
        self._max_steps = max(1, max_steps)
        self._undo: list[AnnotationInstances] = []
        self._redo: list[AnnotationInstances] = []
        self._baseline: AnnotationInstances | None = None

    @property
    def can_undo(self) -> bool:
        """是否可撤销。"""
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        """是否可重做。"""
        return bool(self._redo)

    @property
    def undo_depth(self) -> int:
        """当前可撤销步数。"""
        return len(self._undo)

    def reset(self, instances: AnnotationInstances | None) -> None:
        """清空历史并以当前实例为新基线（切图时调用）。

        Args:
            instances: 当前真实标注；``None`` 表示无图像。
        """
        self._undo.clear()
        self._redo.clear()
        self._baseline = copy.deepcopy(instances) if instances is not None else None

    def record(self, instances: AnnotationInstances) -> None:
        """记录一次已完成的变更。

        将旧基线压入 undo，清空 redo，再把当前实例设为新基线。
        若尚无基线（异常路径），仅建立基线不压栈。

        Args:
            instances: 变更后的真实标注。
        """
        if self._baseline is not None:
            self._undo.append(self._baseline)
            if len(self._undo) > self._max_steps:
                self._undo.pop(0)
        self._redo.clear()
        self._baseline = copy.deepcopy(instances)

    def undo(self, current: AnnotationInstances) -> AnnotationInstances | None:
        """撤销一步。

        Args:
            current: 撤销前的当前实例（将压入 redo）。

        Returns:
            应恢复的快照；无法撤销时返回 ``None``。
        """
        if not self._undo:
            return None
        self._redo.append(copy.deepcopy(current))
        snap = self._undo.pop()
        self._baseline = copy.deepcopy(snap)
        return snap

    def redo(self, current: AnnotationInstances) -> AnnotationInstances | None:
        """重做一步。

        Args:
            current: 重做前的当前实例（将压入 undo）。

        Returns:
            应恢复的快照；无法重做时返回 ``None``。
        """
        if not self._redo:
            return None
        self._undo.append(copy.deepcopy(current))
        if len(self._undo) > self._max_steps:
            self._undo.pop(0)
        snap = self._redo.pop()
        self._baseline = copy.deepcopy(snap)
        return snap
