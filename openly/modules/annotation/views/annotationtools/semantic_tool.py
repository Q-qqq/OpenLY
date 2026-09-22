"""SemanticTool —— 语义分割标注工具（继承 SegmentTool）。

多边形绘制能力完全复用 SegmentTool（钢笔/铅笔/快速选区），
语义分割的差异行为（ignore 置灰）集中在本类，基类保持通用。
"""

from __future__ import annotations

from PySide6.QtGui import QColor

from openly.modules.annotation.views.annotationtools.segment_tool import SegmentTool


class SemanticTool(SegmentTool):
    """语义分割标注 Tool —— 复用 SegmentTool 的多边形绘制。

    与 segment 的差异：
    - task 固定为 ``"semantic"``
    - ignore（最后一个种类）绘制为灰色，区别于普通种类

    属性:
        task (str): 任务类型，固定为 ``"semantic"``。
    """

    task: str = "semantic"

    # ═══════════════════════════════════════════════════════
    # Instances 加载 / 颜色表
    # ═══════════════════════════════════════════════════════

    def apply_class_names(self, names: list[str]) -> None:
        """重建颜色表，并将 ignore（最后一个种类）置灰。

        Args:
            names: 项目级类别名称列表。
        """
        super().apply_class_names(names)
        if len(self._qcolors) >= 2:
            self._colors[-1] = [96, 96, 96]
            self._qcolors[-1] = QColor(96, 96, 96)
