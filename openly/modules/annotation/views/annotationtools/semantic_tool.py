"""SemanticTool —— 语义分割标注工具（继承 SegmentTool）。

多边形绘制能力完全复用 SegmentTool（钢笔/铅笔/快速选区），
语义分割的差异行为（ignore 置灰）集中在本类，基类保持通用。
"""

from __future__ import annotations

from PySide6.QtGui import QColor

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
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
    # Instances 加载
    # ═══════════════════════════════════════════════════════

    def load_instances(
        self,
        true_instances: AnnotationInstances | None = None,
        pred_instances: AnnotationInstances | None = None,
    ) -> None:
        """加载标注实例。

        在父类基础上将 ignore（最后一个种类）调色板置灰，
        使 ignore 多边形的填充/顶点/光标/铅笔取色与普通种类区分。

        Args:
            true_instances: 真实标注实例。
            pred_instances: 预测标注实例。
        """
        super().load_instances(true_instances, pred_instances)
        if len(self._qcolors) >= 2:
            self._colors[-1] = [96, 96, 96]
            self._qcolors[-1] = QColor(96, 96, 96)
