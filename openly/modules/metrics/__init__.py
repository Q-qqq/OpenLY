"""指标模块 —— 损失/PR/mAP 图表和混淆矩阵显示。

从 ``APP.Ops.plot_metrics.PlotMetrics`` 迁移。
"""

from openly.modules.metrics.viewmodels import MetricsViewModel
from openly.modules.metrics.views import MetricsView
from openly.modules.metrics.metrics_service import MetricsService

__all__ = ["MetricsViewModel", "MetricsView", "MetricsService"]
