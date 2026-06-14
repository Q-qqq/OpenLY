"""指标 View —— MetricsViewModel 对应的视图容器。

不直接继承 FramelessDialog（指标内嵌在主窗口的 Tab 中），仅作为 ViewModel 的 View 容器。
"""

from PySide6.QtCore import QObject


class MetricsView(QObject):
    """指标视图容器 —— 持有 PgPlotWidget 和 ConfusionMatrixLabel 的引用。

    ViewModel 已直接管理图表控件，View 仅负责提供容器引用。
    完整解耦待 Qt .ui 文件迁移后实现。
    """
    pass
