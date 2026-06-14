"""共享的 Label 基础 Mixin —— 提供 paintEvent/draw 模式和通用初始化。"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QMessageBox


class LabelPainterMixin:
    """为 QLabel 子类提供统一的 paintEvent 包装和初始化设置。

    使用方式::

        class MyLabel(LabelPainterMixin, QLabel):
            def __init__(self, parent):
                super().__init__(parent)
                self._init_label_common()

            def draw(self, painter: QPainter) -> None:
                # 在此实现具体绘制逻辑
                pass
    """

    def _init_label_common(self) -> None:
        """初始化鼠标追踪和焦点策略（替代子类中的重复代码）。"""
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)

    def paintEvent(self, event) -> None:
        """统一的 paintEvent —— try/except 包裹并调用 self.draw(painter)。"""
        painter = QPainter(self)
        try:
            self.draw(painter)
        except Exception as e:
            QMessageBox.warning(None, "警告", str(e))
        painter.end()

    def draw(self, painter: QPainter) -> None:
        """绘制钩子 —— 子类重写此方法实现具体绘制逻辑。"""
        pass
