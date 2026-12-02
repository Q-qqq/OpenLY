"""PencilSetDialog —— 铅笔笔触参数弹窗。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt

from openly.ui.framework.base_dialog import FramelessDialog
from openly.modules.annotation.services.pencil_service import PencilService
from openly.modules.annotation.views import pencil_setQT_ui

if TYPE_CHECKING:
    from openly.modules.annotation.tools.plugins.pencil_plugin import PencilPlugin


class PencilSetDialog(FramelessDialog):
    """铅笔设置对话框 —— UI 与 PencilPlugin 分离。"""

    def __init__(self, plugin: PencilPlugin, parent=None) -> None:
        """初始化对话框。

        Args:
            plugin: 绑定的 PencilPlugin。
            parent: Qt 父窗口。
        """
        super().__init__(parent)
        self._plugin = plugin

        self.ui = pencil_setQT_ui.Ui_Dialog()
        self.ui.setupUi(self)
        self.init_ui()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self._connect()

    def showEvent(self, event) -> None:
        """显示前同步笔触上限与模式到控件。"""
        img = self._plugin.img
        max_sz = PencilService.get_max_pencil_size(img)

        self.ui.Pencil_size_hs.setMaximum(max_sz)
        self.ui.Pencil_size_sb.setMaximum(max_sz)
        size = min(self._plugin.brush_size, max_sz)
        self.ui.Pencil_size_hs.blockSignals(True)
        self.ui.Pencil_size_sb.blockSignals(True)
        self.ui.Pencil_size_hs.setValue(size)
        self.ui.Pencil_size_sb.setValue(size)
        self.ui.Pencil_size_hs.blockSignals(False)
        self.ui.Pencil_size_sb.blockSignals(False)
        self._plugin.set_brush_size(size)

        if self._plugin.brush_mode == "add":
            self.ui.Pencil_add_rb.setChecked(True)
        else:
            self.ui.Pencil_sub_pb.setChecked(True)

        shape_buttons = {
            "circle": self.ui.Pencil_circle_rb,
            "square": self.ui.Pencil_square_rb,
            "triangle": self.ui.Pencil_triangle_rb,
        }
        shape_buttons.get(self._plugin.brush_shape, self.ui.Pencil_circle_rb).setChecked(True)

        super().showEvent(event)

    def _connect(self) -> None:
        """建立 UI 控件信号 → 插件的连接。"""
        self.ui.Pencil_add_rb.clicked.connect(
            lambda: self._plugin.set_brush_mode("add")
        )
        self.ui.Pencil_sub_pb.clicked.connect(
            lambda: self._plugin.set_brush_mode("sub")
        )
        self.ui.Pencil_size_hs.valueChanged.connect(self._plugin.set_brush_size)
        self.ui.Pencil_circle_rb.clicked.connect(
            lambda: self._plugin.set_brush_shape("circle")
        )
        self.ui.Pencil_square_rb.clicked.connect(
            lambda: self._plugin.set_brush_shape("square")
        )
        self.ui.Pencil_triangle_rb.clicked.connect(
            lambda: self._plugin.set_brush_shape("triangle")
        )
