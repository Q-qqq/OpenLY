"""类别 View —— 类别列表的完整视图。

从 ``openly/modules/datasets/views/classes_view.py`` 迁移到 annotation 模块。
``ClassItemModel`` + ``ClassStyleDelegate`` + ``ClassesView`` 一并迁移。

MVVM 原则：View 拥有自己的控件树，不接收外部传入的裸控件。
通过 ``.widget`` 属性暴露根控件供 shell 嵌入主窗口布局。
"""

from __future__ import annotations

from PySide6.QtCore import (
    QObject, Qt, Signal, QEvent, QPropertyAnimation, QEasingCurve,
)
from PySide6.QtGui import (
    QStandardItemModel, QStandardItem, QColor, QPainter, QPalette, QAction,
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QListView, QInputDialog, QMessageBox,
    QStyledItemDelegate, QStyle, QApplication, QLineEdit, QMenu,
    QAbstractItemView,
)

from openly.ui.widgets.geometry import generate_distinct_colors


# ═══════════════════════════════════════════════════════════
# ClassItemModel — 支持拖拽排序的类别模型
# ═══════════════════════════════════════════════════════════

class ClassItemModel(QStandardItemModel):
    """支持拖拽排序的类别模型。

    最后一行是"添加按钮"，不可拖拽出但可接收放置。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vm = None       # ClassesViewModel 引用
        self._view = None     # ClassesView 引用（用于更新 UI）

    def set_vm(self, vm) -> None:
        self._vm = vm

    def set_classes_view(self, view) -> None:
        self._view = view

    def supportedDropActions(self):
        return Qt.MoveAction

    def flags(self, index):
        default_flags = super().flags(index)
        if index.isValid() and index.row() < self.rowCount() - 1:
            return Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled | default_flags
        elif index.isValid() and index.row() == self.rowCount() - 1:
            return Qt.ItemIsDropEnabled | default_flags
        else:
            return Qt.ItemIsDropEnabled | default_flags

    def dropMimeData(self, data, action, row, column, parent):
        """处理拖拽排序 —— 弹出确认对话框后执行重排。"""
        if not data.hasFormat("application/x-qabstractitemmodeldatalist"):
            return False

        if row == -1:
            if parent.isValid():
                row = parent.row()
            else:
                return False

        # 阻止拖到"添加按钮"上
        if row >= self.rowCount() - 1:
            return False

        if self._vm is None:
            return super().dropMimeData(data, action, row, column, parent)

        names = self._vm.class_names
        source_row = self._view._list_view.currentIndex().row() if self._view else -1
        if source_row < 0 or source_row >= len(names):
            return False

        direction = "下方" if source_row < row else "上方"
        req = QMessageBox.information(
            None, "种类排序",
            f"请确定是否将\n种类 {names[source_row]}\n移动到\n种类 {names[row]}\n{direction}",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if req != QMessageBox.StandardButton.Ok:
            return False

        result = super().dropMimeData(data, action, row, column, parent)
        if result and action == Qt.MoveAction:
            self._vm.reorder_class(source_row, row)

        return result


# ═══════════════════════════════════════════════════════════
# ClassStyleDelegate — 颜色块 + 类名绘制
# ═══════════════════════════════════════════════════════════

class ClassStyleDelegate(QStyledItemDelegate):
    """自定义绘制委托：左侧颜色块 + 序号 → 右侧类名。

    最后一行渲染为 ⊕ 添加按钮。
    """

    editingFinished = Signal(int, str)  # row, new_text

    def __init__(self, names: list[str], parent=None):
        super().__init__(parent)
        self.hover_row = -1
        self.setNames(names)

    def setNames(self, names: list[str]) -> None:
        self.names = names
        self.colors = generate_distinct_colors(len(self.names))

    def paint(self, painter: QPainter, option, index) -> None:
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return

        row = index.row()
        painter.save()

        # 背景
        style = option.widget.style() if option.widget else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        palette = option.palette

        if row >= len(self.names):
            # ── ⊕ 添加按钮 ──
            font = painter.font()
            font.setPointSize(20)
            painter.setFont(font)
            text_color = palette.color(QPalette.ColorRole.Text)
            painter.setPen(text_color)
            painter.drawText(
                option.rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, "+"
            )
        else:
            # ── 普通类别项 ──
            font = painter.font()
            font.setPointSize(12)
            painter.setFont(font)

            # 颜色块
            color_rect = option.rect.adjusted(5, 5, -option.rect.width() + 45, -5)
            painter.fillRect(color_rect, QColor(*self.colors[row]))

            # 序号
            painter.setPen(Qt.GlobalColor.black)
            painter.drawText(
                color_rect,
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                str(row),
            )

            # 类名
            text_rect = option.rect.adjusted(50, 0, 0, 0)
            text_color = palette.color(QPalette.ColorRole.Text)
            painter.setPen(text_color)
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                self.names[row] if row < len(self.names) else "",
            )

        painter.restore()

    def sizeHint(self, option, _index):
        from PySide6.QtCore import QSize
        return QSize(150, 30)

    def createEditor(self, parent, option, index):
        row = index.row()
        if row >= len(self.names):
            return None  # 最后一行不可编辑
        editor = QLineEdit(parent)
        editor.setStyleSheet("""
            QLineEdit {
                border-radius: 4px;
                padding: 2px;
                font-size: 15px;
            }
        """)
        return editor

    def setEditorData(self, editor, index):
        row = index.row()
        if row < len(self.names):
            editor.setText(self.names[row])

    def setModelData(self, editor, model, index):
        row = index.row()
        new_text = editor.text()
        self.editingFinished.emit(row, new_text)

    def updateEditorGeometry(self, editor, option, index):
        text_rect = option.rect.adjusted(50, 0, 0, 0)
        editor.setGeometry(text_rect)


# ═══════════════════════════════════════════════════════════
# ClassesView — 类别列表视图（动画、上下文菜单、编辑）
# ═══════════════════════════════════════════════════════════

class ClassesView(QObject):
    """类别管理视图 —— 自包含控件树。

    功能：
    - 拖拽排序（ClassItemModel）
    - 颜色块绘制（ClassStyleDelegate）
    - 开/关动画（QPropertyAnimation）
    - 右键上下文菜单（插入上方/下方、删除、固定）
    - 双击 / 行内编辑重命名
    - 单击最后一行新增类别
    """

    class_double_clicked = Signal(object)  # QModelIndex

    def __init__(
        self,
        view_model,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model
        self._fixed = False

        # ── 自有控件树 ──
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self._list_view = QListView()
        self._model = ClassItemModel()
        self._model.set_vm(view_model)
        self._model.set_classes_view(self)
        self._list_view.setModel(self._model)
        layout.addWidget(self._list_view)

        # ── 委托（初始空列表，init_project 时重建） ──
        self._delegate: ClassStyleDelegate | None = None

        # ── 配置 QListView ──
        self._list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list_view.customContextMenuRequested.connect(self._show_context_menu)
        self._list_view.setMaximumWidth(0)
        self._list_view.horizontalScrollBar().hide()
        self._list_view.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked |
            QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self._list_view.setDragEnabled(True)
        self._list_view.setAcceptDrops(True)
        self._list_view.setDropIndicatorShown(True)
        self._list_view.setDefaultDropAction(Qt.MoveAction)
        self._list_view.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list_view.installEventFilter(self)
        self._list_view.clicked.connect(self._on_click)

        # ── 动画 ──
        self._open_anim: QPropertyAnimation | None = None
        self._close_anim: QPropertyAnimation | None = None

        # ── ViewModel → View ──
        self.vm.classes_changed.connect(self._rebuild)

        # 初始构建
        self._rebuild()

    @property
    def widget(self) -> QWidget:
        return self._widget

    @property
    def delegate(self) -> ClassStyleDelegate | None:
        return self._delegate

    # ── 构建 / 刷新 ──

    def _rebuild(self) -> None:
        """完全重建列表（init_project 或类别增删时调用）。"""
        self._model.removeRows(0, self._model.rowCount())
        names = self.vm.class_names
        self._delegate = ClassStyleDelegate(names, self._list_view)
        self._list_view.setItemDelegate(self._delegate)
        self._delegate.editingFinished.connect(self._on_editing_finished)

        for _ in range(len(names) + 1):  # +1 = 添加按钮
            self._model.appendRow(QStandardItem(""))

    def _refresh(self, _=None) -> None:
        """轻量刷新 —— 更新委托中的名称和颜色。"""
        if self._delegate:
            self._delegate.setNames(self.vm.class_names)

    # ── 交互 ──

    def _on_click(self) -> None:
        cls = self._list_view.currentIndex().row()
        if cls == self._model.rowCount() - 1:
            self._add_class()

    def _add_class(self) -> None:
        name, ok = QInputDialog.getText(self._widget, "新增种类", "新种类名称：", text="")
        if ok and name:
            self.vm.add_class(name)
            self._model.appendRow(QStandardItem(""))
            self._rebuild()
        elif ok and not name:
            QMessageBox.warning(self._widget, "提示", "种类名称不能为空")

    def _on_editing_finished(self, row: int, new_text: str) -> None:
        """行内编辑完成 → 重命名。"""
        new_text = new_text.strip()
        names = self.vm.class_names
        if row >= len(names):
            return
        if not new_text:
            QMessageBox.warning(self._widget, "提示", "种类名称不能为空")
            return
        if new_text in names and new_text != names[row]:
            QMessageBox.warning(self._widget, "提示", "种类名称已存在")
            return
        self.vm.rename_class_at(row, new_text)
        self._refresh()

    # ── 右键菜单 ──

    def _show_context_menu(self, pos) -> None:
        index = self._list_view.indexAt(pos)
        menu = QMenu(self._widget)

        fixed_action = QAction("固定", menu, checkable=True, checked=self._fixed)
        fixed_action.triggered.connect(self._toggle_fixed)

        if not index.isValid() or index.row() >= self._model.rowCount() - 1:
            menu.addAction(fixed_action)
        else:
            up_action = QAction("向上插入", menu)
            down_action = QAction("向下插入", menu)
            delete_action = QAction("删除", menu)
            up_action.triggered.connect(lambda: self._insert_class_above(index.row()))
            down_action.triggered.connect(lambda: self._insert_class_below(index.row()))
            delete_action.triggered.connect(lambda: self._delete_class(index.row()))
            menu.addActions([up_action, down_action, delete_action, fixed_action])

        menu.exec(self._list_view.mapToGlobal(pos))

    def _toggle_fixed(self) -> None:
        self._fixed = not self._fixed

    def _insert_class_above(self, row: int) -> None:
        name, ok = QInputDialog.getText(self._widget, "向上插入新种类", "新种类名称：", text="")
        if ok and name:
            self.vm.insert_class(row, name)
            self._model.appendRow(QStandardItem(""))
            self._rebuild()
        elif ok and not name:
            QMessageBox.warning(self._widget, "提示", "种类名称不能为空")

    def _insert_class_below(self, row: int) -> None:
        name, ok = QInputDialog.getText(self._widget, "向下插入新种类", "新种类名称：", text="")
        if ok and name:
            self.vm.insert_class(row + 1, name)
            self._model.appendRow(QStandardItem(""))
            self._rebuild()
        elif ok and not name:
            QMessageBox.warning(self._widget, "提示", "种类名称不能为空")

    def _delete_class(self, row: int) -> None:
        name = self.vm.class_names[row]
        req = QMessageBox.information(
            self._widget, "删除种类",
            f"请确定是否将种类 {name} 删除\n届时所有该种类标签将全部被删除",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        if req == QMessageBox.StandardButton.Ok:
            self.vm.remove_class_at(row)
            self._model.removeRow(row)
            self._rebuild()

    # ── 动画 ──

    def show_class(self, cls: int) -> None:
        """选中指定类别并展开面板。"""
        index = self._model.index(cls, 0)
        if index.isValid():
            self._list_view.setCurrentIndex(index)
            self._list_view.scrollTo(index, QListView.ScrollHint.PositionAtCenter)

        if self._list_view.width() == 170:
            self._close()
        elif 0 < self._list_view.width() < 150:
            return
        else:
            self._open()

    def _open(self) -> None:
        self._open_anim = QPropertyAnimation(self._list_view, b"maximumWidth", self._list_view.parent())
        self._open_anim.setStartValue(self._list_view.maximumWidth())
        self._open_anim.setEndValue(170)
        self._open_anim.setDuration(500)
        self._open_anim.setEasingCurve(QEasingCurve.Type.OutCirc)
        self._open_anim.finished.connect(lambda: setattr(self, '_open_anim', None))
        self._open_anim.start()

    def _close(self) -> None:
        if self._fixed:
            return
        self._close_anim = QPropertyAnimation(self._list_view, b"maximumWidth", self._list_view.parent())
        self._close_anim.setStartValue(self._list_view.maximumWidth())
        self._close_anim.setEndValue(0)
        self._close_anim.setDuration(200)
        self._close_anim.setEasingCurve(QEasingCurve.Type.OutCirc)
        self._close_anim.finished.connect(lambda: setattr(self, '_close_anim', None))
        self._close_anim.start()

    # ── EventFilter ──

    def eventFilter(self, obj, event) -> bool:
        if obj == self._list_view and event.type() == QEvent.Type.Leave and self._list_view.maximumWidth() > 120:
            active_popup = QApplication.activePopupWidget()
            if active_popup is None:
                self._close()
        return super().eventFilter(obj, event)
