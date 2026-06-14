"""实验 View —— 实验列表面板的薄包装。

MVVM 原则：View 拥有自己的控件树，不接收外部传入的裸控件。
通过 ``.widget`` 属性暴露根控件供 shell 嵌入主窗口布局。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Qt, QAbstractListModel, QModelIndex
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListView,
    QLabel, QPushButton, QInputDialog,
)

from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel


class ExperimentListModel(QAbstractListModel):
    """实验列表的 Qt Model（View 层）。"""

    def __init__(self, vm: ExperimentViewModel, parent=None):
        super().__init__(parent)
        self.vm = vm

    def rowCount(self, parent=QModelIndex()):
        return len(self.vm.experiment_names)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        name = self.vm.experiment_names[index.row()]
        if role == Qt.DisplayRole:
            return name
        elif role == Qt.UserRole:
            return self.vm.get_description(name)
        elif role == Qt.ToolTipRole:
            return f"实验: {name}\n描述: {self.vm.get_description(name)}"
        return None


class ExperimentView(QObject):
    """实验面板视图 —— 自包含控件树。

    不接收外部传入的裸控件。通过 ``.widget`` 暴露根控件。
    所有对外通信通过 Signal 完成。
    """

    experiment_selected = Signal(str)

    def __init__(
        self,
        view_model: ExperimentViewModel,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model

        # ── 创建自有控件树 ──
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self._list_view = QListView()
        self._desc_label = QLabel("选择实验查看详情")
        self._desc_label.setWordWrap(True)

        btn_layout = QHBoxLayout()
        self._add_btn = QPushButton("＋ 新建")
        self._remove_btn = QPushButton("－ 删除")
        btn_layout.addWidget(self._add_btn)
        btn_layout.addWidget(self._remove_btn)

        layout.addWidget(self._list_view)
        layout.addWidget(self._desc_label)
        layout.addLayout(btn_layout)

        # ── 设置 Model ──
        self._model = ExperimentListModel(view_model)
        self._list_view.setModel(self._model)

        self._connect()

    @property
    def widget(self) -> QWidget:
        """返回根控件，供 shell 嵌入主窗口布局。"""
        return self._widget

    def _connect(self) -> None:
        """内部信号连接（View 控件 ↔ ViewModel）。"""
        self._list_view.selectionModel().currentChanged.connect(self._on_selection)
        self._add_btn.clicked.connect(self._on_add)
        self._remove_btn.clicked.connect(self._on_remove)
        self.vm.experiment_added.connect(self._refresh)
        self.vm.experiment_removed.connect(self._refresh)
        self.vm.experiment_renamed.connect(lambda *a: self._refresh())
        self.vm.experiment_changed.connect(self._on_changed)

    def _refresh(self) -> None:
        self._model.beginResetModel()
        self._model.endResetModel()

    def _on_selection(self, current, previous) -> None:
        if current.isValid():
            name = self.vm.experiment_names[current.row()]
            self._desc_label.setText(self.vm.get_description(name))

    def _on_add(self) -> None:
        name, ok = QInputDialog.getText(
            self._widget, "新建实验", "实验名称："
        )
        if ok and name:
            self.vm.add_experiment(name)

    def _on_remove(self) -> None:
        idx = self._list_view.currentIndex()
        if idx.isValid():
            name = self.vm.experiment_names[idx.row()]
            self.vm.remove_experiment(name)

    def _on_changed(self, name: str) -> None:
        self.experiment_selected.emit(name)

    def select_experiment(self, name: str) -> None:
        """切换到指定实验。"""
        self.vm.switch_experiment(name)
