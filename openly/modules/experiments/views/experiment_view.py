"""实验 View —— 实验列表面板的完整包装。

MVVM 原则：View 拥有自己的控件树，不接收外部传入的裸控件。
通过 ``.widget`` 属性暴露根控件供 shell 嵌入主窗口布局。

从 ``APP.Ops.experiments.ExperimentsTool`` 迁移。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QWidget, QMenu, QTextEdit

from openly.modules.experiments.viewmodels.experiment_list_vm import ExperimentListModel
from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
from openly.modules.experiments.views.experiment_delegate import ExperimentDelegate
from openly.modules.experiments.views import experimentQT_ui


class ExperimentView(QObject):
    """实验面板视图 —— 自包含控件树。

    不接收外部传入的裸控件。通过 ``.widget`` 暴露根控件。
    所有对外通信通过 Signal 完成。
    """

    experiment_selected = Signal(str)
    status_message = Signal(str)

    def __init__(
        self,
        view_model: ExperimentViewModel,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.vm = view_model

        # ── 创建根 widget 并加载 Designer UI ──
        self._widget = QWidget()
        self.ui = experimentQT_ui.Ui_Experiment()
        self.ui.setupUi(self._widget)

        # ── 设置 Model 和 Delegate ──
        self._list_model = ExperimentListModel()
        self.ui.experiments_lv.setModel(self._list_model)
        self._list_delegate = ExperimentDelegate()
        self.ui.experiments_lv.setItemDelegate(self._list_delegate)

        # ── 描述编辑状态 ──
        self._desc_editing = False
        self._current_selected_name: str | None = None

        self._connect()

        # ── 初始数据同步 ──
        self._sync_list_model()

    # ═══════════════════════════════════════════════════════
    # 公开属性
    # ═══════════════════════════════════════════════════════

    @property
    def widget(self) -> QWidget:
        """返回根控件，供 shell 嵌入主窗口布局。"""
        return self._widget

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """内部信号连接（View ↔ ViewModel）。

        UI 控件直连 VM 方法，VM 信号驱动 View UI 更新。
        """
        # ── 控件 → VM（直连，无中间方法）──
        self.ui.experiments_lv.selectionModel().currentChanged.connect(self._on_selection)
        self.ui.add_pb.clicked.connect(self.vm.add_experiment)
        self.ui.desc_l.mouseDoubleClickEvent = self._on_desc_double_click
        self.ui.experiments_lv.customContextMenuRequested.connect(self._on_context_menu)
        self._list_model.rename_requested.connect(self._on_rename_requested)

        # ── VM 增删改信号 → View UI 更新 ──
        self.vm.experiments_changed.connect(self._sync_list_model)
        self.vm.experiment_added.connect(self._on_vm_experiment_added)
        self.vm.experiment_removed.connect(self._on_vm_experiment_removed)
        self.vm.experiment_renamed.connect(self._on_vm_experiment_renamed)
        self.vm.experiment_copied.connect(self._on_vm_experiment_copied)

    # ═══════════════════════════════════════════════════════
    # 列表模型数据同步
    # ═══════════════════════════════════════════════════════

    def _sync_list_model(self) -> None:
        """从 ViewModel 同步实验数据到列表模型。"""
        names = self.vm.experiment_names
        descriptions = {name: self.vm.get_description(name) for name in names}
        self._list_model.set_experiments(names, descriptions)

    # ═══════════════════════════════════════════════════════
    # 选择处理
    # ═══════════════════════════════════════════════════════

    def _on_selection(self, current, previous) -> None:
        """列表项选择变化 → 更新描述 + 切换实验。

        训练中禁止切换。
        """
        if not current.isValid():
            return

        name = self.vm.experiment_names[current.row()]

        # 更新描述显示（编辑中不覆盖）
        if not self._desc_editing:
            self.ui.desc_l.setText(self.vm.get_description(name))

        self._current_selected_name = name

        # 切换实验（VM 内部检查训练状态）
        if self.vm.switch_experiment(name):
            self.experiment_selected.emit(name)

    # ═══════════════════════════════════════════════════════
    # 选择 / 重命名
    # ═══════════════════════════════════════════════════════

    def _on_rename_requested(self, old_name: str, new_name: str) -> None:
        """ListModel 重命名信号 → 委托 VM，成功后由 ``experiment_renamed`` 驱动刷新。"""
        self.vm.rename_experiment(old_name, new_name)

    def _select_by_name(self, name: str) -> bool:
        """内部：根据名称选中并切换实验。"""
        if not name or name not in self.vm.experiment_names:
            return False

        if self.vm.is_training:
            self.status_message.emit("训练正在进行中，无法切换实验！")
            return False

        row = self.vm.experiment_names.index(name)
        index = self._list_model.index(row)
        self.ui.experiments_lv.setCurrentIndex(index)
        # selection change 信号会自动触发 _on_selection → switch_experiment
        return True

    def _start_rename(self) -> None:
        """触发当前选中项的行内重命名编辑。"""
        current = self.ui.experiments_lv.currentIndex()
        if current.isValid():
            self.ui.experiments_lv.edit(current)

    # ═══════════════════════════════════════════════════════
    # 描述行内编辑
    # ═══════════════════════════════════════════════════════

    def _on_desc_double_click(self, _event) -> None:
        """双击描述标签 → 替换为 QTextEdit 行内编辑。

        Esc 取消，Enter 保存，失去焦点自动保存。
        """
        if self._current_selected_name is None:
            return

        self._desc_editing = True
        current_desc = self.ui.desc_l.text()

        # 创建编辑器
        text_edit = QTextEdit()
        text_edit.setStyleSheet("QTextEdit { border: none; }")
        text_edit.setPlainText(current_desc)
        text_edit.setWordWrapMode(
            text_edit.wordWrapMode().__class__.WrapAtWordBoundaryOrAnywhere
        )

        # 替换 QLabel → QTextEdit
        parent_layout = self.ui.desc_l.parent().layout()
        if parent_layout:
            text_edit.setParent(self.ui.desc_l.parent())
            parent_layout.replaceWidget(self.ui.desc_l, text_edit)
            self.ui.desc_l.hide()
            text_edit.show()
            text_edit.setFocus()
            text_edit.selectAll()
        else:
            text_edit.setParent(self.ui.desc_l.parent())
            text_edit.setGeometry(self.ui.desc_l.geometry())
            self.ui.desc_l.hide()
            text_edit.show()
            text_edit.setFocus()
            text_edit.selectAll()

        # ── 完成编辑 ──
        def finish_editing() -> None:
            nonlocal current_desc
            new_desc = text_edit.toPlainText()

            # 恢复 QLabel
            if parent_layout:
                parent_layout.replaceWidget(text_edit, self.ui.desc_l)
            text_edit.deleteLater()
            self.ui.desc_l.show()
            self._desc_editing = False

            if new_desc == current_desc:
                return

            self.vm.set_description(self._current_selected_name, new_desc)
            self.ui.desc_l.setText(new_desc)

        def cancel_editing() -> None:
            if parent_layout:
                parent_layout.replaceWidget(text_edit, self.ui.desc_l)
            text_edit.deleteLater()
            self.ui.desc_l.show()
            self._desc_editing = False

        # ── 失去焦点 → 保存 ──
        original_focus_out = text_edit.focusOutEvent

        def focus_out_handler(e) -> None:
            finish_editing()
            original_focus_out(e)

        text_edit.focusOutEvent = focus_out_handler

        # ── 键盘 → Enter 保存，Esc 取消 ──
        original_key_press = text_edit.keyPressEvent

        def key_press_handler(e) -> None:
            if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and e.modifiers() == Qt.KeyboardModifier.NoModifier:
                finish_editing()
            elif e.key() == Qt.Key.Key_Escape:
                cancel_editing()
            else:
                original_key_press(e)

        text_edit.keyPressEvent = key_press_handler

    # ═══════════════════════════════════════════════════════
    # 右键上下文菜单
    # ═══════════════════════════════════════════════════════

    def _on_context_menu(self, pos) -> None:
        """列表项右键菜单 —— 直连 VM 方法。

        提供：复制、删除、在文件资源管理器中显示。
        """
        index = self.ui.experiments_lv.indexAt(pos)
        if not index.isValid():
            return

        name = self.vm.experiment_names[index.row()]
        menu = QMenu(self.ui.experiments_lv)

        copy_action = menu.addAction("复制")
        copy_action.triggered.connect(lambda n=name: self.vm.copy_experiment(n))

        del_action = menu.addAction("删除")
        del_action.triggered.connect(lambda n=name: self.vm.remove_experiment(n))

        show_action = menu.addAction("在文件资源管理器中显示")
        show_action.triggered.connect(lambda: self._show_in_explorer(name))

        menu.exec(self.ui.experiments_lv.mapToGlobal(pos))

    # ═══════════════════════════════════════════════════════
    # VM 增删改信号 → UI 精确更新
    # ═══════════════════════════════════════════════════════

    def _on_vm_experiment_added(self, name: str) -> None:
        """VM 新增实验成功 → 刷新列表、选中、行内重命名。"""
        self._sync_list_model()
        self._select_by_name(name)
        QTimer.singleShot(100, self._start_rename)

    def _on_vm_experiment_removed(self, name: str) -> None:
        """VM 删除实验成功 → 刷新列表、清描述、选相邻项。"""
        # 同步前从旧列表模型查被删项的索引
        matches = self._list_model.match(
            self._list_model.index(0), Qt.ItemDataRole.DisplayRole, name
        )
        deleted_row = matches[0].row() if matches else -1

        self._sync_list_model()
        self.ui.desc_l.setText("")
        self._current_selected_name = None

        if deleted_row >= 0 and self._list_model.rowCount() > 0:
            new_row = deleted_row if deleted_row < self._list_model.rowCount() else self._list_model.rowCount() - 1
            self.ui.experiments_lv.setCurrentIndex(self._list_model.index(new_row))

    def _on_vm_experiment_renamed(self, old_name: str, new_name: str) -> None:
        """VM 重命名成功 → 从 VM 状态刷新列表。"""
        self._sync_list_model()

    def _on_vm_experiment_copied(self, name: str) -> None:
        """VM 复制实验成功 → 刷新列表、选中、行内重命名。"""
        self._sync_list_model()
        self._select_by_name(name)
        QTimer.singleShot(100, self._start_rename)

    def _show_in_explorer(self, name: str) -> None:
        """在系统文件管理器中打开实验目录。"""
        exp_path = Path(self.vm.project_path) / "experiments" / name
        if exp_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(exp_path)))
        else:
            self.status_message.emit(f"实验路径不存在: {exp_path}")
