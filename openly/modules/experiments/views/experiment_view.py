"""实验 View —— 实验列表面板的完整包装。

MVVM 原则：View 拥有自己的控件树，不接收外部传入的裸控件。
通过 ``.widget`` 属性暴露根控件供 shell 嵌入主窗口布局。

从 ``APP.Ops.experiments.ExperimentsTool`` 迁移。
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QItemSelectionModel, Signal, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QAbstractItemView, QDialogButtonBox, QWidget, QMenu, QTextEdit

from openly.share.Pathes import PATHES
from openly.ui.framework.dialogs import MessageDialog
from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings
from openly.modules.experiments.viewmodels.experiment_list_vm import ExperimentListModel
from openly.modules.experiments.viewmodels.experiment_vm import ExperimentViewModel
from openly.modules.experiments.views.experiment_delegate import ExperimentDelegate
from openly.modules.experiments.views import experimentQT_ui


class ExperimentView(QObject):
    """实验面板视图 —— 自包含控件树。

    不接收外部传入的裸控件。通过 ``.widget`` 暴露根控件。
    所有对外通信通过 Signal 完成。
    """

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

        # ── 启用列表内拖拽重排（落点在项上/下半区插入，而非落到项上）──
        lv = self.ui.experiments_lv
        lv.setDragEnabled(True)
        lv.setAcceptDrops(True)
        lv.setDropIndicatorShown(True)
        lv.setDragDropOverwriteMode(False)
        lv.setDefaultDropAction(Qt.DropAction.MoveAction)
        lv.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        # 默认按整项滚动，滚轮一格会跳过多项；按像素滚动才能连续移动
        lv.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

        # ── 描述编辑状态 ──
        self._desc_editing = False
        self._current_selected_name: str | None = None
        # 程序撤回选中时忽略 currentChanged，避免再次进入切换
        self._suppress_selection = False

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
        # clicked(bool) 会传入 bool，必须用 lambda 拦截，避免污染 name 参数
        self.ui.add_pb.clicked.connect(lambda: self.vm.add_experiment())
        self.ui.desc_l.mouseDoubleClickEvent = self._on_desc_double_click
        self.ui.experiments_lv.customContextMenuRequested.connect(self._on_context_menu)
        # 右键落在 viewport 上；吞掉按键，避免 QListView 把右键当成选中并切换实验
        self.ui.experiments_lv.viewport().installEventFilter(self)
        self._list_model.rename_requested.connect(self._on_rename_requested)
        self._list_model.reorder_requested.connect(self._on_reorder_requested)

        # ── VM 增删改信号 → View UI 更新 ──
        self.vm.experiments_refresh.connect(self._sync_list_model)
        self.vm.experiment_selected.connect(self._on_vm_experiment_selected)
        self.vm.experiment_added.connect(self._on_vm_experiment_added)
        self.vm.experiment_removed.connect(self._on_vm_experiment_removed)
        self.vm.experiment_renamed.connect(self._on_vm_experiment_renamed)
        self.vm.experiment_copied.connect(self._on_vm_experiment_copied)

    # ═══════════════════════════════════════════════════════
    # 列表模型数据同步
    # ═══════════════════════════════════════════════════════

    def _sync_list_model(self) -> None:
        """从 ViewModel 同步实验数据到列表模型，并恢复当前实验的选中高亮。

        ``beginResetModel`` 会清掉 ``QListView`` 的当前索引，刷新后必须按
        当前实验名称把选中态写回去。
        """
        name = self.vm.current_experiment
        self._list_model.set_experiments(self.vm.experiment_names)
        if name:
            self._highlight_name(name)

    # ═══════════════════════════════════════════════════════
    # 选择处理
    # ═══════════════════════════════════════════════════════

    def _on_selection(self, current, previous) -> None:
        """列表项选择变化 → 更新描述 + 切换实验。

        描述编辑中禁止切换。列表在本槽运行前已经改了选中；不允许切换时
        必须等本次鼠标/键盘事件结束后再撤回，否则 Qt 会在槽返回后把选中写回刚点的项。
        """
        if self._suppress_selection:
            return
        if not current.isValid() or self._desc_editing:
            return

        name = self.vm.experiment_names[current.row()]
        if name == self.vm.current_experiment:
            self._current_selected_name = name
            self.ui.desc_l.setText(self.vm.exp_settings.description)
            return

        # 忙碌锁定：事件结束后先撤回高亮，再弹窗
        if self.vm.ops_locked:
            current_name = self.vm.current_experiment
            QTimer.singleShot(0, lambda n=current_name: self._revert_locked_selection(n))
            return

        if not self.vm.switch_experiment(name):
            current_name = self.vm.current_experiment
            QTimer.singleShot(0, lambda n=current_name: self._highlight_name(n))
            return

        self._current_selected_name = name
        self.ui.desc_l.setText(self.vm.exp_settings.description)

    # ═══════════════════════════════════════════════════════
    # 选择 / 重命名
    # ═══════════════════════════════════════════════════════

    def _on_rename_requested(self, old_name: str, new_name: str) -> None:
        """ListModel 重命名信号 → 委托 VM，成功后由 ``experiment_renamed`` 驱动刷新。"""
        self.vm.rename_experiment(old_name, new_name)

    def _on_reorder_requested(self, names: list[str]) -> None:
        """列表拖拽重排 → 持久化到 VM；失败则从 VM 恢复列表。"""
        if not self.vm.reorder_experiments(names):
            self._sync_list_model()

    def _revert_locked_selection(self, name: str) -> None:
        """不允许切换时撤回列表选中，再弹出占用提示。

        必须在触发选中的鼠标/键盘事件结束之后调用。弹窗放在撤回之后，
        避免模态事件循环里提前改选中、槽返回后被 Qt 覆盖。

        Args:
            name: 应保持选中的当前实验名称。
        """
        self._highlight_name(name)
        if name and not self._desc_editing:
            self.ui.desc_l.setText(self.vm.exp_settings.description)
        self.vm.warn_ops_locked("切换实验")

    def _highlight_name(self, name: str) -> None:
        """按名称恢复列表高亮，不触发实验切换。

        列表刷新和 ``experiment_selected`` 都会走到这里。当前行已经是目标时
        不再改选中，避免把同一次选中再发回去。
        不能 ``blockSignals``：视图靠 selection 信号刷新高亮，挡住信号后
        选中模型虽已改回，界面仍停在用户刚点的项上。
        """
        if not name or name not in self.vm.experiment_names:
            return

        row = self.vm.experiment_names.index(name)
        view = self.ui.experiments_lv
        index = self._list_model.index(row)
        self._current_selected_name = name
        selection = view.selectionModel()
        if (
            view.currentIndex().row() == row
            and selection.isSelected(index)
        ):
            view.viewport().update()
            return

        # ClearAndSelect：同时纠正 current 与 selected，避免只改 current 仍高亮其它项
        self._suppress_selection = True
        try:
            selection.setCurrentIndex(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Current,
            )
        finally:
            self._suppress_selection = False
        view.viewport().update()

    def _on_vm_experiment_selected(self, settings: ExperimentSettings) -> None:
        """实验切换成功 → 列表高亮与描述常驻在当前实验上。"""
        self._highlight_name(settings.name)
        if not self._desc_editing:
            self.ui.desc_l.setText(settings.description)

    def _select_by_name(self, name: str) -> bool:
        """内部：根据名称选中并切换实验。"""
        if not name or name not in self.vm.experiment_names:
            return False

        row = self.vm.experiment_names.index(name)
        view = self.ui.experiments_lv
        # 刷新列表时可能已经把当前行指到新实验，此时 currentChanged 不会再发
        if view.currentIndex().row() == row:
            self.vm.switch_experiment(name)
            self._current_selected_name = name
            self.ui.desc_l.setText(self.vm.exp_settings.description)
            return True

        view.setCurrentIndex(self._list_model.index(row))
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

            self.vm.exp_settings.description = new_desc
            self.vm.save_exp_settings()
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

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """右键只弹菜单，不改变当前实验。

        QListView 在右键按下时就会改选中，从而触发实验切换。吞掉这次按下后，
        松开仍由 ``customContextMenuRequested`` 弹出菜单。
        """
        if (
            watched is self.ui.experiments_lv.viewport()
            and event.type() in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
            )
            and event.button() == Qt.MouseButton.RightButton
        ):
            return True
        return super().eventFilter(watched, event)

    def _on_context_menu(self, pos) -> None:
        """列表项右键菜单 —— 按点击位置操作，不切换当前实验。

        提供：复制、删除、在文件资源管理器中显示。
        """
        index = self.ui.experiments_lv.indexAt(pos)
        if not index.isValid():
            return

        name = self.vm.experiment_names[index.row()]
        menu = QMenu(self.ui.experiments_lv)

        copy_action = menu.addAction(self.tr("复制"))
        # triggered(bool) 的第一个参数是 checked，用 lambda 拦截后传入实验名
        copy_action.triggered.connect(lambda checked, n=name: self.vm.copy_experiment(n))

        del_action = menu.addAction(self.tr("删除"))
        del_action.triggered.connect(lambda checked, n=name: self._confirm_remove_experiment(n))

        show_action = menu.addAction(self.tr("在文件资源管理器中显示"))
        show_action.triggered.connect(lambda: self._show_in_explorer(name))

        menu.exec(self.ui.experiments_lv.mapToGlobal(pos))

    def _confirm_remove_experiment(self, name: str) -> None:
        """删除实验前二次确认。"""
        ans = MessageDialog.question(
            self._widget,
            self.tr("确认删除实验"),
            self.tr("确定要删除实验「%1」吗？\n此操作将从磁盘移除实验目录，不可恢复。")
            .replace("%1", name),
        )
        if ans == QDialogButtonBox.StandardButton.Yes:
            self.vm.remove_experiment(name)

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
        exp_path = PATHES.get_experiment_dir(name)
        if exp_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(exp_path)))
        else:
            self.status_message.emit(
                self.tr("实验路径不存在: %1").replace("%1", str(exp_path)),
            )

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新 Designer 静态文案。"""
        self.ui.retranslateUi(self._widget)
