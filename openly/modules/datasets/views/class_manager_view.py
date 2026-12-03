"""种类管理对话框 —— Designer-backed。

提供类别的增删改与排序功能，通过 DatasetViewModel 委托业务逻辑。
检测等任务支持拖拽排序和按钮上下移动；分类任务种类顺序由程序按名称字母序排列；
语义分割锁定 ``background``（首）与 ``ignore``（末），禁止删除 / 重命名 / 移动。
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialogButtonBox, QListWidgetItem, QWidget,
)

from openly.modules.datasets.viewmodels.dataset_vm import DatasetViewModel
from openly.modules.datasets.views import class_managerQT_ui
from openly.share import LOGGER
from openly.ui.framework.base_dialog import FramelessDialog
from openly.ui.framework.dialogs import InputDialog, MessageDialog


class ClassManagerView(FramelessDialog):
    """种类管理对话框。

    支持：
    - 添加新种类
    - 删除选中种类（语义锁定种类除外）
    - 重命名种类（含双击；语义锁定种类除外）
    - 上移 / 下移排序（分类任务禁用；语义不可越过锁定位）
    - 拖拽排序（分类任务禁用；语义锁定项不可拖）

    Args:
        view_model: DatasetViewModel 实例。
        parent: 父级 QWidget。
    """

    # 列表行高（与 class_managerQT.ui 中 class_lw::item 的 padding/min-height 配合）
    _ITEM_ROW_HEIGHT = 36

    def __init__(self, view_model: DatasetViewModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vm = view_model

        # ── 加载 Designer UI ──
        self.ui = class_managerQT_ui.Ui_ClassManager()
        self.ui.setupUi(self)
        self.init_ui()
        self._apply_task_constraints()

        # ── 加载当前种类列表 ──
        self._original_names: list[str] = list(self.vm.class_names)
        self._load_classes()
        self._update_action_buttons()

        # ── 连接信号 ──
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 任务约束
    # ═══════════════════════════════════════════════════════

    def _is_classify(self) -> bool:
        """分类任务种类顺序由程序锁定，禁止手动重排。"""
        return self.vm.task == "classify"

    def _is_semantic(self) -> bool:
        """语义分割：background / ignore 为锁定种类。"""
        return self.vm.task == "semantic"

    def _locked_indices(self) -> set[int]:
        """返回不可删除 / 重命名 / 移动的索引（与 SemanticTaskModel 一致）。"""
        if not self._is_semantic():
            return set()
        n = len(self.vm.class_names)
        return {0, n - 1} if n > 1 else {0}

    def _is_locked(self, idx: int) -> bool:
        """指定索引是否为语义锁定种类。"""
        return idx in self._locked_indices()

    def _apply_task_constraints(self) -> None:
        """按任务类型调整排序控件与操作提示。"""
        if self._is_classify():
            self.ui.up_pb.setVisible(False)
            self.ui.down_pb.setVisible(False)
            self.ui.class_lw.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
            self.ui.class_lw.setDragEnabled(False)
            self.ui.hint_l.setText(
                self.tr("分类任务按名称字母序排列；双击可重命名。"),
            )
        elif self._is_semantic():
            self.ui.hint_l.setText(
                self.tr(
                    "background 固定首位、ignore 固定末位，不可删除 / 重命名 / 移动；"
                    "其余种类可拖拽排序，双击可重命名。"
                ),
            )
        else:
            self.ui.hint_l.setText(self.tr("拖拽列表项可调整顺序；双击可重命名。"))

    # ═══════════════════════════════════════════════════════
    # 数据加载
    # ═══════════════════════════════════════════════════════

    def _load_classes(self) -> None:
        """从 ViewModel 加载种类列表到 QListWidget。"""
        self.ui.class_lw.clear()
        allow_drag = not self._is_classify()
        locked = self._locked_indices()
        for i, name in enumerate(self.vm.class_names):
            item = QListWidgetItem(name)
            item.setSizeHint(QSize(0, self._ITEM_ROW_HEIGHT))
            if allow_drag and i not in locked:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsDragEnabled)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDragEnabled)
            self.ui.class_lw.addItem(item)
        self._update_count()
        self._update_action_buttons()

    def _update_count(self) -> None:
        """更新底部种类数量标签。"""
        self.ui.count_l.setText(
            self.tr("共 %1 个种类").replace("%1", str(self.ui.class_lw.count())),
        )

    def _update_action_buttons(self) -> None:
        """根据选中项启用/禁用依赖选择的操作按钮。"""
        idx = self._selected_index()
        has_selection = idx >= 0
        locked = has_selection and self._is_locked(idx)
        self.ui.delete_pb.setEnabled(has_selection and not locked)
        self.ui.rename_pb.setEnabled(has_selection and not locked)
        if self._is_classify():
            return
        count = self.ui.class_lw.count()
        if locked:
            self.ui.up_pb.setEnabled(False)
            self.ui.down_pb.setEnabled(False)
        elif self._is_semantic():
            # 不可越过 background(0) 与 ignore(n-1)
            self.ui.up_pb.setEnabled(has_selection and idx > 1)
            self.ui.down_pb.setEnabled(has_selection and idx < count - 2)
        else:
            self.ui.up_pb.setEnabled(has_selection and idx > 0)
            self.ui.down_pb.setEnabled(has_selection and idx < count - 1)

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """按钮 → 操作槽。"""
        self.ui.add_pb.clicked.connect(self._on_add)
        self.ui.delete_pb.clicked.connect(self._on_delete)
        self.ui.rename_pb.clicked.connect(self._on_rename)
        self.ui.ok_pb.clicked.connect(self._on_ok)
        self.ui.cancel_pb.clicked.connect(self.reject)
        self.ui.class_lw.itemSelectionChanged.connect(self._update_action_buttons)
        self.ui.class_lw.itemDoubleClicked.connect(self._on_item_double_clicked)
        if self._is_classify():
            return
        self.ui.up_pb.clicked.connect(self._on_move_up)
        self.ui.down_pb.clicked.connect(self._on_move_down)
        # ── 列表拖拽完成 → 同步到 VM ──
        self.ui.class_lw.model().rowsMoved.connect(self._on_drag_reorder)

    # ═══════════════════════════════════════════════════════
    # 按钮槽
    # ═══════════════════════════════════════════════════════

    def _on_add(self) -> None:
        """添加新种类。"""
        name, ok = InputDialog.get_text(
            self, self.tr("添加种类"), self.tr("请输入种类名称："),
        )
        if not ok:
            return
        if not name.strip():
            MessageDialog.warning(
                self, self.tr("添加失败"), self.tr("种类名称不能为空。"),
            )
            return
        name = name.strip()
        if name in self._current_names():
            MessageDialog.warning(
                self,
                self.tr("添加失败"),
                self.tr("种类 \"%1\" 已存在。").replace("%1", name),
            )
            return
        if self._is_semantic() and name in ("background", "ignore"):
            MessageDialog.warning(
                self,
                self.tr("添加失败"),
                self.tr("\"%1\" 为语义分割保留种类，请使用其他名称。")
                .replace("%1", name),
            )
            return
        self.vm.add_class(name)
        self._load_classes()
        # 选中新添加项，便于继续操作
        row = self._current_names().index(name) if name in self._current_names() else -1
        if row >= 0:
            self.ui.class_lw.setCurrentRow(row)

    def _on_delete(self) -> None:
        """删除选中种类。"""
        idx = self._selected_index()
        if idx < 0:
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先选中要删除的种类。"),
            )
            return
        name = self.vm.class_names[idx]
        if self._is_locked(idx):
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("默认种类 \"%1\" 禁止删除。").replace("%1", name),
            )
            return
        result = MessageDialog.question(
            self,
            self.tr("确认删除"),
            self.tr(
                "确定要删除种类 \"%1\" 吗？\n\n"
                "这将同时清理所有标签文件中对该种类的引用。"
            ).replace("%1", name),
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if result != QDialogButtonBox.StandardButton.Yes:
            return
        try:
            self.vm.delete_class(idx, on_completed=self._load_classes)
        except Exception:
            LOGGER.exception(f"删除种类失败 idx={idx} name={name}")
            MessageDialog.critical(
                self,
                self.tr("删除失败"),
                self.tr("无法删除种类 \"%1\"。").replace("%1", name),
            )

    def _on_rename(self) -> None:
        """重命名选中种类。"""
        idx = self._selected_index()
        if idx < 0:
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先选中要重命名的种类。"),
            )
            return
        self._rename_at(idx)

    def _on_item_double_clicked(self, item: QListWidgetItem) -> None:
        """双击列表项 → 重命名。"""
        idx = self.ui.class_lw.row(item)
        if idx < 0:
            return
        self._rename_at(idx)

    def _rename_at(self, idx: int) -> None:
        """对指定索引执行重命名流程。"""
        old_name = self.vm.class_names[idx]
        if self._is_locked(idx):
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("默认种类 \"%1\" 禁止重命名。").replace("%1", old_name),
            )
            return
        new_name, ok = InputDialog.get_text(
            self,
            self.tr("重命名种类"),
            self.tr("请输入新名称："),
            default_text=old_name,
        )
        if not ok:
            return
        if not new_name.strip():
            MessageDialog.warning(
                self, self.tr("重命名失败"), self.tr("种类名称不能为空。"),
            )
            return
        new_name = new_name.strip()
        if new_name == old_name:
            return
        if new_name in self._current_names():
            MessageDialog.warning(
                self,
                self.tr("重命名失败"),
                self.tr("种类 \"%1\" 已存在。").replace("%1", new_name),
            )
            return
        if self._is_semantic() and new_name in ("background", "ignore"):
            MessageDialog.warning(
                self,
                self.tr("重命名失败"),
                self.tr("\"%1\" 为语义分割保留种类，请使用其他名称。")
                .replace("%1", new_name),
            )
            return
        self.vm.rename_class(idx, new_name)
        self._load_classes()
        # 保持选中重命名后的项
        row = self._current_names().index(new_name) if new_name in self._current_names() else -1
        if row >= 0:
            self.ui.class_lw.setCurrentRow(row)

    def _on_move_up(self) -> None:
        """上移选中种类。"""
        idx = self._selected_index()
        if idx < 0:
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先选中要上移的种类。"),
            )
            return
        if self._is_locked(idx):
            name = self.vm.class_names[idx]
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("默认种类 \"%1\" 禁止移动。").replace("%1", name),
            )
            return
        min_idx = 1 if self._is_semantic() else 0
        if idx <= min_idx:
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("已到达可移动范围顶部，无法继续上移。"),
            )
            return
        self.vm.reorder_class(idx, idx - 1)
        self._load_classes()
        self.ui.class_lw.setCurrentRow(idx - 1)

    def _on_move_down(self) -> None:
        """下移选中种类。"""
        idx = self._selected_index()
        if idx < 0:
            MessageDialog.warning(
                self, self.tr("操作失败"), self.tr("请先选中要下移的种类。"),
            )
            return
        if self._is_locked(idx):
            name = self.vm.class_names[idx]
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("默认种类 \"%1\" 禁止移动。").replace("%1", name),
            )
            return
        count = self.ui.class_lw.count()
        max_idx = count - 2 if self._is_semantic() else count - 1
        if idx >= max_idx:
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("已到达可移动范围底部，无法继续下移。"),
            )
            return
        self.vm.reorder_class(idx, idx + 1)
        self._load_classes()
        self.ui.class_lw.setCurrentRow(idx + 1)

    def _on_drag_reorder(self, parent, start: int, end: int, dest, dest_row: int) -> None:
        """拖拽排序完成后同步到 VM。

        Qt ``rowsMoved`` 在 InternalMove 完成后触发。``dest_row`` 是插入点
        （可等于 count，表示拖到末尾），不能直接当作列表下标。
        换算落点后，用拖拽前的 ``start`` 与新索引调用 ``reorder_class``。
        """
        count = len(self.vm.class_names)
        if count <= 0 or start < 0 or start >= count:
            self._update_action_buttons()
            return
        n_moved = end - start + 1
        # 下移时 dest_row 在移除源行之后计数，需减去已移出行数
        if dest_row > end:
            new_idx = dest_row - n_moved
        else:
            new_idx = dest_row
        new_idx = max(0, min(new_idx, count - 1))
        if new_idx == start:
            self._update_action_buttons()
            return
        # 语义：禁止拖动锁定项，也禁止落入 background / ignore 位置
        if self._is_locked(start) or self._is_locked(new_idx):
            MessageDialog.warning(
                self,
                self.tr("操作失败"),
                self.tr("background / ignore 位置固定，无法拖拽到锁定位置。"),
            )
            self._load_classes()
            return
        try:
            self.vm.reorder_class(start, new_idx)
            self._load_classes()
            self.ui.class_lw.setCurrentRow(new_idx)
        except Exception:
            LOGGER.exception(
                f"拖拽排序同步失败 start={start} end={end} dest_row={dest_row} new_idx={new_idx}"
            )
            MessageDialog.critical(
                self,
                self.tr("排序失败"),
                self.tr("拖拽调整种类顺序失败，已尝试恢复列表。"),
            )
            self._load_classes()

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新 Designer 静态文案与动态提示。"""
        self.ui.retranslateUi(self)
        self._apply_task_constraints()
        self._update_count()

    # ═══════════════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════════════

    def _on_ok(self) -> None:
        """确定 —— 关闭对话框。"""
        self.accept()

    def _selected_index(self) -> int:
        """返回当前选中行的索引，-1 表示未选中。"""
        items = self.ui.class_lw.selectedItems()
        return self.ui.class_lw.row(items[0]) if items else -1

    def _current_names(self) -> list[str]:
        """返回列表当前显示的种类名称。"""
        return [
            self.ui.class_lw.item(i).text()
            for i in range(self.ui.class_lw.count())
        ]
