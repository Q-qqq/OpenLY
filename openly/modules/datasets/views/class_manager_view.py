"""种类管理对话框 —— Designer-backed。

提供类别的增删改与排序功能，通过 DatasetViewModel 委托业务逻辑。
检测等任务支持拖拽排序和按钮上下移动；分类任务种类顺序由程序按名称字母序排列。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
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
    - 删除选中种类
    - 重命名种类
    - 上移 / 下移排序（分类任务禁用，由程序按名称字母序排列）
    - 拖拽排序（分类任务禁用）

    Args:
        view_model: DatasetViewModel 实例。
        parent: 父级 QWidget。
    """

    def __init__(self, view_model: DatasetViewModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vm = view_model

        # ── 加载 Designer UI ──
        self.ui = class_managerQT_ui.Ui_ClassManager()
        self.ui.setupUi(self)
        self.init_ui()
        self._apply_classify_order_lock()

        # ── 加载当前种类列表 ──
        self._original_names: list[str] = list(self.vm.class_names)
        self._load_classes()

        # ── 连接信号 ──
        self._connect()

    # ═══════════════════════════════════════════════════════
    # 数据加载
    # ═══════════════════════════════════════════════════════

    def _is_classify(self) -> bool:
        """分类任务种类顺序由程序锁定，禁止手动重排。"""
        return self.vm.task == "classify"

    def _apply_classify_order_lock(self) -> None:
        """分类任务隐藏排序按钮并禁用列表拖拽。"""
        if not self._is_classify():
            return
        self.ui.up_pb.setVisible(False)
        self.ui.down_pb.setVisible(False)
        self.ui.class_lw.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.ui.class_lw.setDragEnabled(False)

    def _load_classes(self) -> None:
        """从 ViewModel 加载种类列表到 QListWidget。"""
        self.ui.class_lw.clear()
        allow_drag = not self._is_classify()
        for name in self.vm.class_names:
            item = QListWidgetItem(name)
            if allow_drag:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsDragEnabled)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDragEnabled)
            self.ui.class_lw.addItem(item)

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
        name, ok = InputDialog.get_text(self, "添加种类", "请输入种类名称：")
        if not ok:
            return
        if not name.strip():
            MessageDialog.warning(self, "添加失败", "种类名称不能为空。")
            return
        name = name.strip()
        if name in self._current_names():
            MessageDialog.warning(self, "添加失败", f"种类 \"{name}\" 已存在。")
            return
        self.vm.add_class(name)
        self._load_classes()

    def _on_delete(self) -> None:
        """删除选中种类。"""
        idx = self._selected_index()
        if idx < 0:
            return
        name = self.vm.class_names[idx]
        result = MessageDialog.question(
            self, "确认删除",
            f"确定要删除种类 \"{name}\" 吗？\n\n"
            f"这将同时清理所有标签文件中对该种类的引用。",
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if result != QDialogButtonBox.StandardButton.Yes:
            return
        try:
            self.vm.delete_class(idx, on_completed=self._load_classes)
        except Exception:
            LOGGER.exception(f"删除种类失败 idx={idx} name={name}")
            MessageDialog.critical(self, "删除失败", f"无法删除种类 \"{name}\"。")

    def _on_rename(self) -> None:
        """重命名选中种类。"""
        idx = self._selected_index()
        if idx < 0:
            return
        old_name = self.vm.class_names[idx]
        new_name, ok = InputDialog.get_text(
            self, "重命名种类", "请输入新名称：", default_text=old_name,
        )
        if not ok:
            return
        if not new_name.strip():
            MessageDialog.warning(self, "重命名失败", "种类名称不能为空。")
            return
        new_name = new_name.strip()
        if new_name == old_name:
            return
        if new_name in self._current_names():
            MessageDialog.warning(self, "重命名失败", f"种类 \"{new_name}\" 已存在。")
            return
        self.vm.rename_class(idx, new_name)
        self._load_classes()

    def _on_move_up(self) -> None:
        """上移选中种类。"""
        idx = self._selected_index()
        if idx <= 0:
            return
        self.vm.reorder_class(idx, idx - 1)
        self._load_classes()
        self.ui.class_lw.setCurrentRow(idx - 1)

    def _on_move_down(self) -> None:
        """下移选中种类。"""
        idx = self._selected_index()
        if idx < 0 or idx >= self.ui.class_lw.count() - 1:
            return
        self.vm.reorder_class(idx, idx + 1)
        self._load_classes()
        self.ui.class_lw.setCurrentRow(idx + 1)

    def _on_drag_reorder(self, parent, start: int, end: int, dest, dest_row: int) -> None:
        """拖拽排序完成后同步到 VM。

        Qt 的 InternalMove 会先移动行，然后触发此信号。
        我们需要将 VM 中的类别同步为列表当前顺序。
        """
        current_order = self._current_names()
        # 找到被移动项的新旧位置，调用 reorder_class
        moved_item = current_order[dest_row]
        original_idx = -1
        vm_names = list(self.vm.class_names)
        for i, name in enumerate(vm_names):
            if name == moved_item:
                original_idx = i
                break
        if original_idx >= 0 and original_idx != dest_row:
            self.vm.reorder_class(original_idx, dest_row)
            self._load_classes()

    def _on_ok(self) -> None:
        """确定 —— 关闭对话框。"""
        self.accept()

    # ═══════════════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════════════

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
