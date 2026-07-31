"""实验列表 Qt Model（ViewModel 层）—— QAbstractListModel 子类。

从 ``APP.Ops.experiments.ExperimentsModel`` 迁移。
QAbstractListModel 属于 Qt Model/View 框架，位于 ViewModel 层，
自管数据，通过信号与外部通信，不直接持有 ViewModel 引用。

注意：虽然类名含 "Model"，但这是 Qt Model/View 框架中的列表模型，
不是 MVVM 的 Model 层。MVVM 的纯数据 Model 是
``openly.modules.experiments.models.ExperimentModel``。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QAbstractListModel, QModelIndex, QObject, Signal

from openly.share import LOGGER


class ExperimentListModel(QAbstractListModel):
    """实验列表的 Qt Model（ViewModel 层）。

    自管实验名称和描述数据，不持有 ViewModel 引用。
    数据变更通过 ``rename_requested`` 信号通知外部，
    由 View 层桥接到 ViewModel。
    """

    rename_requested = Signal(str, str)  # old_name, new_name

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._names: list[str] = []

    # ═══════════════════════════════════════════════════════
    # 数据设置（由 View 调用）
    # ═══════════════════════════════════════════════════════

    def set_experiments(self, names: list[str]) -> None:
        """批量替换实验名称并通知视图刷新。"""
        self.beginResetModel()
        self._names = list(names)
        self.endResetModel()

    # ═══════════════════════════════════════════════════════
    # QAbstractListModel 接口
    # ═══════════════════════════════════════════════════════

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return len(self._names)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        """返回指定角色的数据。"""
        if not index.isValid() or index.row() >= len(self._names):
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return self._names[index.row()]
        return None

    def setData(
        self,
        index: QModelIndex,
        value: str,
        role: int = Qt.ItemDataRole.EditRole,
    ) -> bool:
        """通过编辑代理重命名实验 —— 校验后委托 VM 处理。

        VM 成功时由 ``experiments_refresh`` 信号驱动列表刷新，
        本方法不做乐观更新。
        """
        if (
            not index.isValid()
            or role != Qt.ItemDataRole.EditRole
            or index.row() >= len(self._names)
        ):
            return False

        old_name = self._names[index.row()]
        if not value or value == old_name:
            LOGGER.warning(f"重命名实验校验失败，名称为空或未变更 old={old_name} new={value!r}")
            return False
        if value in self._names:
            LOGGER.warning(f"重命名实验校验失败，名称重复 old={old_name} new={value}")
            return False

        # 通过信号委托实际重命名操作（由 View 桥接到 VM）
        self.rename_requested.emit(old_name, value)
        return True

    def flags(self, index: QModelIndex) -> Qt.ItemFlags:
        """返回列表项标志 —— 可选择、启用、可编辑。"""
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return (
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsEditable
        )
