"""图像列表 ViewModel —— Qt QAbstractListModel 适配层。

将 ImageInfo 数据适配为 QListView 可消费的格式，
管理懒加载、筛选、数据块请求等展示状态。

图像加载和缓存已移至 View 层的 ``ImageListDelegate``，
遵循 MVVM 原则：ViewModel 不持有渲染资源（QPixmap）。
Model 通过 ``FilePathRole`` 返回 ``ImageInfo.full_path``，
该字段由 DatasetViewModel 在查询后填充。
"""

from __future__ import annotations

import datetime

from PySide6.QtCore import (
    Qt, Signal,
    QAbstractListModel, QModelIndex, QPersistentModelIndex,
    QTimer,
)

from openly.modules.datasets.contracts.DataMutation import DataMutation
from openly.modules.datasets.contracts.ImageInfo import ImageInfo

# ═══════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════

DEFAULT_LOAD_COUNT = 100


class ImageListModel(QAbstractListModel):
    """图像列表的 Qt Model —— 基于 ``fetchMore`` 的懒加载。

    Qt 标准做法：``rowCount()`` 只返回已加载行数，``canFetchMore()`` 告知
    Qt 还有更多数据，View 滚动时自动调用 ``fetchMore()`` 追加。

    核心设计：
    - **不持有数据库引用**：所有 I/O 操作通过信号发出请求，
      由外部（View/Service）连接信号并执行实际的数据库查询，
      查询结果通过 ``set_total_count()`` / ``append_data()`` 回填。
    - **懒加载**：通过 ``canFetchMore`` / ``fetchMore`` 按需分块追加，
      每次 ``DEFAULT_LOAD_COUNT`` 条，通过 ``DataBlockRequested`` 信号请求外部加载。
    - **动态筛选**：支持 SQL WHERE 条件筛选，筛选后通过信号重新请求数据。
    - **不持有渲染资源**：图像 QPixmap 的加载和缓存由 View 层的
      ``ImageListDelegate`` 负责，遵循 MVVM 原则。

    通知信号（Model → 外部）:
        Update_Imglabel_Signal: 请求更新图像标注控件。
        Reselect_Image_Signal: 请求重新选择图像（筛选/删除后）。
        Update_Totalcount_Signal: 总数变更通知。

    请求信号（Model → 外部，需外部连接并执行 I/O 后回调）:
        CountRequested: 请求查询总数，外部查询后调用 set_total_count()。
        DataBlockRequested: 请求加载数据块，外部查询后调用 append_data()。
    """

    # ── 自定义 Role ──
    FilePathRole = Qt.ItemDataRole.UserRole + 1  # 原图绝对路径（ImageInfo.full_path）

    # ── 通知信号 ──
    Update_Imglabel_Signal = Signal(dict)
    Reselect_Image_Signal = Signal(int)  # 建议选中的行索引，-1 表示无建议
    Update_Totalcount_Signal = Signal(int)

    # ── 请求信号（外部连接以执行 I/O） ──
    CountRequested = Signal(str)  # conditions
    DataBlockRequested = Signal(int, int, str)  # offset, limit, conditions

    def __init__(self, parent=None) -> None:
        """初始化图像列表 Model。

        不持有任何数据库引用或渲染资源。
        增删方法（add_image / delete_image）暴露为公开方法，
        供外部通过信号绑定。数据请求通过 CountRequested / DataBlockRequested
        信号发出，由外部连接并执行实际 I/O。

        Args:
            parent: Qt 父对象（通常为 QListView）。
        """
        super().__init__(parent)
        self.images: list[ImageInfo] = []
        self.total_count = 0
        self.class_names: list[str] = []  # 用于 classes 索引→名称显示

        # 加载配置 & 状态
        self.load_count = DEFAULT_LOAD_COUNT
        self.filter_conditions = ""
        self._fetching = False

    # ═══════════════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════════════

    def _format_classes(self, cats: str) -> str:
        """将 classes 索引字符串转为名称显示。

        Args:
            cats: 逗号分隔的索引字符串（如 "0,1,"），末尾带逗号。

        Returns:
            逗号分隔的名称字符串，无类别时返回 "-"。
        """
        if not cats:
            return "-"
        names = []
        for c in cats.split(","):
            c = c.strip()
            if not c:
                continue
            if c.isdigit():
                idx = int(c)
                names.append(self.class_names[idx] if idx < len(self.class_names) else c)
            else:
                names.append(c)  # 旧数据中的名称（如 "not_train"）
        return ",".join(names) if names else "-"

    def _split_label(self, key: str) -> str:
        """数据划分显示名。字面量放在 ``tr`` 里，方便抽取英文。"""
        if key == "train":
            return self.tr("训练集")
        if key == "val":
            return self.tr("验证集")
        if key == "not_train":
            return self.tr("非训练集")
        return key

    def _image_tooltip(self, item: ImageInfo) -> str:
        """图像缩略图悬停说明。"""
        added = datetime.datetime.fromtimestamp(item.added_date)
        size = f"{item.width}x{item.height}"
        lines = (
            f"id: {item.id}",
            self.tr("时间：%1").replace("%1", added.strftime("%Y-%m-%d")),
            self.tr("图像: %1").replace("%1", item.filename),
            self.tr("路径: %1").replace("%1", item.full_path),
            self.tr("数据集：%1").replace("%1", self._split_label(item.train_val)),
            self.tr("种类：%1").replace("%1", self._format_classes(item.classes)),
            self.tr("预测种类：%1").replace("%1", self._format_classes(item.pred_cls)),
            self.tr("尺寸：%1").replace("%1", size),
            f"tags: {item.tags}",
            f"TP: {item.tp}  FP: {item.fp}  FN: {item.fn}",
        )
        return "\n".join(lines)

    # ═══════════════════════════════════════════════════════
    # Qt Model-View 核心
    # ═══════════════════════════════════════════════════════

    def rowCount(self, parent=QModelIndex()) -> int:
        """返回已加载的行数。

        与 ``canFetchMore`` / ``fetchMore`` 配合：
        Qt 通过 rowCount + canFetchMore 决定是否调用 fetchMore。
        """
        return len(self.images)

    def canFetchMore(self, parent=QModelIndex()) -> bool:
        """是否还有更多数据可加载。

        返回 False 的情况：
        - 已加载全部数据。
        - 当前有请求正在进行中。
        """
        return not self._fetching and len(self.images) < self.total_count

    def fetchMore(self, parent=QModelIndex()) -> None:
        """Qt View 在需要更多数据时自动调用。

        触发后台异步加载下一块数据，外部通过连接 DataBlockRequested
        信号执行实际查询，完成后调用 append_data() 回填。
        """
        if self._fetching or len(self.images) >= self.total_count:
            return
        self._fetch_block(len(self.images))

    # ═══════════════════════════════════════════════════════
    # 公开回填方法（外部 I/O 完成后调用）
    # ═══════════════════════════════════════════════════════

    def set_total_count(self, count: int) -> None:
        """外部查询完成后设置总记录数。

        仅在列表为空时拉首块：``refresh_data`` 的 ``endResetModel``
        会让 Qt 按旧 ``total_count`` 再 ``fetchMore``，若这里无条件
        ``_fetch_block(0)``，同一批图会被追加两次。

        Args:
            count: 当前筛选条件下的总记录数。
        """
        self.total_count = count
        self.Update_Totalcount_Signal.emit(count)
        if count > 0 and not self.images and not self._fetching:
            self._fetch_block(0)

    def append_data(self, items: list[ImageInfo]) -> None:
        """外部数据加载完成后调用此方法追加数据到列表末尾。

        处理 beginInsertRows / endInsertRows 以通知 Qt View 更新。
        若这是刷新后的首块数据，再请求选中第 0 行（等异步查库完成后再选，
        避免固定延时打在空列表上）。

        Args:
            items: 从数据库查询到的 ImageInfo 列表。
        """
        self._fetching = False
        if not items:
            return
        was_empty = len(self.images) == 0
        end = len(self.images)
        self.beginInsertRows(QModelIndex(), end, end + len(items) - 1)
        self.images.extend(items)
        self.endInsertRows()
        if was_empty:
            QTimer.singleShot(0, lambda: self.Reselect_Image_Signal.emit(0))

    # ═══════════════════════════════════════════════════════
    # 数据刷新
    # ═══════════════════════════════════════════════════════

    def refresh_data(self) -> None:
        """重置并触发首次数据加载。

        清空已有数据，发射 CountRequested 信号请求外部重新查询总数。
        外部查询完成后调用 set_total_count() → 自动触发 DataBlockRequested。
        首块 ``append_data`` 到位后再选中第 0 行。

        ``total_count`` 必须在 ``endResetModel`` 前清零，否则 Qt 会按
        旧总数立刻 ``fetchMore``，再叠加 ``set_total_count`` 的首块请求，
        列表出现重复缩略图。
        """
        self.beginResetModel()
        self.images = []
        self.total_count = 0
        self._fetching = False
        self.endResetModel()
        self.CountRequested.emit(self.filter_conditions)

    # ═══════════════════════════════════════════════════════
    # 数据块加载（发射请求信号）
    # ═══════════════════════════════════════════════════════

    def _fetch_block(self, start_row: int) -> None:
        """发射 DataBlockRequested 信号请求外部加载数据块。

        外部连接此信号，查询数据库后调用 append_data() 回填。

        Args:
            start_row: 起始行号（通常等于 len(self.images)）。
        """
        self._fetching = True
        block_size = min(self.load_count, self.total_count - start_row)
        self.DataBlockRequested.emit(start_row, block_size, self.filter_conditions)

    # ═══════════════════════════════════════════════════════
    # 数据访问
    # ═══════════════════════════════════════════════════════

    def data(self, index: QModelIndex | QPersistentModelIndex, role=Qt.ItemDataRole.DisplayRole):
        """Qt Model-View 框架的核心数据访问方法。

        根据 role 返回不同数据：
        - DisplayRole: 文件名。
        - UserRole: 完整 ImageInfo 对象。
        - FilePathRole: 原图绝对路径（ImageInfo.full_path）。
        - ToolTipRole: 格式化的图像详细信息。

        注意：图像加载和缩放由 View 层的 ImageListDelegate 负责，
        DecorationRole 不返回 QPixmap。
        """
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self.images):
            return None

        item = self.images[row]
        if role == Qt.ItemDataRole.DisplayRole:
            return item.filename
        elif role == Qt.ItemDataRole.UserRole:
            return item
        elif role == ImageListModel.FilePathRole:
            return item.full_path
        elif role == Qt.ItemDataRole.ToolTipRole:
            return self._image_tooltip(item)
        return None

    # ═══════════════════════════════════════════════════════
    # 筛选
    # ═══════════════════════════════════════════════════════

    def apply_filter(self, conditions: str) -> None:
        """应用筛选条件并刷新数据。

        Args:
            conditions: SQL WHERE 条件字符串（不含 "WHERE" 关键字）。
        """
        self.filter_conditions = conditions
        self.refresh_data()

    # ═══════════════════════════════════════════════════════
    # 增删改精准更新（由 DatasetViewModel.data_mutated 驱动）
    # ═══════════════════════════════════════════════════════

    def handle_mutation(self, mutation: DataMutation) -> None:
        """根据 mutation 执行精准更新，避免全量刷新。

        - deleted：从内存列表移除，Qt 自动保留滚动位置。
        - modified：就地更新对应字段，emit dataChanged。
        - added：追加到列表末尾。

        外部（dataset_view.py）将 ``DatasetViewModel.data_mutated``
        连接到此方法。

        Args:
            mutation: 描述变更的 DataMutation 对象。
        """
        if mutation.action == "deleted":
            self._remove_rows(mutation.filenames)
        elif mutation.action == "modified":
            self._update_rows(mutation)
        elif mutation.action == "added":
            self._insert_rows(mutation.new_infos)

    # ── 精准移除 ──────────────────────────────────────────

    def _remove_rows(self, filenames: list[str]) -> None:
        """精准移除指定行，Qt 自动保留滚动位置。

        从后往前删除避免索引偏移，删除后选中被删位置的下一项。

        Args:
            filenames: 要移除的图像文件名列表。
        """
        target_set = set(filenames)
        indices = [i for i, item in enumerate(self.images) if item.filename in target_set]
        if not indices:
            return

        first_removed = indices[0]
        for idx in reversed(indices):
            self.beginRemoveRows(QModelIndex(), idx, idx)
            del self.images[idx]
            self.endRemoveRows()

        self.total_count -= len(indices)
        self.Update_Totalcount_Signal.emit(self.total_count)

        # 选中被删位置的下一项（若已是末尾则选新的末尾）
        target = min(first_removed, len(self.images) - 1)
        QTimer.singleShot(50, lambda: self.Reselect_Image_Signal.emit(target))

    # ── 精准更新 ──────────────────────────────────────────

    def _update_rows(self, mutation: DataMutation) -> None:
        """就地更新匹配行，emit dataChanged。

        使用 ``new_infos`` 中的完整 ImageInfo 做全字段更新（含 full_path）。

        Args:
            mutation: 携带 new_infos (ImageInfo 列表) 的 DataMutation。
        """
        name_map = {info.filename: info for info in mutation.new_infos}
        changed_indices: list[int] = []
        for i, item in enumerate(self.images):
            new_info = name_map.get(item.filename)
            if new_info is not None:
                item.update(new_info)
                changed_indices.append(i)

        for idx in changed_indices:
            model_idx = self.index(idx, 0)
            self.dataChanged.emit(model_idx, model_idx, [])  # 空 roles = 全部变更，强制 Delegate 重绘

    # ── 精准插入 ──────────────────────────────────────────

    def _insert_rows(self, new_infos: list[ImageInfo]) -> None:
        """追加新行到列表末尾。

        Args:
            new_infos: ImageInfo 列表。
        """
        if not new_infos:
            return
        new_items = list(new_infos)
        start = len(self.images)
        self.beginInsertRows(QModelIndex(), start, start + len(new_items) - 1)
        self.images.extend(new_items)
        self.endInsertRows()
        self.total_count += len(new_items)
        self.Update_Totalcount_Signal.emit(self.total_count)

    # ── 兼容旧接口 ────────────────────────────────────────

    def add_image(self, img_infos: list | None = None) -> None:
        """兼容旧调用方，触发全量刷新。"""
        self.refresh_data()

    def delete_image(self, filenames: list[str]) -> None:
        """兼容旧调用方，触发全量刷新。"""
        self.refresh_data()
