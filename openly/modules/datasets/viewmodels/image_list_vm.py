"""图像列表 ViewModel —— Qt QAbstractListModel 适配层。

将 ImageInfo 数据适配为 QListView 可消费的格式，
管理懒加载、筛选、数据块请求等展示状态。

缩略图加载和缓存已移至 View 层的 ``ImageListDelegate``，
遵循 MVVM 原则：ViewModel 不持有渲染资源（QPixmap）。
"""

from __future__ import annotations

import datetime

from PySide6.QtCore import (
    Qt, Signal,
    QAbstractListModel, QModelIndex, QPersistentModelIndex,
    QTimer,
)

from ultralytics.utils import PROGRESS_BAR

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
    - **不持有渲染资源**：缩略图 QPixmap 的加载和缓存由 View 层的
      ``ImageListDelegate`` 负责，遵循 MVVM 原则。

    通知信号（Model → 外部）:
        Update_Imglabel_Signal: 请求更新图像标注控件。
        Reselect_Image_Signal: 请求重新选择图像（筛选/删除后）。
        Update_Totalcount_Signal: 总数变更通知。

    请求信号（Model → 外部，需外部连接并执行 I/O 后回调）:
        CountRequested: 请求查询总数，外部查询后调用 set_total_count()。
        DataBlockRequested: 请求加载数据块，外部查询后调用 append_data()。
        DeleteDataRequested: 请求删除单条图像的外部关联数据。
    """

    # ── 通知信号 ──
    Update_Imglabel_Signal = Signal(dict)
    Reselect_Image_Signal = Signal()
    Update_Totalcount_Signal = Signal(int)

    # ── 请求信号（外部连接以执行 I/O） ──
    CountRequested = Signal(str)  # conditions
    DataBlockRequested = Signal(int, int, str)  # offset, limit, conditions
    DeleteDataRequested = Signal(str)  # filename

    def __init__(self, parent=None) -> None:
        """初始化图像列表 Model。

        不持有任何数据库引用或渲染资源。
        增删方法（add_image / delete_image）暴露为公开方法，
        供外部通过信号绑定。数据请求通过 CountRequested / DataBlockRequested /
        DeleteDataRequested 信号发出，由外部连接并执行实际 I/O。

        Args:
            parent: Qt 父对象（通常为 QListView）。
        """
        super().__init__(parent)
        self.images: list[ImageInfo] = []
        self.total_count = 0

        # 加载配置 & 状态
        self.load_count = DEFAULT_LOAD_COUNT
        self.filter_conditions = ""
        self._fetching = False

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

        设置总数后若 > 0 自动触发首次数据块请求，
        确保首屏不为空。

        Args:
            count: 当前筛选条件下的总记录数。
        """
        self.total_count = count
        self.Update_Totalcount_Signal.emit(count)
        if count > 0:
            self._fetch_block(0)

    def append_data(self, items: list[ImageInfo]) -> None:
        """外部数据加载完成后调用此方法追加数据到列表末尾。

        处理 beginInsertRows / endInsertRows 以通知 Qt View 更新。

        Args:
            items: 从数据库查询到的 ImageInfo 列表。
        """
        self._fetching = False
        if not items:
            return
        end = len(self.images)
        self.beginInsertRows(QModelIndex(), end, end + len(items) - 1)
        self.images.extend(items)
        self.endInsertRows()

    # ═══════════════════════════════════════════════════════
    # 数据刷新
    # ═══════════════════════════════════════════════════════

    def refresh_data(self) -> None:
        """重置并触发首次数据加载。

        清空已有数据，发射 CountRequested 信号请求外部重新查询总数。
        外部查询完成后调用 set_total_count() → 自动触发 DataBlockRequested。
        """
        self.beginResetModel()
        self.images = []
        self._fetching = False
        self.endResetModel()
        self.CountRequested.emit(self.filter_conditions)
        QTimer.singleShot(100, lambda: self.Reselect_Image_Signal.emit())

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
        - ToolTipRole: 格式化的图像详细信息。

        注意：缩略图由 View 层的 ImageListDelegate 负责加载和缓存，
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
        elif role == Qt.ItemDataRole.ToolTipRole:
            added = datetime.datetime.fromtimestamp(item.added_date)
            return (
                f"id: {item.id}\n"
                f"时间：{added.strftime('%Y-%m-%d')}\n"
                f"图像: {item.filename}\n"
                f"数据集：{item.train_val}\n"
                f"种类：{item.categories}\n"
                f"尺寸：{item.width}x{item.height}\n"
                f"tags: {item.tags}"
            )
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
    # 公开增删方法（供外部信号绑定）
    # ═══════════════════════════════════════════════════════

    def add_image(self, img_infos: list) -> None:
        """响应添加数据事件，完全刷新列表。

        发射 CountRequested 信号请求外部重新查询总数和数据。
        """
        self.refresh_data()

    def delete_image(self, filenames: list[str]) -> None:
        """删除图像（带进度条、支持中断）。

        从 images 列表中移除匹配的行，发射 DeleteDataRequested 信号
        请求外部删除关联数据，更新 total_count，并显示删除进度。

        Args:
            filenames: 要删除的图像文件名列表。
        """
        del_n = 0
        del_len = len(filenames)
        pending: set[str] = set(filenames)
        PROGRESS_BAR.start("删除样本", "start...", [0, del_len], True)
        for i in range(len(self.images) - 1, -1, -1):
            item = self.images[i]
            if item.filename in pending:
                self.beginRemoveRows(QModelIndex(), i, i)
                del self.images[i]
                self.endRemoveRows()
                self.total_count -= 1
                self.DeleteDataRequested.emit(item.filename)
                pending.discard(item.filename)
                del_n += 1
                PROGRESS_BAR.setValue(del_n, f"删除 {item.filename}")
                if PROGRESS_BAR.isStop() or del_n == del_len:
                    break
        if not PROGRESS_BAR.isStop():
            for img_path in list(pending):
                self.total_count -= 1
                self.DeleteDataRequested.emit(img_path)
                del_n += 1
                PROGRESS_BAR.setValue(del_n, f"删除 {img_path}")
                if PROGRESS_BAR.isStop() or del_n == del_len:
                    break
        PROGRESS_BAR.close()
        self.Update_Totalcount_Signal.emit(self.total_count)
        self.Reselect_Image_Signal.emit()
