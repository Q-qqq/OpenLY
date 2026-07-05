"""图像列表 Model —— 缩略图缓存和懒加载列表显示。

从 ``APP/Ops/sift.py`` 迁移（LRUCache/ImageListModel/ImageListDelegate）。

View 层组件（QAbstractListModel + QStyledItemDelegate），放在 models/
因为它们是 Qt Model-View 框架的 Model 端。
"""

from __future__ import annotations

import datetime
from collections import OrderedDict

from PySide6.QtCore import (
    Qt, Signal,
    QAbstractListModel, QModelIndex, QPersistentModelIndex,
    QTimer, QSize,
)
from PySide6.QtGui import QPainter, QPixmap, QImage, QColor
from PySide6.QtWidgets import QStyledItemDelegate, QStyle

from ultralytics.utils import PROGRESS_BAR

from openly.modules.datasets.contracts.ImageInfo import ImageInfo

# ═══════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════

# 资源路径（暂用反斜杠，兼容 APP 目录约定）
_RESOURCE_ERROR_PNG = ".\\APP\\resources\\images\\error.png"
_RESOURCE_HOLDER_PNG = ".\\APP\\resources\\images\\holder.png"
_RESOURCE_BG_PNG = ".\\APP\\resources\\images\\background.png"

# 懒加载 & 缓存默认参数
DEFAULT_LOAD_COUNT = 100
DEFAULT_CACHE_SIZE = 500

# ═══════════════════════════════════════════════════════════
# 缓存
# ═══════════════════════════════════════════════════════════

class LRUCache:
    """基于 OrderedDict 的 LRU 缓存（纯 Python，无 Qt 依赖）。

    用于缓存已加载的缩略图 QPixmap，减少磁盘 I/O。
    当缓存达到容量上限时，自动淘汰最久未使用的条目。

    Attributes:
        cache: OrderedDict 存储缓存条目，键为路径字符串。
        max_size: 缓存最大条目数，默认 500。
    """

    def __init__(self, max_size: int = 500) -> None:
        """初始化 LRU 缓存。

        Args:
            max_size: 缓存最大容量，超过时淘汰最久未使用的条目。
        """
        self.cache: OrderedDict = OrderedDict()
        self.max_size = max_size

    def get(self, key: str):
        """获取缓存条目，命中时将条目移至末尾（标记为最近使用）。

        Args:
            key: 缓存键（缩略图路径字符串）。

        Returns:
            缓存的值，未命中时返回 None。
        """
        if key in self.cache:
            self.cache.move_to_end(key)  # 标记为最近使用
            return self.cache[key]
        return None

    def put(self, key: str, value) -> None:
        """存入缓存条目，容量满时淘汰最久未使用的条目。

        Args:
            key: 缓存键（缩略图路径字符串）。
            value: 缓存值（QPixmap 对象）。
        """
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)  # last=False 删除最旧条目（FIFO/LRU）
        self.cache[key] = value

    def clear(self) -> None:
        """清空所有缓存条目。"""
        self.cache.clear()


# ═══════════════════════════════════════════════════════════
# 图像列表 Model（懒加载 + 缩略图缓存）
# ═══════════════════════════════════════════════════════════

class ImageListModel(QAbstractListModel):
    """图像列表的 Qt Model —— 基于 ``fetchMore`` 的懒加载 + 缩略图缓存。

    Qt 标准做法：``rowCount()`` 只返回已加载行数，``canFetchMore()`` 告知
    Qt 还有更多数据，View 滚动时自动调用 ``fetchMore()`` 追加。

    核心设计：
    - **不持有数据库引用**：所有 I/O 操作通过信号发出请求，
      由外部（ViewModel/Service）连接信号并执行实际的数据库查询，
      查询结果通过 ``set_total_count()`` / ``append_data()`` 回填。
    - **懒加载**：通过 ``canFetchMore`` / ``fetchMore`` 按需分块追加，
      每次 ``DEFAULT_LOAD_COUNT`` 条，通过 ``DataBlockRequested`` 信号请求外部加载。
    - **缩略图缓存**：LRU 内存缓存已加载的缩略图 QPixmap。
    - **动态筛选**：支持 SQL WHERE 条件筛选，筛选后通过信号重新请求数据。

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

        不持有任何数据库引用或 dataset 引用。
        增删方法（add_image / delete_image）暴露为公开方法，
        供外部通过信号绑定。数据请求通过 CountRequested / DataBlockRequested /
        DeleteDataRequested 信号发出，由外部连接并执行实际 I/O。

        Args:
            parent: Qt 父对象。
        """
        super().__init__(parent)
        self.images: list[ImageInfo] = []
        self.total_count = 0
        self._thumb_base: str = ""  # 缩略图目录基路径，由外部设置

        # 缩略图缓存
        self.thumbnails_cache = LRUCache(DEFAULT_CACHE_SIZE)

        # 加载配置 & 状态
        self.load_count = DEFAULT_LOAD_COUNT
        self.filter_conditions = ""
        self._fetching = False  # 当前是否有正在进行的 fetchMore 请求

        # 占位图
        self.thumbnail_holder = QPixmap(_RESOURCE_HOLDER_PNG)
        self.thumbnail_error = QPixmap(_RESOURCE_ERROR_PNG)

    # ── Qt Model-View 核心 ──

    def rowCount(self, parent=QModelIndex()) -> int:
        """返回已加载的行数（含空模型情况）。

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

    # ── 公开回填方法（外部 I/O 完成后调用） ──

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

    # ── 数据刷新 ──

    def refresh_data(self, start_column: int = 0) -> None:
        """重置并触发首次数据加载。

        清空已有数据，发射 CountRequested 信号请求外部重新查询总数。
        外部查询完成后调用 set_total_count() → 自动触发 DataBlockRequested。

        Args:
            start_column: 保留参数，兼容旧调用签名（fetchMore 模式下忽略）。
        """
        self.beginResetModel()
        self.images = []
        self._fetching = False
        self.endResetModel()
        self.CountRequested.emit(self.filter_conditions)
        QTimer.singleShot(100, lambda: self.Reselect_Image_Signal.emit())

    # ── 数据块加载（发射请求信号） ──

    def _fetch_block(self, start_row: int) -> None:
        """发射 DataBlockRequested 信号请求外部加载数据块。

        外部连接此信号，查询数据库后调用 append_data() 回填。

        Args:
            start_row: 起始行号（通常等于 len(self.images)）。
        """
        self._fetching = True
        block_size = min(self.load_count, self.total_count - start_row)
        self.DataBlockRequested.emit(start_row, block_size, self.filter_conditions)

    # ── 数据访问 ──

    def data(self, index: QModelIndex | QPersistentModelIndex, role=Qt.ItemDataRole.DisplayRole):
        """Qt Model-View 框架的核心数据访问方法。

        根据 role 返回不同数据：
        - DecorationRole: 缩略图 QPixmap。
        - DisplayRole: 文件名。
        - UserRole: 完整 ImageInfo 对象。
        - ToolTipRole: 格式化的图像详细信息。

        注意：fetchMore 模式下，Qt 只会对已加载的行调用 data()，
        不需要返回 "加载中..." 占位内容。
        """
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= len(self.images):
            return None

        item = self.images[row]
        if role == Qt.ItemDataRole.DecorationRole:
            return self.get_thumbnail(self._thumb_path(item.filename))
        elif role == Qt.ItemDataRole.DisplayRole:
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

    def set_thumb_base(self, path: str) -> None:
        """设置缩略图目录基路径，由外部在初始化时调用。"""
        self._thumb_base = path

    def _thumb_path(self, filename: str) -> str:
        """从文件名推导缩略图绝对路径。

        Args:
            filename: 原图文件名（如 ``cat.jpg``）。

        Returns:
            缩略图绝对路径（如 ``<thumb_base>/thumb_cat.png``）。
        """
        import os
        stem = os.path.splitext(filename)[0] if filename else ""
        return f"{self._thumb_base}/thumb_{stem}.png"

    def get_thumbnail(self, thumbnail_path: str) -> QPixmap:
        """获取缩略图（先查 LRU 内存缓存，未命中则同步从磁盘加载）。

        Args:
            thumbnail_path: 缩略图文件路径。

        Returns:
            加载成功的 QPixmap，失败时返回错误占位图。
        """
        if not thumbnail_path or not isinstance(thumbnail_path, str):
            return self.thumbnail_holder

        cached = self.thumbnails_cache.get(thumbnail_path)
        if cached and not cached.isNull():
            return cached

        try:
            img = QImage(thumbnail_path)
            if img.isNull():
                raise ValueError("Failed to load image")
            pixmap = QPixmap.fromImage(img)
            if pixmap.isNull():
                raise ValueError("Failed to convert")
            self.thumbnails_cache.put(thumbnail_path, pixmap)
            return pixmap
        except Exception:
            return self.thumbnail_error

    # ── 筛选 ──

    def apply_filter(self, conditions: str) -> None:
        """应用筛选条件并刷新数据。

        Args:
            conditions: SQL WHERE 条件字符串（不含 "WHERE" 关键字）。
        """
        self.filter_conditions = conditions
        self.refresh_data()

    # ── 公开增删方法（供外部信号绑定） ──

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


# ═══════════════════════════════════════════════════════════
# 图像列表委托
# ═══════════════════════════════════════════════════════════

class ImageListDelegate(QStyledItemDelegate):
    """自定义图像列表项绘制委托。

    负责每个列表项的视觉呈现：
    - 背景纹理（background.png）。
    - 缩略图居中缩放绘制。
    - 文件名叠加层（底部半透明背景 + 绿色文字）。
    - 选中/悬停状态的高亮蒙层。

    Attributes:
        hover_row: 当前鼠标悬停的行号（-1 表示无悬停）。
        background: 列表项背景纹理图。
    """

    def __init__(self, parent=None) -> None:
        """初始化绘制委托。

        Args:
            parent: Qt 父对象（通常是 QListView）。
        """
        super().__init__(parent)
        self.hover_row = -1
        self.background = QPixmap(_RESOURCE_BG_PNG)

    def paint(self, painter: QPainter, option, index: QModelIndex | QPersistentModelIndex) -> None:
        """绘制单个列表项。

        绘制顺序：
        1. 背景纹理。
        2. 状态蒙层（选中/悬停）。
        3. 缩略图（居中、等比缩放）。
        4. 文件名叠加层（底部半透明条 + 文字）。

        使用视口裁剪优化：完全在视口外的项跳过绘制。

        Args:
            painter: QPainter 绘制上下文。
            option: QStyleOptionViewItem，包含绘制区域和状态信息。
            index: 数据模型索引。
        """
        # 视口裁剪优化：跳过不可见的项
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return

        painter.save()

        # 1. 绘制背景纹理
        painter.drawPixmap(option.rect, self.background)

        # 2. 状态蒙层
        if option.state & QStyle.StateFlag.State_Selected:
            # 选中态：深蓝色半透明蒙层
            painter.fillRect(option.rect, QColor(26, 72, 95, 180))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            # 悬停态：浅蓝色半透明蒙层
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))
            self.hover_row = index.row()

        # 3. 缩略图绘制（居中 + 等比缩放）
        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if pixmap and not pixmap.isNull():
            h = pixmap.height()
            w = pixmap.width()
            # 可用区域：预留底部 25px 给文字，左右各 5px 边距
            show_h = option.rect.height() - 25
            show_w = option.rect.width() - 10
            # 计算等比缩放比例（取宽度和高度比例的较小值）
            s = min(show_h / h, show_w / w) if h > 0 and w > 0 else 1.0
            w = int(w * s)
            h = int(h * s)
            # 居中定位
            img_rect = option.rect.adjusted(
                5 + (show_w - w) // 2,
                5 + (show_h - h) // 2,
                0, 0,
            )
            img_rect.setWidth(w)
            img_rect.setHeight(h)
            painter.drawPixmap(img_rect, pixmap)

            # 4. 文件名叠加层
            font = painter.font()
            font.setPointSize(10)
            painter.setFont(font)
            text = index.data(Qt.ItemDataRole.DisplayRole)
            # 底部 20px 半透明背景条
            text_rect = option.rect.adjusted(0, option.rect.height() - 20, 0, 0)
            text_rect.setHeight(20)
            painter.fillRect(text_rect, QColor(26, 72, 95, 150))
            # 绿色文字（居中对齐）
            painter.setPen(QColor(0, 255, 157))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, text)

        painter.restore()

    def sizeHint(self, option, index) -> QSize:
        """返回列表项的推荐尺寸。

        Args:
            option: QStyleOptionViewItem。
            index: 数据模型索引。

        Returns:
            固定尺寸 190×205（宽×高）。
        """
        return QSize(190, 205)
