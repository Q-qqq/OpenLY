"""图像列表委托 —— 缩略图缓存 + 自定义绘制。

负责 QListView 每个列表项的视觉呈现和缩略图管理。
遵循 MVVM 原则：缩略图加载和缓存属于 View 层关注的内容。

从 ``openly.modules.datasets.models.image_list_model`` 拆分，
缩略图逻辑从 ``ImageListModel`` 移入此类。
"""

from __future__ import annotations

from PySide6.QtCore import (
    Qt, QSize, QModelIndex, QPersistentModelIndex,
)
from PySide6.QtGui import QPainter, QPixmap, QImage, QColor
from PySide6.QtWidgets import QStyledItemDelegate, QStyle

from openly.modules.datasets.models.lru_cache import LRUCache

# ═══════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════

_RESOURCE_ERROR_PNG = ".\\APP\\resources\\images\\error.png"
_RESOURCE_HOLDER_PNG = ".\\APP\\resources\\images\\holder.png"
_RESOURCE_BG_PNG = ".\\APP\\resources\\images\\background.png"

DEFAULT_CACHE_SIZE = 500


class ImageListDelegate(QStyledItemDelegate):
    """自定义图像列表项绘制委托 —— 管理缩略图缓存和视觉呈现。

    负责每个列表项的视觉呈现：
    - 背景纹理（background.png）。
    - 缩略图居中缩放绘制。
    - 文件名叠加层（底部半透明背景 + 绿色文字）。
    - 选中/悬停状态的高亮蒙层。

    缩略图通过 LRU 内存缓存管理：
    - 文件名 → 缩略图路径 → QPixmap。
    - 容量上限 DEFAULT_CACHE_SIZE，自动淘汰最久未使用的条目。

    Attributes:
        hover_row: 当前鼠标悬停的行号（-1 表示无悬停）。
        background: 列表项背景纹理图。
    """

    def __init__(self, thumb_base: str = "", parent=None) -> None:
        """初始化绘制委托。

        Args:
            thumb_base: 缩略图目录基路径，可通过 set_thumb_base() 后续设置。
            parent: Qt 父对象（通常是 QListView）。
        """
        super().__init__(parent)
        self.hover_row = -1
        self._thumb_base = thumb_base

        # ── 缩略图缓存 ──
        self._thumbnail_cache = LRUCache(DEFAULT_CACHE_SIZE)

        # ── 占位图 ──
        self._thumbnail_holder = QPixmap(_RESOURCE_HOLDER_PNG)
        self._thumbnail_error = QPixmap(_RESOURCE_ERROR_PNG)
        self.background = QPixmap(_RESOURCE_BG_PNG)

    # ═══════════════════════════════════════════════════════
    # 缩略图基路径
    # ═══════════════════════════════════════════════════════

    def set_thumb_base(self, path: str) -> None:
        """设置缩略图目录基路径。

        切换项目时需要调用此方法更新路径，
        同时清空缩略图缓存以避免显示旧项目的缩略图。

        Args:
            path: 缩略图目录的绝对路径。
        """
        if self._thumb_base != path:
            self._thumbnail_cache.clear()
        self._thumb_base = path

    # ═══════════════════════════════════════════════════════
    # 缩略图加载（从 Model 移入）
    # ═══════════════════════════════════════════════════════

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

    def _get_thumbnail(self, filename: str) -> QPixmap:
        """获取缩略图（先查 LRU 内存缓存，未命中则同步从磁盘加载）。

        Args:
            filename: 原图文件名，用于推导缩略图路径。

        Returns:
            加载成功的 QPixmap，失败时返回错误占位图。
        """
        thumbnail_path = self._thumb_path(filename)

        cached = self._thumbnail_cache.get(thumbnail_path)
        if cached and not cached.isNull():
            return cached

        try:
            img = QImage(thumbnail_path)
            if img.isNull():
                raise ValueError("Failed to load image")
            pixmap = QPixmap.fromImage(img)
            if pixmap.isNull():
                raise ValueError("Failed to convert")
            self._thumbnail_cache.put(thumbnail_path, pixmap)
            return pixmap
        except Exception:
            return self._thumbnail_error

    # ═══════════════════════════════════════════════════════
    # 绘制
    # ═══════════════════════════════════════════════════════

    def paint(self, painter: QPainter, option, index: QModelIndex | QPersistentModelIndex) -> None:
        """绘制单个列表项。

        绘制顺序：
        1. 背景纹理。
        2. 状态蒙层（选中/悬停）。
        3. 缩略图（居中、等比缩放）—— 从 Model 获取文件名后按需加载。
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
            painter.fillRect(option.rect, QColor(26, 72, 95, 180))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))
            self.hover_row = index.row()

        # 3. 缩略图绘制（从 DisplayRole 获取文件名，按需加载缩略图）
        filename = index.data(Qt.ItemDataRole.DisplayRole)
        if filename:
            pixmap = self._get_thumbnail(filename)
        else:
            pixmap = self._thumbnail_holder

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
            text = filename  # 直接用已获取的 filename，避免重复 data() 调用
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
