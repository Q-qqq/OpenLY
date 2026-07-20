"""图像列表委托 —— 原图缩放缓存 + 自定义绘制。

负责 QListView 每个列表项的视觉呈现和图像缓存管理。
遵循 MVVM 原则：图像加载和缓存属于 View 层关注的内容。

不再读取预生成的缩略图，改为从 ``ImageInfo.full_path`` 加载原图
并缩放至列表项显示尺寸后缓存。

从 ``openly.modules.datasets.models.image_list_model`` 拆分，
图像加载逻辑从 ``ImageListModel`` 移入此类。
"""

from __future__ import annotations

from PySide6.QtCore import (
    Qt, QSize, QModelIndex, QPersistentModelIndex,
)
from PySide6.QtGui import QPainter, QPixmap, QImage, QColor
from PySide6.QtWidgets import QStyledItemDelegate, QStyle

from openly.modules.datasets.models.lru_cache import LRUCache
from openly.modules.datasets.viewmodels.image_list_vm import ImageListModel
from openly.share import LOGGER

# ═══════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════

_RESOURCE_ERROR_PNG = ".\\resources\\images\\error.png"
_RESOURCE_HOLDER_PNG = ".\\resources\\images\\holder.png"
_RESOURCE_BG_PNG = ".\\resources\\images\\background.png"

DEFAULT_CACHE_SIZE = 500


class ImageListDelegate(QStyledItemDelegate):
    """自定义图像列表项绘制委托 —— 管理图像缓存和视觉呈现。

    负责每个列表项的视觉呈现：
    - 背景纹理（background.png）。
    - 原图缩放后居中绘制。
    - 文件名叠加层（底部半透明背景 + 绿色文字）。
    - 选中/悬停状态的高亮蒙层。

    图像通过 LRU 内存缓存管理：
    - 原图路径 → 缩放后的 QPixmap。
    - 容量上限 DEFAULT_CACHE_SIZE，自动淘汰最久未使用的条目。
    - 列表项尺寸变化时自动清空缓存，以新尺寸重新缩放。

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
        self._item_size = QSize(190, 205)  # 默认尺寸，后续根据视口高度自适应

        # ── 图像缓存 ──
        self._image_cache = LRUCache(DEFAULT_CACHE_SIZE)

        # ── 占位图 ──
        self._image_holder = QPixmap(_RESOURCE_HOLDER_PNG)
        self._image_error = QPixmap(_RESOURCE_ERROR_PNG)
        self.background = QPixmap(_RESOURCE_BG_PNG)

    # ═══════════════════════════════════════════════════════
    # 图像加载（从原图缩放）
    # ═══════════════════════════════════════════════════════

    def _get_scaled_image(self, image_path: str) -> QPixmap:
        """获取缩放后的图像（先查 LRU 内存缓存，未命中则从原图加载并缩放）。

        加载原图后缩放至列表项显示区域尺寸再缓存，
        避免缓存全分辨率原图导致内存占用过高。

        Args:
            image_path: 原图绝对路径（来自 ImageInfo.full_path）。

        Returns:
            缩放后的 QPixmap，失败时返回错误占位图。
        """
        if not image_path:
            return self._image_holder

        cached = self._image_cache.get(image_path)
        if cached and not cached.isNull():
            return cached

        try:
            img = QImage(image_path)
            if img.isNull():
                raise ValueError("Failed to load image")

            # 缩放至列表项显示区域尺寸（扣除底部文件名条 25px）
            show_h = max(1, self._item_size.height() - 25)
            show_w = max(1, self._item_size.width() - 10)
            scaled = img.scaled(
                show_w, show_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            pixmap = QPixmap.fromImage(scaled)
            if pixmap.isNull():
                raise ValueError("Failed to convert")
            self._image_cache.put(image_path, pixmap)
            return pixmap
        except Exception as e:
            LOGGER.warning(f"加载可视化图像失败 path={image_path}\n {e}")
            return self._image_error

    # ═══════════════════════════════════════════════════════
    # 绘制
    # ═══════════════════════════════════════════════════════

    # ── 数据集名称映射 ──────────────────────────────────
    _DATASET_LABELS: dict[str, str] = {
        "train": "训练集",
        "val": "验证集",
        "not_train": "非训练集",
    }

    def paint(self, painter: QPainter, option, index: QModelIndex | QPersistentModelIndex) -> None:
        """绘制单个列表项。

        绘制顺序：
        1. 背景纹理。
        2. 状态蒙层（选中/悬停）。
        3. 数据集名称（顶部半透明条 + 文字）。
        4. 原图缩放（居中、等比缩放）—— 从 FilePathRole 获取全路径后按需加载。
        5. 文件名叠加层（底部半透明条 + 文字）。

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

        bottom_bar_h = 20

        # 3. 原图缩放绘制（从 FilePathRole 获取全路径，按需加载并缩放）
        image_path = index.data(ImageListModel.FilePathRole)
        pixmap = self._get_scaled_image(image_path) if image_path else self._image_holder

        if pixmap and not pixmap.isNull():
            h = pixmap.height()
            w = pixmap.width()
            # 可用区域：预留底部 bottom_bar_h 给文字，左右各 5px 边距
            show_h = option.rect.height() - bottom_bar_h
            show_w = option.rect.width() - 10
            # 计算等比缩放比例（取宽度和高度比例的较小值）
            s = min(show_h / h, show_w / w) if h > 0 and w > 0 else 1.0
            w = int(w * s)
            h = int(h * s)
            # 居中定位（顶部留 5px 边距）
            img_rect = option.rect.adjusted(
                5 + (show_w - w) // 2,
                5 + (show_h - h) // 2,
                0, 0,
            )
            img_rect.setWidth(w)
            img_rect.setHeight(h)
            painter.drawPixmap(img_rect, pixmap)

            # 4. 数据集名称（图像右上角覆盖文字）
            image_info = index.data(Qt.ItemDataRole.UserRole)
            if image_info is not None:
                train_val = getattr(image_info, "train_val", "")
                dataset_label = self._DATASET_LABELS.get(train_val, train_val)
                if dataset_label:
                    font = painter.font()
                    font.setPointSize(9)
                    painter.setFont(font)
                    # 右下角留 4px 边距，文字右对齐
                    label_rect = img_rect.adjusted(0, 0, -4, img_rect.height() - 16)
                    label_rect.setHeight(16)
                    # 文字描边效果：先画黑色底层，再画亮色上层
                    painter.setPen(QColor(0, 0, 0, 180))
                    painter.drawText(label_rect.adjusted(1, 1, 1, 1),
                                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, dataset_label)
                    painter.drawText(label_rect.adjusted(-1, -1, -1, -1),
                                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, dataset_label)
                    painter.setPen(QColor(180, 220, 255))
                    painter.drawText(label_rect,
                                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, dataset_label)

            # 5. 文件名叠加层（底部）
            filename = index.data(Qt.ItemDataRole.DisplayRole)
            if filename:
                font = painter.font()
                font.setPointSize(10)
                painter.setFont(font)
                text_rect = option.rect.adjusted(0, option.rect.height() - bottom_bar_h, 0, 0)
                text_rect.setHeight(bottom_bar_h)
                painter.fillRect(text_rect, QColor(26, 72, 95, 150))
                # 绿色文字（居中对齐）
                painter.setPen(QColor(0, 255, 157))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, filename)

        painter.restore()

    # ═══════════════════════════════════════════════════════
    # 动态尺寸
    # ═══════════════════════════════════════════════════════

    def set_item_height(self, height: int) -> None:
        """根据视口高度自适应列表项尺寸，宽度按原比例缩放。

        尺寸变化时清空图像缓存，以便按新尺寸重新缩放原图。

        Args:
            height: 目标高度（通常来自 QListView.viewport().height()）。
        """
        if height < 50:  # 最小高度保护
            return
        new_size = QSize(height, height)
        if self._item_size != new_size:
            self._item_size = new_size
            self._image_cache.clear()  # 尺寸变化，清除缓存以新尺寸重新缩放
            parent = self.parent()
            if parent is not None:
                parent.scheduleDelayedItemsLayout()

    def sizeHint(self, option, index) -> QSize:
        """返回列表项的推荐尺寸。

        Args:
            option: QStyleOptionViewItem。
            index: 数据模型索引。

        Returns:
            动态尺寸，高度由 set_item_height() 设定，宽度保持比例。
        """
        return self._item_size
