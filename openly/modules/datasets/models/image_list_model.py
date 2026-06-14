"""图像列表 Model —— 缩略图加载、缓存和列表显示。

从 ``APP/Ops/sift.py`` 迁移（ThumbnailSignals/ThumbnailLoader/LRUCache/
DiskCache/ImageListModel/ImageListDelegate）。

View 层组件（QAbstractListModel + QStyledItemDelegate），放在 models/
因为它们是 Qt Model-View 框架的 Model 端。
"""

from __future__ import annotations

import copy
import datetime
import hashlib
from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import (
    QObject, Qt, Signal, Slot,
    QAbstractListModel, QModelIndex, QPersistentModelIndex,
    QRunnable, QThreadPool, QTimer, QSize,
)
from PySide6.QtGui import QPainter, QPixmap, QImage, QColor
from PySide6.QtWidgets import QStyledItemDelegate, QStyle

from ultralytics.utils import LOGGER, PROGRESS_BAR


# ═══════════════════════════════════════════════════════════
# 缩略图异步加载
# ═══════════════════════════════════════════════════════════

class ThumbnailSignals(QObject):
    """缩略图加载完成信号。"""
    result = Signal(QPixmap)


class ThumbnailLoader(QRunnable):
    """后台线程加载缩略图，完成后通过信号发送 QPixmap。"""

    def __init__(self, thumbnail_path: str) -> None:
        super().__init__()
        self.thumbnail_path = thumbnail_path if (thumbnail_path and isinstance(thumbnail_path, str)) else ""
        self.thumbnail_error = ".\\APP\\resources\\images\\error.png"
        self.signals = ThumbnailSignals()

    def run(self) -> None:
        try:
            if not self.thumbnail_path or not Path(self.thumbnail_path).exists():
                raise FileNotFoundError(f"Invalid thumbnail path: {self.thumbnail_path}")
            img = QImage(self.thumbnail_path)
            if img.isNull():
                raise ValueError("Failed to load image")
            pixmap = QPixmap.fromImage(img)
            if pixmap.isNull():
                raise ValueError("Failed to convert to pixmap")
            self.signals.result.emit(pixmap)
        except Exception as e:
            LOGGER.error(f"加载缩略图 {self.thumbnail_path} 错误：{e}")
            try:
                error_pix = QPixmap(self.thumbnail_error)
                if error_pix.isNull():
                    error_pix = QPixmap(100, 100)
                    error_pix.fill(Qt.GlobalColor.red)
                self.signals.result.emit(error_pix)
            except Exception:
                pass


class DataLoaderSignal(QObject):
    """数据加载完成信号。"""
    finished = Signal(int, list)


class DataLoader(QRunnable):
    """后台线程查询数据库，完成后通过信号发送结果。"""

    def __init__(self, image_db, offset: int, limit: int, conditions: str) -> None:
        super().__init__()
        self.image_db = image_db
        self.offset = offset
        self.limit = limit
        self.conditions = conditions
        self.signals = DataLoaderSignal()

    def run(self) -> None:
        try:
            data = self.image_db.queryImages(self.conditions, self.offset, self.limit)
            self.signals.finished.emit(self.offset, data)
        except Exception as e:
            LOGGER.error(f"数据库数据加载失败：{e}")
            self.signals.finished.emit(self.offset, [])


# ═══════════════════════════════════════════════════════════
# 缓存
# ═══════════════════════════════════════════════════════════

class LRUCache:
    """基于 OrderedDict 的 LRU 缓存（纯 Python，无 Qt）。"""

    def __init__(self, max_size: int = 500) -> None:
        self.cache: OrderedDict = OrderedDict()
        self.max_size = max_size

    def get(self, key: str):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def put(self, key: str, value) -> None:
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)
        self.cache[key] = value

    def clear(self) -> None:
        self.cache.clear()


class DiskCache:
    """磁盘缩略图缓存 —— MD5 哈希文件名 + PNG 存储。"""

    def __init__(self, cache_dir: str = ".\\APP\\resources\\cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, original_path: str) -> Path:
        file_hash = hashlib.md5(original_path.encode()).hexdigest()
        return self.cache_dir / f"{file_hash}.cache"

    def get(self, original_path: str) -> QPixmap | None:
        cache_file = self.get_cache_path(original_path)
        if cache_file.exists():
            try:
                pixmap = QPixmap(str(cache_file))
                if not pixmap.isNull():
                    return pixmap
            except Exception:
                cache_file.unlink()
        return None

    def put(self, original_path: str, pixmap: QPixmap) -> bool:
        if pixmap.isNull():
            return False
        cache_file = self.get_cache_path(original_path)
        try:
            return pixmap.save(str(cache_file), "PNG")
        except Exception:
            return False

    def clear(self) -> bool:
        try:
            for f in self.cache_dir.glob("*.cache"):
                f.unlink()
            return True
        except Exception:
            return False


# ═══════════════════════════════════════════════════════════
# 图像列表 Model（懒加载 + 缩略图缓存）
# ═══════════════════════════════════════════════════════════

class ImageListModel(QAbstractListModel):
    """图像列表的 Qt Model —— 支持懒加载、缩略图缓存、动态筛选。

    信号:
        Update_Imglabel_Signal: 请求更新图像标注控件。
        Reselect_Image_Signal: 请求重新选择图像。
        Update_Totalcount_Signal: 总数变更通知。
    """

    Update_Imglabel_Signal = Signal(dict)
    Reselect_Image_Signal = Signal()
    Update_Totalcount_Signal = Signal(int)

    def __init__(self, dataset, parent=None) -> None:
        super().__init__(parent)
        self.images: list[dict | None] = []
        self.total_count = 0

        # 缩略图缓存
        self.thumbnails_cache = LRUCache(500)
        self.loading_thumbnails: set[str] = set()

        # 数据加载配置
        self.load_count = 100
        self.filter_conditions = ""

        # 加载状态
        self.loaded_ranges: list[tuple[int, int]] = []
        self.pending_requests: set[int] = set()
        self.is_initialized = False

        # 占位图
        self.thumbnail_holder = QPixmap(".\\APP\\resources\\images\\holder.png")
        self.thumbnail_error = QPixmap(".\\APP\\resources\\images\\error.png")

        # 绑定数据集
        self.dataset = dataset
        if hasattr(dataset, 'Add_Images_Signal'):
            dataset.Add_Images_Signal.connect(self.add_images)
        if hasattr(dataset, 'Update_Images_Signal'):
            dataset.Update_Images_Signal.connect(self.update_images)
        if hasattr(dataset, 'Delete_Images_Signal'):
            dataset.Delete_Images_Signal.connect(self.delete_images)

    # ── 行数 ──

    def rowCount(self, parent=QModelIndex()) -> int:
        return self.total_count

    # ── 数据刷新 ──

    def load_total_count(self) -> None:
        self.total_count = self.dataset.db.queryCount(self.filter_conditions)
        self.Update_Totalcount_Signal.emit(self.total_count)

    def refresh_data(self, start_column: int = 0) -> None:
        self.load_total_count()
        self.beginResetModel()
        self.images = []
        self.loaded_ranges = []
        self.pending_requests = set()
        self.endResetModel()
        self.is_initialized = True
        self.load_more_data(start_column)
        QTimer.singleShot(100, lambda: self.Reselect_Image_Signal.emit())

    # ── 数据访问 ──

    def data(self, index: QModelIndex | QPersistentModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= self.total_count:
            return None

        row = index.row()
        loaded = self.ensure_data_loaded(row)
        if not loaded:
            if role == Qt.ItemDataRole.DecorationRole:
                return self.thumbnail_holder
            elif role == Qt.ItemDataRole.DisplayRole:
                return "加载中..."
            return None

        if row < len(self.images):
            item = self.images[row]
            if item is None:
                return None
            if role == Qt.ItemDataRole.DecorationRole:
                return self.get_thumbnail(item.get('thumbnail_path', ''))
            elif role == Qt.ItemDataRole.DisplayRole:
                return item.get("filename", "")
            elif role == Qt.ItemDataRole.UserRole:
                return copy.deepcopy(item)
            elif role == Qt.ItemDataRole.ToolTipRole:
                added = datetime.datetime.fromtimestamp(item.get("added_date", 0))
                return (
                    f"id: {item.get('id', '')}\n"
                    f"时间：{added.strftime('%Y-%m-%d')}\n"
                    f"图像: {item.get('filename', '')}\n"
                    f"数据集：{item.get('train_val', '')}\n"
                    f"种类：{item.get('categories', '')}\n"
                    f"尺寸：{item.get('width', 0)}x{item.get('height', 0)}\n"
                    f"tags: {item.get('tags', '')}"
                )
        return None

    def get_thumbnail(self, thumbnail_path: str) -> QPixmap:
        """获取缩略图（先查 LRU，再同步加载）。"""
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

    # ── 懒加载 ──

    def is_data_loaded(self, row: int) -> bool:
        for start, end in self.loaded_ranges:
            if start <= row < end:
                return True
        return False

    def is_data_requested(self, row: int) -> bool:
        block_start = (row // self.load_count) * self.load_count
        return block_start in self.pending_requests

    def ensure_data_loaded(self, row: int) -> bool:
        if self.is_data_loaded(row):
            return True
        if self.is_data_requested(row):
            return False
        self.load_more_data(row)
        return False

    def load_more_data(self, start_row: int) -> None:
        if start_row >= self.total_count:
            return
        block_start = (start_row // self.load_count) * self.load_count
        block_end = min(block_start + self.load_count, self.total_count)

        if self.is_data_loaded(start_row) or block_start in self.pending_requests:
            return

        if block_start > len(self.images):
            missing = block_start - len(self.images)
            self.beginInsertRows(QModelIndex(), len(self.images), block_start - 1)
            self.images.extend([None] * missing)
            self.endInsertRows()

        self.pending_requests.add(block_start)
        loader = DataLoader(
            self.dataset.db,
            block_start,
            block_end - block_start,
            self.filter_conditions,
        )
        loader.signals.finished.connect(self._handle_data_loaded)
        QThreadPool.globalInstance().start(loader)

    def _handle_data_loaded(self, start_row: int, new_data: list) -> None:
        if start_row in self.pending_requests:
            self.pending_requests.remove(start_row)
        if not new_data:
            return

        end_row = start_row + len(new_data)
        insert_start = start_row
        insert_end = end_row - 1

        if start_row == len(self.images):
            self.beginInsertRows(QModelIndex(), insert_start, insert_end)
            self.images.extend(new_data)
            self.endInsertRows()
            self.loaded_ranges.append((start_row, end_row))
        elif start_row < len(self.images):
            if end_row > len(self.images):
                ind = len(self.images)
                replace_count = ind - start_row
                self.images[start_row:ind] = new_data[:replace_count]
                remaining = new_data[replace_count:]
                if remaining:
                    self.beginInsertRows(QModelIndex(), ind, ind + len(remaining) - 1)
                    self.images.extend(remaining)
                    self.endInsertRows()
                self.loaded_ranges = [(r[0], r[1]) for r in self.loaded_ranges]
                self.loaded_ranges.append((start_row, end_row))
            else:
                self.images[start_row:end_row] = new_data
                for i, (s, e) in enumerate(self.loaded_ranges):
                    if s == start_row:
                        self.loaded_ranges[i] = (start_row, end_row)
                        break

        top_left = self.index(insert_start)
        bottom_right = self.index(min(insert_end, self.rowCount() - 1))
        self.dataChanged.emit(top_left, bottom_right)

    # ── 筛选 ──

    def apply_filter(self, conditions: str) -> None:
        self.filter_conditions = conditions
        self.refresh_data()

    # ── 数据集事件 ──

    def add_images(self, img_infos: list) -> None:
        self.refresh_data()

    def update_images(self, old_im_files: list, new_datas: list, reselect: bool) -> None:
        upd_n = 0
        for i, item in enumerate(self.images):
            if item is None:
                continue
            image_path = item.get("image_path", "")
            if image_path in old_im_files:
                old_idx = old_im_files.index(image_path)
                self.images[i].update(new_datas[old_idx])
                ix = self.index(i)
                self.dataChanged.emit(ix, ix)
                upd_n += 1
            if upd_n == len(old_im_files):
                break
        if reselect:
            self.Reselect_Image_Signal.emit()

    def delete_images(self, image_paths: list[str]) -> None:
        del_n = 0
        del_len = len(image_paths)
        PROGRESS_BAR.start("删除样本", "start...", [0, del_len], True)
        for i in range(len(self.images) - 1, -1, -1):
            item = self.images[i]
            if item is not None and item.get("image_path", "") in image_paths:
                self.beginRemoveRows(QModelIndex(), i, i)
                del self.images[i]
                self.endRemoveRows()
                self.total_count -= 1
                self.dataset._delete_data(item["image_path"])
                image_paths.remove(item["image_path"])
                del_n += 1
                PROGRESS_BAR.setValue(del_n, f"删除 {item['image_path']}")
                if PROGRESS_BAR.isStop() or del_n == del_len:
                    break
        if not PROGRESS_BAR.isStop():
            for img_path in image_paths:
                self.total_count -= 1
                self.dataset._delete_data(img_path)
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

    绘制缩略图 + 文件名叠加层，支持选中/悬停状态。
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.hover_row = -1
        self.background = QPixmap(".\\APP\\resources\\images\\background.png")

    def paint(self, painter: QPainter, option, index: QModelIndex | QPersistentModelIndex) -> None:
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return

        painter.save()
        painter.drawPixmap(option.rect, self.background)

        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(26, 72, 95, 180))
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))
            self.hover_row = index.row()

        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if pixmap and not pixmap.isNull():
            h = pixmap.height()
            w = pixmap.width()
            show_h = option.rect.height() - 25
            show_w = option.rect.width() - 10
            s = min(show_h / h, show_w / w) if h > 0 and w > 0 else 1.0
            w = int(w * s)
            h = int(h * s)
            img_rect = option.rect.adjusted(
                5 + (show_w - w) // 2,
                5 + (show_h - h) // 2,
                0, 0,
            )
            img_rect.setWidth(w)
            img_rect.setHeight(h)
            painter.drawPixmap(img_rect, pixmap)

            font = painter.font()
            font.setPointSize(10)
            painter.setFont(font)
            text = index.data(Qt.ItemDataRole.DisplayRole)
            text_rect = option.rect.adjusted(0, option.rect.height() - 20, 0, 0)
            text_rect.setHeight(20)
            painter.fillRect(text_rect, QColor(26, 72, 95, 150))
            painter.setPen(QColor(0, 255, 157))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, text)

        painter.restore()

    def sizeHint(self, option, index) -> QSize:
        return QSize(190, 205)
