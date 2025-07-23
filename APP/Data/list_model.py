from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from APP.Data.data_db import IMAGE_DATA_DB

from ultralytics.utils import LOGGER


class ThumbnailSignals(QObject):
    result = Signal(QPixmap)

class ThumbnailLoder(QRunnable):
    def __init__(self, thumbnail_path):
        super().__init__()
        self.thumbnail_path = thumbnail_path
        self.thumbnail_error = ".\APP\\resources\\images\\error.png"
        self.signals = ThumbnailSignals()
        
        
    def run(self):
        try:
            img = QImage(self.thumbnail_path)
            pixmap = QPixmap.fromImage(img)
            self.signals.result.emit(pixmap)
        except Exception as e:
            LOGGER.error(f"加载缩略图{self.thumbnail_path}错误：{e}")
            error_pix = QPixmap(self.thumbnail_error)
            self.signals.result.emit(error_pix)

            

class ImageLoder(QRunnable):
    def run(self):
        pass

class ImageListModel(QAbstractListModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.images = []
        self.total_count = 0
        self.thumbnails_cache = {}  #路径-缩略图
        self.load_count = 100
        self.filter_conditions = ""
        self.thumbnail_holder = ".\APP\\resources\\images\\holder.png"
        self.thread_pool = QThreadPool.globalInstance()  #全局线程
        self.load_total_count()

    def load_total_count(self):
        """
        获取数据库中图像的总数量
        """
        self.total_count = IMAGE_DATA_DB.queryCount(self.filter_conditions)
        self.layoutChanged.emit()

    def rowCount(self, parent=QModelIndex()):
        """
            返回列表项的总数
        """
        return self.total_count
    
    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        """获取列表项的数据"""
        if not index.isValid():
            return None
        
        row = index.row()
        if row >= len(self.images):
            self.load_more_data(row)
        
        if row < len(self.images):
            item = self.images[row]
            if role == Qt.ItemDataRole.DecorationRole:
                return self.get_thumbnail(item['thumbnail_path'])
            elif role == Qt.ItemDataRole.UserRole:
                return item
        return None

    def load_more_data(self, start_row):
        """加载更多数据"""
        new_data = IMAGE_DATA_DB.queryImages(self.filter_conditions, start_row, self.load_count)
        self.images.extend(new_data)

        self.dataChanged.emit(
            self.index(start_row),
            self.index(start_row + len(new_data) - 1)
            )
    
    def get_thumbnail(self, thumbnail_path):
        """获取缩略图"""
        if thumbnail_path in self.thumbnails_cache:
            return self.thumbnails_cache[thumbnail_path]
        
        loader = ThumbnailLoder(thumbnail_path)
        loader.signals.result.connect(lambda p, path=thumbnail_path: self.thumbnail_loader(p, path))
        self.thread_pool.start(loader)

        return QPixmap(self.thumbnail_holder)
        
    
    def thumbnail_loader(self, pixmap, path):
        """缩略图加载完成后的处理"""
        self.thumbnails_cache[path] = pixmap
        self.dataChanged.emit(self.index(0), self.index(self.rowCount() - 1))

    def apply_filter(self, conditions):
        """应用过滤条件"""
        self.filter_conditions = conditions
        self.images.clear()
        self.load_total_count()

class ImageListDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.thumbnail_size = QSize(200, 200)  # 缩略图大小

    def paint(self, painter, option, index):
        """绘制列表项"""
        #只渲染可见项
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return
        
        super().paint(painter, option, index)
        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if not pixmap:
            return
        
        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if pixmap:
            scaled_pixmap = pixmap.scaled(self.thumbnail_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            painter.drawPixmap(option.rect, scaled_pixmap)

