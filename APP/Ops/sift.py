import copy
import shutil
import time
import datetime
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import numpy as np
from multiprocessing.pool import ThreadPool
from itertools import repeat

from APP.Label.labels import SegmentTransformerLabel
from ultralytics_old.utils import PROGRESS_BAR, threaded, LOGGER




from APP  import PROJ_SETTINGS,EXPERIMENT_SETTINGS
from APP.Data import format_im_files, getNoLabelPath,  verify_image
from APP.Utils import get_widget, debounce, getExperimentPath, readLabelFile, get_path_to_project
from APP.Utils.logger import APPLogger
from APP.Data.data_db import ImageDataDB
from APP.Data.datasets import Dataset
from APP.Data.utils import split_label_txt
from APP.Make.siftdateM import SiftDate


class ThumbnailSignals(QObject):
    result = Signal(QPixmap)

class ThumbnailLoader(QRunnable):
    """
    初始化SIFT类实例
    
    参数:
        thumbnail_path (str): 缩略图文件路径，用于加载和显示缩略图
        
    属性:
        thumbnail_path (str): 存储传入的缩略图路径
        thumbnail_error (str): 默认错误缩略图路径，当主缩略图加载失败时使用
        signals (ThumbnailSignals): 缩略图相关信号对象，用于事件通信
    """
    def __init__(self, thumbnail_path):
        super().__init__()
        # 添加路径有效性检查
        if not thumbnail_path or not isinstance(thumbnail_path, str):
            self.thumbnail_path = ""
        else:
            self.thumbnail_path = thumbnail_path
        self.thumbnail_error = ".\\APP\\resources\\images\\error.png"
        self.signals = ThumbnailSignals()
        
    def run(self):
        """
        执行缩略图加载任务
        
        主要功能：
        1. 从指定路径加载缩略图并转换为QPixmap格式
        2. 通过信号发送处理结果
        3. 处理加载失败情况，返回错误替代图片
        
        异常处理：
        - 捕获所有异常并记录错误日志
        - 发生错误时返回预设的错误图片
        
        注意：
        - self.thumbnail_path 为要加载的缩略图路径
        - self.thumbnail_error 为错误时显示的替代图片路径
        - self.signals.result 为用于发送结果的信号
        """
        try:
            # 添加路径有效性检查
            if not self.thumbnail_path or not Path(self.thumbnail_path).exists():
                raise FileNotFoundError(f"Invalid thumbnail path: {self.thumbnail_path}")
                
            # 加载并转换缩略图
            img = QImage(self.thumbnail_path)
            if img.isNull():
                raise ValueError("Failed to load image")
                
            pixmap = QPixmap.fromImage(img)
            if pixmap.isNull():
                raise ValueError("Failed to convert to pixmap")
                
            self.signals.result.emit(pixmap)
        except Exception as e:
            # 处理加载失败情况
            LOGGER.error(f"加载缩略图{self.thumbnail_path}错误：{e}")
            try:
                error_pix = QPixmap(self.thumbnail_error)
                if error_pix.isNull():
                    error_pix = QPixmap(100, 100)
                    error_pix.fill(Qt.GlobalColor.red)
                self.signals.result.emit(error_pix)
            except Exception as e:
                LOGGER.error(f"加载错误图片失败: {e}")


class DataLoderSignal(QObject):
    finished = Signal(int, list)

class DataLoader(QRunnable):
    def __init__(self, image_data_db: ImageDataDB, offset, limit, conditions):
        super().__init__()
        self.image_data_db = image_data_db
        self.offset = offset
        self.limit = limit
        self.conditions = conditions
        self.signals = DataLoderSignal()
    
    def run(self):
        try:
            data = self.image_data_db.queryImages(self.conditions, self.offset, self.limit)
            self.signals.finished.emit(self.offset, data)
        except Exception as e:
            LOGGER.error(f"数据库数据加载失败：{e}")
            self.signals.finished.emit([])

class LRUCache:
    """
    基于OrderedDict实现的LRU缓存
    功能说明:
    - 使用OrderedDict实现最近最少使用(LRU)缓存机制
    - 当缓存达到MAX_CACHE_SIZE时自动移除最久未使用的项目
    
    注意事项:
    - 默认MAX_CACHE_SIZE=500防止内存过度占用
    - 使用get方法避免键不存在时报错
    """
    def __init__(self, max_size=500):
        self.cache = OrderedDict()
        self.max_size = max_size

    def get(self, key):
        """
        获取缓存项，如果存在则将其标记为最新使用
        """
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        return None

    def put(self, key, value):
        """
        添加缓存项，如果缓存已满则移除最旧项
        """
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)
        self.cache[key] = value

    def clear(self):
        """
        清空缓存
        """
        self.cache.clear()

class DiskCache:
    """
    磁盘缓存管理器
    功能说明:
    - 管理缩略图磁盘缓存
    - 缓存文件存储在指定目录下，使用MD5哈希文件名
    - 使用PNG格式保存图像
    
    注意事项:
    - 确保缓存目录存在
    - 处理文件操作异常
    """
    def __init__(self, cache_dir=".\\APP\\resources\\cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, original_path):
        """
        获取原始路径对应的缓存文件路径
        """
        file_hash = hashlib.md5(original_path.encode()).hexdigest()
        return self.cache_dir / f"{file_hash}.cache"

    def get(self, original_path):
        """
        从磁盘缓存获取图像
        """
        cache_file = self.get_cache_path(original_path)
        if cache_file.exists():
            try:
                pixmap = QPixmap(str(cache_file))
                if not pixmap.isNull():
                    return pixmap
            except Exception as e:
                LOGGER.warning(f"加载磁盘缓存失败: {e}")
                cache_file.unlink()
        return None

    def put(self, original_path, pixmap):
        """
        保存图像到磁盘缓存
        """
        if pixmap.isNull():
            return False
        
        cache_file = self.get_cache_path(original_path)
        try:
            return pixmap.save(str(cache_file), "PNG")
        except Exception as e:
            LOGGER.warning(f"保存磁盘缓存失败: {e}")
            return False

    def clear(self):
        """
        清空磁盘缓存
        """
        try:
            for file in self.cache_dir.glob("*.cache"):
                file.unlink()
            LOGGER.info("磁盘缓存已清除")
            return True
        except Exception as e:
            LOGGER.error(f"清除磁盘缓存失败: {e}")
            return False

class ImageListModel(QAbstractListModel):
    """
    Sift模型类的初始化函数
    
    Args:
        dataset (Dataset): 数据集对象，用于提供图像数据和信号连接
        parent (QObject, optional): 父对象，用于Qt对象树管理，默认为None
    """
    Update_Imglabel_Signal = Signal(dict)
    Reselect_Image_Signal = Signal()
    Update_Totalcount_Signal = Signal(int)

    def __init__(self, dataset:Dataset, parent=None):
        super().__init__(parent)
        # 图像相关数据容器
        self.images = []
        self.new_images = []
        self.total_count = 0
        
        # 缩略图缓存系统，采用LRU算法维护500个路径-缩略图缓存
        self.thumbnails_cache = LRUCache(500)
        # 新增：记录正在加载的缩略图路径，防止重复加载和信号冲突
        self.loading_thumbnails = set()
        
        # 数据加载配置
        self.load_count = 100  # 单次加载数量
        self.filter_conditions = ""  # 当前过滤条件
        
        # 数据加载状态跟踪
        self.loaded_ranges = []  # 已加载的数据范围列表，每个元素为[start, end]
        self.pending_requests = set()  # 正在请求的数据块集合，记录star_row
        
        # 模型状态标志
        self.is_initialized = False
        
        # 资源配置
        self.thumbnail_holder = QPixmap(".\\APP\\resources\\images\\holder.png")
        self.thumbnail_error = QPixmap(".\\APP\\resources\\images\\error.png")
        
        # 数据集连接
        self.dataset = dataset
        self.dataset.Add_Images_Signal.connect(self.add_images)
        self.dataset.Update_Images_Signal.connect(self.update_images)  # 连接数据集更新信号
        self.dataset.Delete_Images_Signal.connect(self.delete_images)  # 连接数据集删除信号
        

    def load_total_count(self):
        """
        获取数据库中图像的总数量
        """
        self.total_count = self.dataset.image_data_db.queryCount(self.filter_conditions)
        self.Update_Totalcount_Signal.emit(self.total_count)

    def rowCount(self, parent=QModelIndex()):
        """返回行数（即总项目数）"""
        return self.total_count
    

    
    def refresh_data(self, start_column=0):
        self.load_total_count()

        self.beginResetModel()
        self.images = []
        self.loaded_ranges = []
        self.pending_requests = set()
        self.endResetModel()
        
        self.is_initialized = True

        self.load_more_data(start_column)
        # 延时100毫秒后发送信号，使用QMetaObject.invokeMethod解决线程问题
        QMetaObject.invokeMethod(self, "emit_reselect_signal", Qt.QueuedConnection)
    
    @Slot()
    def emit_reselect_signal(self):
        QTimer.singleShot(100,lambda: self.Reselect_Image_Signal.emit())

    def data(self, index: QModelIndex | QPersistentModelIndex, role=Qt.ItemDataRole.DisplayRole):
        """
        获取模型索引对应的数据
        
        参数:
            index: QModelIndex或QPersistentModelIndex对象，表示要获取数据的模型索引
            role: Qt.ItemDataRole枚举值，指定要获取的数据类型(如显示文本、图标等)，默认为DisplayRole
        
        返回值:
            根据不同的role返回对应的数据:
            - DisplayRole: 显示文本
            - DecorationRole: 图标/缩略图
            - UserRole: 完整数据(字典形式)
            - ToolTipRole: 工具提示文本
            - 其他情况返回None
        
        处理逻辑:
            1. 先检查索引是否有效
            2. 如果数据未加载则返回加载状态提示
            3. 数据已加载则根据role返回对应的数据项
        """
        if not index.isValid() or index.row() >= self.total_count:
            return None
        
        row = index.row()

        loaded = self.ensure_data_loaded(row)
        if not loaded:
            # 根据不同的role返回加载状态提示
            if role == Qt.ItemDataRole.DecorationRole:
                return self.thumbnail_holder
            elif role == Qt.ItemDataRole.DisplayRole:
                return "加载中..."
            elif role == Qt.ItemDataRole.ToolTipRole:
                return "数据正在加载中，请稍候..."
            else:
                return None
        
        if row < len(self.images):
            item = self.images[row]
            # 根据不同的role返回对应的数据
            if role == Qt.ItemDataRole.DecorationRole:
                return self.get_thumbnail(get_path_to_project(item['thumbnail_path']))
            elif role == Qt.ItemDataRole.DisplayRole:
                return item["filename"]
            elif role == Qt.ItemDataRole.UserRole:
                # 返回完整的图像信息，包含真实标签和预测标签
                img_info = copy.deepcopy(item)
                
                return img_info
            elif role == Qt.ItemDataRole.ToolTipRole:
                tooltip = f"id: { item["id"]}\n" + \
                            f"时间：{datetime.datetime.fromtimestamp(item["added_date"]).strftime("%Y-%m-%d")}\n" + \
                                f"图像: {item['filename']}\n"+ \
                                    f"数据集：{item["train_val"]}\n" + \
                                        f"种类：{item['categories']}\n" + \
                                            f"尺寸： {item['width']}x{item['height']}\n" + \
                                                f"tags: {item['tags']}"
                return tooltip
            
        return None

    def is_data_loaded(self, row):
        for i, (start, end) in enumerate(self.loaded_ranges):
            if start <= row < end:
                return True
        return False
    
    def is_data_requested(self, row):
        block_start = (row // self.load_count) * self.load_count
        return block_start in self.pending_requests

    def ensure_data_loaded(self, row):
        #确保指定行数据已被加载
        if self.is_data_loaded(row):
            return True

        if self.is_data_requested(row):
            return False

        self.load_more_data(row)
        return False
        


    def load_more_data(self, start_row):
        """加载更多数据
        
        参数:
            start_row (int): 起始列位置，用于计算需要加载的数据块范围
        
        功能:
            1. 根据起始位置计算需要加载的数据块范围
            2. 检查数据是否已加载或正在请求中
            3. 处理空白区域填充
            4. 如未加载则创建数据加载器异步加载数据
        """
        # 如果 start_row 超过总数据量，直接返回
        if start_row >= self.total_count:
            return
        # 计算当前需要加载的数据块范围
        block_start = (start_row // self.load_count) * self.load_count
        block_end = min(block_start + self.load_count, self.total_count)

        # 检查数据是否已加载或正在请求中，避免重复加载
        if self.is_data_loaded(start_row) or block_start in self.pending_requests:
            return
        
        if block_start > len(self.images):
            missing_rows = block_start - len(self.images)
            self.beginInsertRows(QModelIndex(), len(self.images), block_start - 1)
            self.images.extend([None] * missing_rows)
            self.endInsertRows()
        

        # 将当前请求标记为进行中
        self.pending_requests.add(block_start)

        # 创建数据加载器并异步加载数据
        loader = DataLoader(self.dataset.image_data_db, 
                            block_start, 
                            block_end - block_start,
                           self.filter_conditions)
        loader.signals.finished.connect(self.handle_data_loaded)
        QThreadPool.globalInstance().start(loader)

    def handle_data_loaded(self, start_row, new_data):
        """处理数据加载完成"""
        if start_row in self.pending_requests:
            self.pending_requests.remove(start_row)

        if not new_data:
            return

        end_row = start_row + len(new_data)
        insert_start = start_row
        insert_end = end_row - 1

        # 替换占位符数据
        if start_row == len(self.images):
            # 确保插入范围在有效行数范围内
            if insert_start >= 0 and insert_end < self.rowCount():
                self.beginInsertRows(QModelIndex(), insert_start, insert_end)
                self.images.extend(new_data)
                self.endInsertRows()
                self.loaded_ranges.append((start_row, end_row))
            else:
                LOGGER.warning(f"无效的插入范围: {insert_start}-{insert_end}, 总行数: {self.rowCount()}")
        elif start_row < len(self.images) and end_row > len(self.images):
            ind = len(self.images)
            replace_count = ind - start_row
            # 替换现有部分
            self.images[start_row:ind] = new_data[0:replace_count]
            
            # 仅当有新数据需要插入时才执行插入操作
            remaining_data = new_data[replace_count:]
            if remaining_data:
                new_insert_end = ind + len(remaining_data) - 1
                # 确保插入范围在有效行数范围内
                if ind >= 0 and new_insert_end < self.rowCount():
                    self.beginInsertRows(QModelIndex(), ind, new_insert_end)
                    self.images.extend(remaining_data)
                    self.endInsertRows()
                    self.loaded_ranges[-1] = (start_row, end_row)
                else:
                    LOGGER.warning(f"无效的插入范围: {ind}-{new_insert_end}, 总行数: {self.rowCount()}")
            
            # 更新替换部分的数据变化
            if replace_count > 0:
                top_left = self.index(start_row)
                bottom_right = self.index(start_row + replace_count - 1)
                self.dataChanged.emit(top_left, bottom_right)
        elif start_row < len(self.images) and end_row <= len(self.images):
            self.images[start_row : end_row] = new_data
            for i, (start, end) in enumerate(self.loaded_ranges):
                if start == start_row:
                    self.loaded_ranges[i] = (start_row, end_row)
                    break
                elif i < len(self.loaded_ranges)-1:
                    if end <= start_row < self.loaded_ranges[i+1][0]:
                        self.loaded_ranges.insert(i+1, (start_row, end_row))
        else:
            raise IndexError("错误的数据加载")
  
        # 通知视图数据更新
        if insert_start < self.rowCount() and insert_end < self.rowCount():
            top_left = self.index(insert_start)
            bottom_right = self.index(insert_end)
            self.dataChanged.emit(top_left, bottom_right)

        

    def get_thumbnail(self, thumbnail_path):
        """获取缩略图（添加缓存优化，防止重复异步加载和信号冲突）"""
        if not thumbnail_path or not isinstance(thumbnail_path, str):
            return self.thumbnail_holder

        thumbnail = self.thumbnails_cache.get(thumbnail_path)
        if thumbnail and not thumbnail.isNull():
            return thumbnail

        try:
            img = QImage(thumbnail_path)
            if img.isNull():
                raise ValueError("Failed to load image")
                
            pixmap = QPixmap.fromImage(img)
            if pixmap.isNull():
                raise ValueError("Failed to convert to pixmap")
            
            self.thumbnails_cache.put(thumbnail_path, pixmap)
        except:
            LOGGER.error(f"加载缩略图{thumbnail_path}失败")
            return self.thumbnail_error
            
        return pixmap



    def apply_filter(self, conditions):
        """应用过滤条件"""
        self.filter_conditions = conditions
        self.refresh_data()

    def add_images(self, img_infos):
        self.refresh_data()
        
    def update_images(self, old_im_files, new_datas, reselect):
        """更新图像数据"""
        upd_n = 0
        new_im_files = []
        for i, item in enumerate(self.images):   #已显示图像
            image_path = get_path_to_project(item["image_path"])
            if item is not None and image_path in old_im_files:  #已显示图像在新数据内
                old_im_ind = old_im_files.index(image_path)     #被更新图像的索引
                new_im_files.append(new_datas[old_im_ind]["image_path"])
                self.images[i].update(new_datas[old_im_ind])    #更新图像数据
                index = self.index(i)
                self.dataChanged.emit(index, index)
                if Path(new_im_files[-1]).name == self.parent().currentIndex().data(Qt.ItemDataRole.DisplayRole):
                    self.Update_Imglabel_Signal.emit(self.images[i])
                upd_n += 1
            if upd_n == len(old_im_files):
                break
        if reselect:
                self.Reselect_Image_Signal.emit()

    def delete_images(self, image_paths):
        """删除图像"""
        del_n = 0
        del_len = len(image_paths)
        del_train = False
        del_val = False
        PROGRESS_BAR.start("删除样本","start...", [0, del_len], True)
        #删除已加载的
        for i in range(len(self.images) - 1, -1, -1):
            item = self.images[i]
            if item is not None and item["image_path"] in image_paths:
                self.beginRemoveRows(QModelIndex(), i, i)
                del self.images[i]
                self.endRemoveRows()
                
                if item["train_val"] == "train":
                    del_train = True
                elif item["train_val"] == "val":
                    del_val = True
                self.total_count -= 1
                self.dataset._delete_data(item["image_path"])
                image_paths.remove(item["image_path"])

                del_n += 1
                PROGRESS_BAR.setValue(del_n, f"删除{item["image_path"]}")
                if PROGRESS_BAR.isStop() or del_n == del_len:
                    break
        #删除未加载的
        if not PROGRESS_BAR.isStop():
            for i, image_path in enumerate(image_paths):
                del_train = True
                del_val = True
                self.total_count -= 1
                self.dataset._delete_data(image_path)
                del_n += 1
                PROGRESS_BAR.setValue(del_n, f"删除{image_path}")
                if PROGRESS_BAR.isStop() or del_n == del_len:
                    break
        if not self.dataset.use_classify:
            if del_train:
                self.dataset.update_imgs_path_txt("train")
            if del_val:
                self.dataset.update_imgs_path_txt("val")
        PROGRESS_BAR.close()
        self.Update_Totalcount_Signal.emit(self.total_count)
        self.Reselect_Image_Signal.emit()


class ImageListDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.hover_row = -1  # 悬停列
        self.background = QPixmap(".\\APP\\resources\\images\\background.png")

    def paint(self,painter: QPainter, option, index: QModelIndex | QPersistentModelIndex):
        """绘制列表项"""
        # 只渲染可见项
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return
        
        painter.save()
        painter.drawPixmap(option.rect, self.background)

        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(26, 72, 95, 180)) #选中状态
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))  #悬停状态
            self.hover_row = index.row()  # 使用正确的属性名
           

        
        
        
        pixmap = index.data(Qt.ItemDataRole.DecorationRole)
        if pixmap:
            h = pixmap.height()
            w = pixmap.width()
            show_h = option.rect.height() - 25
            show_w = option.rect.width() - 10
            s = min(show_h / h, show_w / w)
            w = int(w*s)
            h = int(h*s)
            img_rect = QRect(
                option.rect.x() + 5 + (show_w - w) // 2,
                option.rect.y() + 5 + (show_h - h) // 2,
                w,
                h
            )
            painter.drawPixmap(img_rect, pixmap)

            #绘制文件名
            font = painter.font()
            font.setPointSize(10)
            painter.setFont(font)
            text = index.data(Qt.ItemDataRole.DisplayRole)
            text_rect = QRect(
                option.rect.x(),
                option.rect.y() + option.rect.height() - 20,
                option.rect.width(),
                20
            )
            painter.fillRect(text_rect, QColor(26, 72, 95, 150))
            painter.setPen(QColor(0, 255, 157))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, text)
        
        painter.restore()
    
    def sizeHint(self, option, index):
        return QSize(190, 205)  # 返回缩略图大小


    

class SiftTool(QObject):
    Update_Classes_Signal = Signal(list)   #更新种类
    Update_Confusion_Signal = Signal(list) #更新混淆矩阵
    Update_Tags_Signal = Signal(list)
    update_image_signal = Signal(dict)  # 更新图像列表


    def __init__(self,
                 parent, 
                 status_bar: QStatusBar,
                 select_id_cbb: QComboBox,
                 select_date_cbb: QComboBox, 
                 select_date_pb: QPushButton,
                 select_dataset_cbb: QComboBox,
                 select_class_cbb: QComboBox,
                 select_confusion_cbb: QComboBox,
                 select_tags_cbb: QComboBox,
                 select_search_le: QLineEdit,
                 select_ops_cbb: QComboBox,
                 select_batch_ops_pb: QPushButton,
                 select_all_pb: QPushButton,
                 select_update_pb: QPushButton,
                 select_reset_pb: QPushButton,
                 sift_images_lv: QListView,
                 dataset: Dataset
                 ):
        """parent: TrainM"""
        super().__init__(parent)
        self.status_bar = status_bar
        self.select_id_cbb = select_id_cbb
        self.select_date_cbb = select_date_cbb
        self.select_date_pb = select_date_pb
        self.select_dataset_cbb = select_dataset_cbb
        self.select_class_cbb = select_class_cbb
        self.select_confusion_cbb = select_confusion_cbb
        self.select_tags_cbb = select_tags_cbb
        self.select_search_le = select_search_le
        self.select_ops_cbb = select_ops_cbb
        self.select_batch_ops_pb = select_batch_ops_pb
        self.select_all_pb = select_all_pb
        self.select_update_pb = select_update_pb
        self.select_reset_pb = select_reset_pb
        self.sift_images_lv = sift_images_lv
        self.dataset = dataset
        self.lv_model = ImageListModel(self.dataset, self.sift_images_lv)
        self.lv_delegate = ImageListDelegate(self.sift_images_lv)
        self.set_ui()
        self.eventConnect()

    def set_ui(self):
        self.sift_images_lv.setViewMode(QListView.ViewMode.IconMode)
        self.sift_images_lv.setFlow(QListView.Flow.LeftToRight)
        self.sift_images_lv.setWrapping(False)
        self.sift_images_lv.setResizeMode(QListView.ResizeMode.Adjust)
        self.sift_images_lv.setSpacing(10)
        self.sift_images_lv.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.sift_images_lv.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.sift_images_lv.setModel(self.lv_model)
        self.sift_images_lv.setItemDelegate(self.lv_delegate)
        self.sift_images_lv.horizontalScrollBar().valueChanged.connect(self.checkScroll)
        
        
        # 添加上下文菜单策略设置
        self.sift_images_lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.sift_images_lv.customContextMenuRequested.connect(self.show_context_menu)
    

    def eventConnect(self):
        self.select_id_cbb.currentTextChanged.connect(self.siftImageSlot)
        self.select_dataset_cbb.currentTextChanged.connect(self.siftImageSlot)
        self.select_dataset_cbb.currentTextChanged.connect(self.updateOpsSlot)
        self.select_class_cbb.currentTextChanged.connect(self.siftImageSlot)
        self.select_tags_cbb.currentTextChanged.connect(self.siftImageSlot)
        self.select_search_le.textChanged.connect(self.siftImageSlot)
        self.select_date_cbb.currentTextChanged.connect(self.siftImageSlot)
        self.select_confusion_cbb.currentTextChanged.connect(self.siftImageSlot)

        self.select_date_pb.clicked.connect(self.getDateSlot)

        self.select_update_pb.clicked.connect(self.siftImageSlot)
        self.select_reset_pb.clicked.connect(self.resetSiftSlot)

        self.select_all_pb.clicked.connect(self.sift_images_lv.selectAll)
        self.select_batch_ops_pb.clicked.connect(self.batchOps)
       

    def init_project(self):
        self.lv_model.refresh_data()
        data = self.dataset.data
        self.Update_Classes_Signal.emit(data["names"])
        self.Update_Tags_Signal.emit(data.get("tags", []))
        self.Update_Confusion_Signal.emit(self.dataset.data["names"])
        
        

    def resetSiftSlot(self):
        """初始化筛选"""
        self.select_id_cbb.setCurrentText("")
        self.select_dataset_cbb.setCurrentText("总样本集")
        self.select_date_cbb.setCurrentText("所有日期")
        self.select_class_cbb.setCurrentText("all")
        self.select_confusion_cbb.setCurrentText("all")
        self.select_tags_cbb.setCurrentText("")
        self.select_search_le.setText("")

    @debounce(500)
    @threaded
    def siftImageSlot(self, change_text=""):
        """筛选图像"""
        id_condition = self._get_id_condition()
        date_condition = self._get_date_condition()
        dataset_condition = self._get_dataset_condition()
        class_condition = self._get_class_condition()
        confusion_condition = self._get_confusion_condition()
        tag_condition = self._get_tag_conditions()
        search_condition = self._get_search_condition()

        conditions = [id_condition, date_condition, dataset_condition, class_condition, confusion_condition, tag_condition, search_condition]
        condition = "WHERE "
        for cond in conditions:
            if cond is None:
                return
            elif cond == "":
                continue
            else:
                condition += cond + " AND "
        self.lv_model.apply_filter(condition.strip(" AND ").rstrip("WHERE "))
    
        

    def updateImgInfoSlot(self, index1: QModelIndex, index2: QModelIndex, roles: list):
        """更新图像列表"""
        for c in range(index1.column(), index2.column() + 1):
            index = self.lv_model.index(0, c)
            if not index.isValid():
                continue
            if c == self.sift_images_lv.currentIndex().column():
                img_info = index.data(Qt.ItemDataRole.UserRole)
                if img_info:
                    self.update_image_signal.emit(img_info)

    def getDateSlot(self):
        ok, date = SiftDate(self.parent()).exec()
        if ok:
            # 检查日期是否已存在于ComboBox中，如果不存在则添加
            if self.select_date_cbb.findText(date) == -1:
                self.select_date_cbb.addItem(date)
            # 设置当前文本
            self.select_date_cbb.setCurrentText(date)
            # 手动触发筛选操作，确保界面更新
            self.siftImageSlot()
            
    def updateOpsSlot(self):
        """更新操作"""
        dataset = self.select_dataset_cbb.currentText()
        if dataset == "训练集":
            items = ["删除", "转验证集", "转未标注集", "设置标签"]
        elif dataset == "验证集":
            items = ["删除", "转训练集", "转未标注集", "设置标签"]
        elif dataset in ("未标注集"):
            items = ["删除", "转训练集", "转验证集", "设置标签"]
        else:
            items = ["删除", "转训练集",  "转验证集","转未标注集", "设置标签"]
        self.select_ops_cbb.clear()
        self.select_ops_cbb.addItems(items)

    def get_selected_images(self):
        indexs = self.sift_images_lv.selectedIndexes()
        if len(indexs) == self.lv_model.rowCount():
            img_infos = self.dataset.image_data_db.queryImages(self.lv_model.filter_conditions, 0, self.lv_model.rowCount())
        else:
            img_infos = [index.data(Qt.ItemDataRole.UserRole) for index in indexs]
        return img_infos

    def batchOps(self):
        ops = self.select_ops_cbb.currentText()
        img_infos = self.get_selected_images()
        
        
        
        cls = ""
        if self.dataset.use_classify and ops in ("训练集", "验证集"):
            cls, ok = QInputDialog.getItem(self.parent(), 
            "选择类别", 
            "请选择要转入的类别：", 
            self.dataset.data["names"], 
            self.select_class_cbb.currentIndex() + 1)
            if not ok:
                return
       
        if ops == "删除":
            im_files = [img_info["image_path"] for img_info in img_infos]
            self.dataset.deleteData(im_files)
        elif ops == "转训练集":
            self.dataset.changeData(img_infos, "train", cls)
        elif ops == "转验证集":
            self.dataset.changeData(img_infos, "val", cls)
        elif ops == "转未标注集":
            self.dataset.changeData(img_infos, "no_label")
        elif ops == "设置标签":
            self.dataset.setTags(img_infos)
        
    
    def scroll_to_image(self, row, position=QListView.ScrollHint.PositionAtCenter):
        if row <= len(self.lv_model.images):
            self.scroll_to_row(row, position)
        else:
            self.scroll_to_unload_image(row, position)
    def scroll_to_row(self, row, position):
        index = self.lv_model.index(row)
        self.sift_images_lv.scrollTo(index, position)

        self.sift_images_lv.selectionModel().select(
            index, 
            QItemSelectionModel.SelectionFlag.ClearAndSelect
        )

    def scroll_to_unload_image(self, row, position):
        self.lv_model.ensure_data_loaded(row)
        self.show_loading_message(f"正在加载图像...")

        self.target_row = row
        self.target_position = position

        self.scroll_timer = QTimer(self)
        self.scroll_timer.timeout.connect(self.check_scroll_target)
        self.scroll_timer.start(100)
        
    def check_scroll_target(self):
        if not hasattr(self, "target_row"):
            self.scroll_timer.stop()
            return
        
        if self.lv_model.is_data_loaded(self.target_row):
            self.scroll_to_row(self.target_row, self.target_position)
            self.hide_loading_message()

            self.scroll_timer.stop()
            del self.target_row
            del self.target_position

    def show_loading_message(self, message):
        """显示加载提示"""
        if not hasattr(self, 'loading_label'):
            # 创建加载提示标签
            self.loading_label = QLabel(message, self)
            self.loading_label.setAlignment(Qt.AlignCenter)
            self.loading_label.setStyleSheet("""
                background-color: #4CAF50;
                color: white;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            """)
            
            # 添加到状态栏或中央布局
            if hasattr(self, 'status_bar'):
                self.status_bar.addWidget(self.loading_label)
        else:
            self.loading_label.setText(message)
            self.loading_label.show()
    
    def hide_loading_message(self):
        """隐藏加载提示"""
        if hasattr(self, 'loading_label'):
            self.loading_label.hide()


    def checkScroll(self):
        if not self.lv_model.is_initialized:
            return

        # 确保当前选中项的数据已加载，解决使用键盘导航时的问题
        current_index = self.sift_images_lv.currentIndex()
        if current_index.isValid():
            # 额外确保当前选中项前后几个项也已加载，提高导航流畅性
            for row in range(max(0, current_index.row() - 5), 
                             min(self.lv_model.rowCount(), current_index.row() + 6)):
                self.lv_model.ensure_data_loaded(row)
    
    def show_context_menu(self, pos):
        dataset = self.select_dataset_cbb.currentText()
        img_infos = self.get_selected_images()
        
        image_paths = [img_info["image_path"] for img_info in img_infos]
        
        main_menu = QMenu(self.parent())
        main_menu.setObjectName("right_menu")

        # 创建菜单项
        delete_a = QAction(text="删除", parent=main_menu, toolTip="删除样本")
        to_val_a = QAction(text="转验证集", parent=main_menu, toolTip="数据转移至验证集")
        to_train_a = QAction(text="转训练集", parent=main_menu, toolTip="数据转移至训练集")
        to_noLabel_a = QAction(text="转未标注", parent=main_menu, toolTip="转未标注")
        set_tag_a = QAction(text="设置标签", parent=main_menu, toolTip="给图像贴上标签：如困难样本、临界样本、OK样本、无效样本等")
        export_image_a = QAction(text="导出原图", parent=main_menu, toolTip="导出所选图像的原图")

        # 连接信号
        delete_a.triggered.connect(lambda: self.dataset.deleteData(image_paths))
        to_val_a.triggered.connect(lambda: self._change_data_with_class(img_infos, "val"))
        to_train_a.triggered.connect(lambda: self._change_data_with_class(img_infos, "train"))
        to_noLabel_a.triggered.connect(lambda: self.dataset.changeData(img_infos, "no_label", ""))
        set_tag_a.triggered.connect(lambda: self.dataset.setTags(img_infos))
        export_image_a.triggered.connect(lambda: self.exportImages(image_paths))

        # 添加菜单项
        main_menu.addAction(delete_a)
        if dataset == "训练集":
            main_menu.addActions([to_val_a, to_noLabel_a, set_tag_a, export_image_a])
        elif dataset == "验证集":
            main_menu.addActions([to_train_a, to_noLabel_a, set_tag_a, export_image_a])
        elif dataset == "未标注集":
            main_menu.addActions([to_train_a, to_val_a, set_tag_a, export_image_a])
        elif dataset == "总样本集":
            main_menu.addActions([to_train_a, to_val_a, to_noLabel_a, set_tag_a, export_image_a])
            
        # 显示菜单（移除冗余的req判断代码）
        main_menu.exec_(self.sift_images_lv.mapToGlobal(pos))
    
    


    def _change_data_with_class(self, img_infos, target):
        """弹出类别选择对话框后执行数据转移（仅限分类任务）
        仅当选中图像包含多个类别或存在未标注图像时才询问类别"""
        if not self.dataset.use_classify:
            self.dataset.changeData(img_infos, target, "")
            return

        # 收集选中图像中的所有类别
        unique_categories = set()
        has_no_label = False
        for info in img_infos:
            c = info.get("categories", "")
            if c:
                # categories 格式如 "cat," 或 "cat,dog,"，拆分后过滤空串
                unique_categories.update(c)
            else:
                has_no_label = True

        if len(unique_categories) == 1 and not has_no_label:
            # 所有图像属于同一个类别，直接使用
            cls = unique_categories.pop()
        elif len(unique_categories) == 0 and not has_no_label:
            # 无类别信息（非分类任务），直接转移
            cls = ""
        else:
            # 多个类别共存或存在未标注图像，弹出对话框询问
            cls, ok = QInputDialog.getItem(
                self.parent(),
                "选择类别",
                "请选择要转入的类别：",
                self.dataset.data["names"],
                self.select_class_cbb.currentIndex() + 1,
            )
            if not ok:
                return

        self.dataset.changeData(img_infos, target, cls)

    # region get conditions
    def _get_id_condition(self):
        id_text = self.select_id_cbb.currentText().strip()
        if not id_text:
            return ""
        if id_text.isnumeric():
            self.select_id_cbb.addItem(id_text)
            return f"id = {int(id_text)}"
        else:
            return ""
            


    def _get_date_condition(self):
        date = self.select_date_cbb.currentText()
        if not date:  # 添加空值检查
            return ""
            
        # 使用datetime(added_date, 'unixepoch')转换Unix时间戳为日期格式
        if date == "所有日期":
            return ""
        elif date == "今日":
            return "date(datetime(added_date, 'unixepoch')) = date('now')"
        elif date == "本周":
            return "strftime('%Y-%W', datetime(added_date, 'unixepoch')) = strftime('%Y-%W', 'now')"
        elif date == "本月":
            return "strftime('%Y-%m', datetime(added_date, 'unixepoch')) = strftime('%Y-%m', 'now')"
        elif date == "今年":
            return "strftime('%Y', datetime(added_date, 'unixepoch')) = strftime('%Y', 'now')"
        else: #指定日期
            try:
                # 添加日期有效性检查
                if not date.strip():
                    return ""
                # 修正：使用转换后的日期进行比较
                return f"date(datetime(added_date, 'unixepoch')) = date('{date}')"
            except Exception:
                LOGGER.warning(f"日期格式错误：{date}")
                return ""

    def _get_dataset_condition(self):
        """获取数据集条件"""
        dataset = self.select_dataset_cbb.currentText()
        if dataset == "总样本集":
            return ""
        elif dataset == "训练集":
            return "train_val='train'"
        elif dataset == "验证集":
            return "train_val='val'"
        elif dataset == "未标注集":
            return "train_val='no_label'"
        else:
            return None

    def _get_class_condition(self):
        cls = self.select_class_cbb.currentText().strip()
        if cls == "all":
            return ""
        elif cls == "ok":
            return "categories='' AND train_val!='no_label'"
        elif cls == "":
            return None
        else:
            #处理多类别
            if "," in cls:
                cls = cls.split(",")
                conditions = [f"categories LIKE '%{c},%'" for c in cls]
                return " OR ".join(conditions)
            else:
                #单个类别
                return f"categories LIKE '%{cls},%'"

    def _get_confusion_condition(self):
        confusion = self.select_confusion_cbb.currentText().strip()
        if confusion == "all":
            return ""
        else:
            return f"confusion_matrix_{EXPERIMENT_SETTINGS["name"]} LIKE '%{confusion},%'"
    
    def _get_tag_conditions(self):
        tag = self.select_tags_cbb.currentText().strip()
        if not tag:
            return ""
        return f"tags LIKE '%{tag}%'"
    
    def _get_search_condition(self):
        search = self.select_search_le.text().strip()
        if not search:
            return ""
        return f"filename Like '%{search}%'"

    #endregion

    def exportImages(self, image_paths):
        """
        导出选中的图像到指定目录
        
        Args:
            im_files (list): 要导出的图像文件路径列表
        """
        if not image_paths:
            QMessageBox.warning(self.parent(), "导出图像", "没有选中任何图像")
            return

        # 选择导出目录
        export_dir = QFileDialog.getExistingDirectory(
            self.parent(), 
            "选择导出目录", 
            str(Path.home())
        )
        
        if not export_dir:
            return  # 用户取消了选择

        export_path = Path(export_dir)
        success_count = 0
        fail_count = 0

        try:
            PROGRESS_BAR.start("导出图像", "开始导出...", [0, len(image_paths)], True)
            
            for i, image_path in enumerate(image_paths):
                if PROGRESS_BAR.isStop():
                    break
                    
                try:
                    im_file = get_path_to_project(image_path)
                    src_path = Path(im_file)
                    dst_path = export_path / src_path.name
                    
                    # 如果文件已存在，添加序号
                    counter = 1
                    original_dst_path = dst_path
                    while dst_path.exists():
                        name_without_ext = original_dst_path.stem
                        ext = original_dst_path.suffix
                        dst_path = export_path / f"{name_without_ext}_{counter}{ext}"
                        counter += 1
                    
                    shutil.copy2(src_path, dst_path)
                    success_count += 1
                    PROGRESS_BAR.setValue(i + 1, f"已导出: {src_path.name}")
                except Exception as e:
                    LOGGER.error(f"导出图像失败 {im_file}: {e}")
                    fail_count += 1
                    PROGRESS_BAR.setValue(i + 1, f"导出失败: {Path(im_file).name}")
            
            PROGRESS_BAR.close()
            QMessageBox.information(
                self.parent(), 
                "导出完成", 
                f"导出完成!\n成功: {success_count} 个文件\n失败: {fail_count} 个文件"
            )
            
        except Exception as e:
            PROGRESS_BAR.close()
            QMessageBox.critical(self.parent(), "导出错误", f"导出过程中发生错误:\n{str(e)}")
