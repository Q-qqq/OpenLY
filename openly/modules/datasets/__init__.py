"""数据集模块 —— 数据集管理、图像数据库、筛选和类别管理。

遵循 MVVM 架构：
- ``models/``: ``ImageDatabase`` (纯 SQLite), ``DatasetModel`` (纯数据逻辑)
- ``views/``: 待补充（Qt .ui 迁移后）
- ``viewmodels/``: ``DatasetViewModel`` (Qt 信号桥接)
"""

from openly.modules.datasets.models import (
    ImageDatabase, DatasetModel,
    ThumbnailSignals, ThumbnailLoader, DataLoaderSignal, DataLoader,
    LRUCache, DiskCache, ImageListModel, ImageListDelegate,
)
from openly.modules.datasets.viewmodels import (
    DatasetViewModel, SiftViewModel, ClassesViewModel,
)
from openly.modules.datasets.views import SiftView, ClassesView
from openly.modules.datasets.dataset_service import DatasetService

__all__ = [
    "ImageDatabase", "DatasetModel",
    "ThumbnailSignals", "ThumbnailLoader", "DataLoaderSignal", "DataLoader",
    "LRUCache", "DiskCache", "ImageListModel", "ImageListDelegate",
    "DatasetViewModel", "SiftViewModel", "ClassesViewModel",
    "SiftView", "ClassesView",
    "DatasetService",
]
