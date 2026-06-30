"""数据集模块 —— 数据集管理、图像数据库、筛选和类别管理。

遵循 MVVM 架构：
- ``contracts/``: ``ImageInfo`` (图像元数据实体)
- ``models/``: ``ImageDatabase`` (纯 SQLite), ``DatasetModel`` (纯数据逻辑)
- ``views/``: ``DatasetView`` (Designer-backed, 缩略图 + 筛选面板)
- ``viewmodels/``: ``DatasetViewModel`` (Qt 信号桥接 + 筛选逻辑)
"""

from openly.modules.datasets.contracts import ImageInfo
from openly.modules.datasets.models import (
    ImageDatabase, DatasetModel,
    LRUCache, ImageListModel, ImageListDelegate,
)
from openly.modules.datasets.viewmodels import DatasetViewModel
from openly.modules.datasets.views import DatasetView
from openly.modules.datasets.dataset_service import DatasetService

__all__ = [
    "ImageInfo",
    "ImageDatabase", "DatasetModel",
    "LRUCache", "ImageListModel", "ImageListDelegate",
    "DatasetViewModel",
    "DatasetView",
    "DatasetService",
]
