"""数据集模块 —— 数据集管理、图像数据库、筛选和类别管理。

遵循 MVVM 架构：
- ``contracts/``: ``ImageInfo`` (图像元数据实体)
- ``models/``: ``ImageDatabase`` (纯 SQLite), ``DatasetModel`` (纯数据逻辑),
  ``LRUCache`` (纯工具类)
- ``views/``: ``DatasetView`` (Designer-backed, 缩略图 + 筛选面板),
  ``ImageListDelegate`` (缩略图缓存 + 绘制)
- ``viewmodels/``: ``DatasetViewModel`` (Qt 信号桥接 + 筛选逻辑),
  ``ImageListModel`` (QAbstractListModel 适配层)
"""

from openly.modules.datasets.contracts import ImageInfo
from openly.modules.datasets.models import (
    ImageDatabase, DatasetModel,
    LRUCache,
)
from openly.modules.datasets.viewmodels import DatasetViewModel, ImageListModel
from openly.modules.datasets.views import DatasetView, ImageListDelegate
from openly.modules.datasets.dataset_service import DatasetService

__all__ = [
    "ImageInfo",
    "ImageDatabase", "DatasetModel",
    "LRUCache", "ImageListModel", "ImageListDelegate",
    "DatasetViewModel",
    "DatasetView",
    "DatasetService",
]
