"""图像元数据实体 —— ImageInfo。

替代原始 dict，提供类型安全的属性访问。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances


@dataclass
class ImageInfo:
    """单张图像的元数据。

    对应 IMAGES 表的行数据。通过 ``_extra`` 保留动态列
    （如 confusion_matrix_*）。

    Usage::

        info = ImageInfo.from_dict(db_row)
        print(info.filename, info.width, info.height)

        # 向后兼容 dict 访问
        print(info["filename"])
        print(info.get("tags", ""))
        d = info.to_dict()
    """

    id: int = 0
    filename: str = ""
    last_modified: float = 0.0
    width: int = 0
    height: int = 0
    categories: str = ""
    train_val: str = "not_train"
    tags: str = ""
    added_date: float = 0.0
    tp: int = 0  # 预测正确数（True Positive）
    fp: int = 0  # 预测错误数（False Positive）
    fn: int = 0  # 未预测到数（False Negative）
    pred_cls: str = ""  # 预测类别 ID 列表（逗号分隔）

    # 原图全路径（不参与数据库序列化，由 DatasetModel 查询后填充）
    full_path: str = field(default="", repr=False)

    # 真实标注数据（由 DatasetViewModel.enrich_image_infos 批量加载，不参与 DB 序列化）
    annotations: AnnotationInstances | None = field(default=None, repr=False)

    # 预测标注数据（仅在实验激活时加载，不参与 DB 序列化）
    pred_annotations: AnnotationInstances | None = field(default=None, repr=False)

    # 动态列（confusion_matrix_* 等，不在预定义字段中）
    _extra: dict = field(default_factory=dict, repr=False)

    # ── 工厂方法 ──

    @classmethod
    def from_dict(cls, data: dict | ImageInfo) -> ImageInfo:
        """从数据库查询结果 dict（或已有 ImageInfo）创建实例。

        Args:
            data: 数据库行 dict 或 ImageInfo 实例。

        Returns:
            ImageInfo 实例。
        """
        if isinstance(data, ImageInfo):
            return data
        known = {f.name for f in fields(cls) if f.name not in ('_extra', 'annotations', 'pred_annotations')}
        base = {k: data[k] for k in known if k in data}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(**base, _extra=extra)

    def to_dict(self) -> dict:
        """转换为 dict（兼容需要 dict 的旧接口）。"""
        result = {}
        for f in fields(self):
            if f.name in ('_extra', 'id', 'full_path', 'annotations', 'pred_annotations'):
                continue
            result[f.name] = getattr(self, f.name)
        result.update(self._extra)
        return result

    # ── 向后兼容 dict 访问 ──

    def __getitem__(self, key: str):
        """向后兼容 ``info["key"]`` 访问。"""
        if key in self._extra:
            return self._extra[key]
        return getattr(self, key)

    def get(self, key: str, default=None):
        """向后兼容 ``info.get("key", default)``。"""
        try:
            return self[key]
        except (KeyError, AttributeError):
            return default

    def update(self, data: ImageInfo) -> None:
        """从另一个 ImageInfo 复制所有字段值。

        Args:
            data: 源 ImageInfo 实例。
        """
        known = {f.name for f in fields(self) if f.name not in ('_extra',)}
        for name in known:
            setattr(self, name, getattr(data, name))
        self._extra = dict(data._extra)
        self.annotations = data.annotations
        self.pred_annotations = data.pred_annotations
