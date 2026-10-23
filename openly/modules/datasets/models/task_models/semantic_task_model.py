"""语义分割任务模型。

复用实例分割的多边形 .txt 标注格式（``SegmentTaskModel``），
新增两个锁定种类：``background``（索引 0）与 ``ignore``（最后索引），
训练/验证时才由训练模块将 .txt 栅格化为 PNG 掩膜。
"""

from __future__ import annotations

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.task_models.segment_task_model import SegmentTaskModel


class SemanticTaskModel(SegmentTaskModel):
    """语义分割任务模型。

    与实例分割共享标签格式（``cls x1 y1 x2 y2 ...`` 多边形），差异在类别约束：
    - 新建项目默认类别为 ``[background, ignore]``；
    - ``background`` 恒在索引 0（未标注区域 = 背景，训练时有监督）；
    - ``ignore`` 恒在最后索引（标注该类的区域在训练时映射为 255，完全忽略）；
    - 两个锁定种类禁止删除 / 重命名 / 移动，新增种类自动插入 ``ignore`` 之前。
    """

    task: str = "semantic"

    DEFAULT_CLASSES: list[str] = ["background", "ignore"]
    """新建项目时的默认类别。"""

    # ═══════════════════════════════════════════════════════
    # 构造 & 默认类别
    # ═══════════════════════════════════════════════════════

    def __init__(self, project_path: str) -> None:
        super().__init__(project_path)
        self._ensure_default_classes()

    def _ensure_default_classes(self) -> None:
        """新建项目（无类别）时初始化默认种类并持久化。"""
        if not self.class_names:
            self.class_names = list(self.DEFAULT_CLASSES)
            self.save_data()

    def _locked_indices(self) -> set[int]:
        """返回锁定种类索引：``background``=0、``ignore``=最后索引。"""
        n = len(self.class_names)
        return {0, n - 1} if n > 1 else {0}

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（锁定校验）
    # ═══════════════════════════════════════════════════════

    def on_delete_class(self, cls: int, img_infos: list[ImageInfo]) -> None:
        """删除类别：锁定种类禁止删除。"""
        if cls in self._locked_indices():
            raise ValueError(f"默认种类 {self.class_names[cls]} 禁止删除")
        super().on_delete_class(cls, img_infos)

    def on_rename_class(self, cls: int, new_name: str) -> None:
        """重命名类别：锁定种类禁止重命名。"""
        if cls in self._locked_indices():
            raise ValueError(f"默认种类 {self.class_names[cls]} 禁止重命名")
        super().on_rename_class(cls, new_name)

    def on_reorder_class(self, cls: int, to: int, img_infos: list[ImageInfo]) -> bool:
        """调整类别排序：锁定种类不可移动，且不可破坏其固定位置。"""
        if cls in self._locked_indices():
            raise ValueError(f"默认种类 {self.class_names[cls]} 禁止移动")
        n = len(self.class_names)
        if to == 0:
            raise ValueError("不能将种类移动到 background（索引 0）")
        if n > 1 and to == n - 1:
            raise ValueError("不能将种类移动到 ignore（最后索引）")
        return super().on_reorder_class(cls, to, img_infos)

    def on_add_class(self, cls_name: str) -> None:
        """添加类别：插入到 ``ignore`` 之前，保持其恒为最后索引。"""
        names = list(self.class_names)
        names.insert(len(names) - 1, cls_name)
        self.class_names = names
        self.save_data()

    def on_insert_class(self, index: int, cls_name: str, img_infos: list[ImageInfo]) -> bool:
        """插入类别：禁止插入到 ``background`` 之前或 ``ignore`` 之后。"""
        n = len(self.class_names)
        if index == 0 or index > n - 1:
            raise ValueError("不能插入到 background（索引 0）之前或 ignore（最后索引）之后")
        return super().on_insert_class(index, cls_name, img_infos)
