"""任务模型的抽象基类。

定义 ``DatasetModel`` 委托给任务模型的所有接口。

``BaseTaskModel`` 是纯抽象接口，定义所有任务模型必须实现的契约。
``YoloTaskModel`` 继承 ``BaseTaskModel``，提供 YOLO 系列及 Classify 共用的：
- data.yaml 路径解析与持久化
- 类别名称/数量的访问器
- 数据集根路径默认值

**不持有数据库引用** —— 数据库操作由 ``DatasetModel`` 协调。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING



if TYPE_CHECKING:
    from openly.share.datamodel.AnnotationInstances import AnnotationInstances
    from openly.modules.datasets.contracts.ImageInfo import ImageInfo


class BaseTaskModel(ABC):
    """任务模型的抽象基类。

    每个子类代表一种数据集任务类型（detect / segment / keypoints / obb / classify），
    封装该任务在路径布局、标签格式、类别操作、数据集验证等方面的差异。

    纯抽象接口 —— 所有方法由子类实现。
    """

    task: str = ""  # 任务标识字符串，子类覆写

    def __init__(self, project_path: str) -> None:
        """初始化任务模型。

        Args:
            project_path: 项目根路径。
        """
        self.project_path: str = project_path

    # ═══════════════════════════════════════════════════════
    # 类别元数据
    # ═══════════════════════════════════════════════════════

    @property
    @abstractmethod
    def class_names(self) -> list[str]:
        """类别名称列表。"""
        ...

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def get_train_dir(self) -> Path:
        """训练集图像目录。"""
        ...

    @abstractmethod
    def get_val_dir(self) -> Path:
        """验证集图像目录。"""
        ...
    
    @abstractmethod
    def get_image_full_path(self, imageName, train_val: str, category: str) -> Path:
        """获取图像文件的完整路径。

        Args:
            imageName: 图像文件名。
            train_val: 数据划分（"train" | "val" | "not_train"）。
            category: 类别名称。

        Returns:
            图像文件完整路径。
        """
        ...
    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def get_classes(self, img_info: ImageInfo) -> str:
        """从标签中提取类别索引字符串。

        Args:
            img_info: 图像信息对象。

        Returns:
            逗号分隔的类别索引字符串（末尾带逗号）。
        """
        ...

    def get_classes_from_label(self, label_file: str | Path) -> str:
        """直接从标签文件解析类别索引（供批量流程复用已知路径）。

        默认返回空串——分类任务没有标签文件，其类别由 ``get_classes``
        基于 ``img_info.classes`` 推出。YOLO 系任务覆写此方法。

        Args:
            label_file: 标签文件路径。

        Returns:
            逗号分隔的类别索引（末尾带逗号）；无可用信息时返回空串。
        """
        return ""

    @abstractmethod
    def get_true_label(self, img_info: ImageInfo) -> AnnotationInstances:
        """获取单张图像的真实标签数据。

        Args:
            img_info: 图像信息对象。

        Returns:
            真实标签数据（AnnotationInstances）。
        """
        ...

    @abstractmethod
    def get_pred_label(self, img_info: ImageInfo, pred_label_dir: str) -> AnnotationInstances | None:
        """获取单张图像的预测标签数据。

        Args:
            img_info: 图像信息对象。
            pred_label_dir: 预测标签文件所在目录。

        Returns:
            预测标签数据，无预测文件时返回 None。
        """
        ...

    def get_pred_label_from_record(
        self,
        img_info: ImageInfo,
        record: dict,
    ) -> AnnotationInstances | None:
        """从实验预测库记录解析预测标签。

        默认返回 None；YOLO / 分类任务模型覆写。

        Args:
            img_info: 图像信息对象。
            record: ``ExperimentPredDatabase.get_prediction`` 返回的字典。

        Returns:
            预测标签；无几何数据时返回 None。
        """
        return None

    @abstractmethod
    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存标注标签到文件。

        Args:
            img_info: 图像元数据。
            instances: 标注实例数据（AnnotationInstances）。
        """
        ...

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def parse_external_dataset(
        self,
        dataset_path: str,
        classes: list[str],
    ) -> tuple[list[str] | None, list[str] | None]:
        """解析外部数据集的 train/val 文件列表。

        Args:
            dataset_path: 数据集根路径。
            classes: 当前项目的类别名称列表。

        Returns:
            (train_files, val_files) 元组，失败时返回 (None, None)。
        """
        ...

    @abstractmethod
    def get_confusion_classes(self, classes: list[str]) -> list[str]:
        """获取混淆矩阵的类别名列表。

        YOLO 系列追加 "null" 背景类，分类任务不追加。

        Args:
            classes: 当前类别名称列表。

        Returns:
            混淆矩阵使用的类别名列表。
        """
        ...

    # ═══════════════════════════════════════════════════════
    # 数据增删改（文件级 I/O）
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def add_image(
        self,
        im_file: str,
        train_val: str,
        category: str = "",
        target_dir: Path | None = None,
    ) -> str:
        """将单张图像复制到数据集目录。

        处理 train / val / not_train。

        Args:
            im_file: 源图像文件路径。
            train_val: 数据划分（"train" | "val" | "not_train"）。
            category: 类别名称（分类任务必须指定）。
            target_dir: 已解析的目标目录（批量调用时复用，可省掉每张的目录解析）。

        Returns:
            新位置的图像路径。
        """
        ...

    def resolve_add_dir(self, train_val: str, category: str = "") -> Path:
        """解析并创建 ``add_image`` 的目标目录。

        批量添加时先调一次，再把结果作为 ``target_dir`` 传给每张
        ``add_image``，避免逐张重复的 mkdir 与路径探测。

        Args:
            train_val: 数据划分。
            category: 类别名称（分类任务使用）。

        Returns:
            目标目录。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须实现 resolve_add_dir()",
        )

    @abstractmethod
    def delete_image(self, image_info: ImageInfo) -> None:
        """删除单张图像及其关联标签文件。

        缩略图由 ``DatasetModel`` 层负责删除。

        Args:
            image_info: 图像信息。
        """
        ...

    @abstractmethod
    def change_image(
        self,
        image_info: ImageInfo,
        train_val: str,
    ) -> str:
        """移动单张图像及其关联文件到新划分目录。

        仅处理 train / val 之间的移动。目标目录由子类根据 ``train_val``
        自行确定。

        Args:
            image_info: 图像信息。
            train_val: 目标数据划分（"train" | "val"）。

        Returns:
            新位置的图像路径。
        """
        ...

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（操作标签文件与目录，不访问数据库）
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def on_add_class(self, cls_name: str) -> None:
        """添加类别。修改 names 并持久化。

        Args:
            cls_name: 新类别名称。
        """
        ...

    @abstractmethod
    def on_delete_class(self, cls: int, img_infos: list[ImageInfo]) -> None:
        """删除类别。

        修改 names，重写受影响的标签文件（YOLO）
        或清理类别目录（Classify）。

        Args:
            cls: 待删除的类别索引。
            img_infos: 所有 train/val 图像元数据列表（用于定位标签文件）。
        """
        ...

    @abstractmethod
    def on_rename_class(self, cls: int, new_name: str) -> None:
        """重命名类别。修改 names 并持久化。

        Args:
            cls: 类别索引。
            new_name: 新类别名称。
        """
        ...

    @abstractmethod
    def on_reorder_class(self, cls: int, to: int, img_infos: list[ImageInfo]) -> bool:
        """调整类别排序。

        重排 names，重写受影响的标签文件（YOLO）。

        Args:
            cls: 源类别索引。
            to: 目标类别索引。
            img_infos: 所有 train/val 图像元数据列表。

        Returns:
            True 表示操作成功。
        """
        ...

    @abstractmethod
    def on_insert_class(self, index: int, cls_name: str, img_infos: list[ImageInfo]) -> bool:
        """插入类别。

        在指定位置插入，重写受影响的标签文件（YOLO）。

        Args:
            index: 插入位置索引。
            cls_name: 新类别名称。
            img_infos: 所有 train/val 图像元数据列表。

        Returns:
            True 表示操作成功。
        """
        ...



