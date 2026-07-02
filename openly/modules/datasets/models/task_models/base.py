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
from typing import TYPE_CHECKING, Any, Callable



if TYPE_CHECKING:
    from openly.modules.datasets.contracts.label_data import LabelData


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
    # 路径解析
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def get_train_path(self) -> Path:
        """训练集图像目录。"""
        ...

    @abstractmethod
    def get_val_path(self) -> Path:
        """验证集图像目录。"""
        ...

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def get_categories(self, label: str | list, classes: list[str]) -> str:
        """从标签中提取类别名称字符串。

        Args:
            label: 图像文件路径（str）或已解析的标签列表。
            classes: 类别名称列表。

        Returns:
            逗号分隔的类别名称字符串。
        """
        ...

    @abstractmethod
    def get_label(
        self,
        im_file: str,
        classes: list[str],
        exp_settings: Any | None = None,
    ) -> tuple[LabelData, LabelData | None]:
        """获取单张图像的完整标签数据（ground truth + 预测标签）。

        这是标注画布加载图像时的主要入口。

        Args:
            im_file: 图像文件路径。
            classes: 类别名称列表。
            exp_settings: 实验设置（用于获取预测标签路径）。

        Returns:
            (true_label, pred_label) 元组，pred_label 无预测时为 None。
        """
        ...

    @abstractmethod
    def save_label(
        self,
        im_file: str,
        label_data: LabelData,
        train_val: str = "no_label",
    ) -> None:
        """保存标注标签到文件。

        Args:
            im_file: 图像文件路径。
            label_data: 标签数据对象。
            train_val: 数据集划分。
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
        emit_cb: Callable[[str, str], None],
    ) -> tuple[list[str] | None, list[str] | None]:
        """解析外部数据集的 train/val 文件列表。

        Args:
            dataset_path: 数据集根路径。
            classes: 当前项目的类别名称列表。
            emit_cb: 回调函数 (event, message)。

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
    def add_data(
        self,
        im_file: str,
        train_val_dir: Path,
        train_val: str,
    ) -> str:
        """将单张图像及其关联文件复制到数据集目录。

        Args:
            im_file: 源图像路径。
            train_val_dir: 训练/验证集根目录。
            train_val: 数据划分（"train" | "val" | "no_label"）。

        Returns:
            新位置的图像路径。
        """
        ...

    @abstractmethod
    def delete_data(
        self,
        im_file: str,
        thumb_path: str,
    ) -> None:
        """删除单张图像及其关联文件（标签、缩略图）。

        Args:
            im_file: 图像绝对路径。
            thumb_path: 缩略图绝对路径。
        """
        ...

    @abstractmethod
    def change_data(
        self,
        img_info: Any,
        old_im_file: str,
        data_path: str,
        train_val: str,
    ) -> Any:
        """移动单张图像及其关联文件到新划分目录。

        Args:
            img_info: ImageInfo 对象。
            old_im_file: 图像当前绝对路径。
            data_path: 目标目录路径。
            train_val: 目标数据划分。

        Returns:
            更新后的 ImageInfo。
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
    def on_delete_class(self, cls: int, im_files: list[str]) -> None:
        """删除类别。

        修改 names，重写受影响的标签文件（YOLO）
        或清理类别目录（Classify）。

        Args:
            cls: 待删除的类别索引。
            im_files: 受影响的图像文件路径列表（YOLO 用于定位标签文件）。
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
    def on_reorder_class(self, cls: int, to: int, im_files: list[str]) -> bool:
        """调整类别排序。

        重排 names，重写受影响的标签文件（YOLO）。

        Args:
            cls: 源类别索引。
            to: 目标类别索引。
            im_files: 受影响的图像文件路径列表。

        Returns:
            True 表示操作成功。
        """
        ...

    @abstractmethod
    def on_insert_class(self, index: int, cls_name: str, im_files: list[str]) -> bool:
        """插入类别。

        在指定位置插入，重写受影响的标签文件（YOLO）。

        Args:
            index: 插入位置索引。
            cls_name: 新类别名称。
            im_files: 受影响的图像文件路径列表。

        Returns:
            True 表示操作成功。
        """
        ...



