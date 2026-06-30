"""任务模型的抽象基类。

定义 ``DatasetModel`` 委托给任务模型的所有接口。
YOLO 系列（detect/segment/obb/keypoints）共享默认实现，
``ClassifyTaskModel`` 覆写全部差异点。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np


class BaseTaskModel(ABC):
    """任务模型的抽象基类。

    每个子类代表一种数据集任务类型（detect / segment / keypoints / obb / classify），
    封装该任务在路径布局、标签格式、类别操作、数据集验证等方面的差异。

    YOLO 系列属性为默认值，ClassifyTaskModel 全部覆写。
    """

    task: str = ""  # 任务标识字符串，子类覆写

    # ═══════════════════════════════════════════════════════
    # 识别属性（YOLO 默认值，Classify 覆写）
    # ═══════════════════════════════════════════════════════

    has_label_files: bool = True
    """是否有独立的 .txt 标签文件。YOLO=True, Classify=False。"""

    image_layout_is_flat: bool = True
    """图像是否平铺存放。YOLO=True（train/images/）, Classify=False（train/<class>/）。"""

    data_yaml_name: str = ""
    """数据集配置文件名（相对于 root 的子路径）。

    YOLO 为空字符串（``self.root`` 直接指向 yaml 文件路径），
    Classify 为 ``"dataset.yaml"``（yaml 在 root 目录下）。
    """

    uses_keypoints: bool = False
    """标签解析是否启用关键点维度。仅 KeypointTaskModel 覆写为 True。"""

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def get_train_path(self, data: dict) -> Path:
        """训练集图像目录。

        Args:
            data: data.yaml 解析结果（path、names 等）。

        Returns:
            训练集图像存放目录。
        """
        ...

    @abstractmethod
    def get_val_path(self, data: dict) -> Path:
        """验证集图像目录。

        Args:
            data: data.yaml 解析结果。

        Returns:
            验证集图像存放目录。
        """
        ...

    @abstractmethod
    def resolve_target_dir(
        self, im_file: str, base_data_path: Path, train_val: str,
    ) -> Path:
        """根据任务类型解析图像的目标存放目录。

        分类任务中图像按父目录名（类别名）存入子目录。

        Args:
            im_file: 源图像路径。
            base_data_path: 基准数据目录。
            train_val: 数据划分（"train" | "val" | "no_label"）。

        Returns:
            目标目录 Path。
        """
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
        width: int,
        height: int,
        category: str,
        classes: list[str],
        exp_settings: Any | None,
    ) -> tuple[dict, dict | None]:
        """获取单张图像的完整标签数据（ground truth + 预测标签）。

        这是标注画布加载图像时的主要入口。

        Args:
            im_file: 图像文件路径。
            width: 图像宽度。
            height: 图像高度。
            category: 分类任务的类别名（仅 classify 使用）。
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
        bboxes: np.ndarray | None = None,
        segments: list[np.ndarray] | None = None,
        keypoints: np.ndarray | None = None,
        obbs: list[np.ndarray] | None = None,
        classify: np.ndarray | None = None,
        cls: list | None = None,
        cls_names: list | None = None,
        train_val: str = "no_label",
    ) -> None:
        """保存标注标签到文件。

        Args:
            im_file: 图像文件路径。
            bboxes: bbox 数组（归一化 xywh 格式）。
            segments: 分割多边形列表。
            keypoints: 关键点数组。
            obbs: OBB 角点列表。
            classify: 分类数据 [cls_id, conf]。
            cls: 类别索引列表。
            cls_names: 类别名称列表。
            train_val: 数据集划分。
        """
        ...

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def split_dataset(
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
    # 类别 CRUD
    # ═══════════════════════════════════════════════════════

    @abstractmethod
    def on_add_class(self, data: dict, cls_name: str) -> dict:
        """添加类别后的任务特定操作。

        Args:
            data: 当前 data 字典。
            cls_name: 新类别名称。

        Returns:
            更新后的 data 字典。
        """
        ...

    @abstractmethod
    def on_delete_class(
        self,
        data: dict,
        cls: int,
        db: Any,
        proj_settings: Any,
        save_cb: Callable[[dict], None],
    ) -> dict:
        """删除类别的任务特定操作。

        包括标签文件重写（YOLO）或图像迁移与目录删除（Classify）。

        Args:
            data: 当前 data 字典。
            cls: 待删除的类别索引。
            db: ImageDatabase 实例。
            proj_settings: 项目设置。
            save_cb: data 持久化回调（仅 YOLO 调用）。

        Returns:
            更新后的 data 字典。
        """
        ...

    @abstractmethod
    def on_rename_class(
        self,
        data: dict,
        cls: int,
        new_name: str,
        db: Any,
        proj_settings: Any,
    ) -> dict:
        """重命名类别的任务特定操作。

        Args:
            data: 当前 data 字典。
            cls: 类别索引。
            new_name: 新类别名称。
            db: ImageDatabase 实例。
            proj_settings: 项目设置。

        Returns:
            更新后的 data 字典。
        """
        ...

    @abstractmethod
    def on_reorder_class(
        self,
        data: dict,
        cls: int,
        to: int,
        db: Any,
        proj_settings: Any,
    ) -> dict | None:
        """调整类别排序的任务特定操作。

        不支持重排的任务（Classify）返回 None。

        Args:
            data: 当前 data 字典。
            cls: 源类别索引。
            to: 目标类别索引。
            db: ImageDatabase 实例。
            proj_settings: 项目设置。

        Returns:
            更新后的 data 字典，不支持时返回 None。
        """
        ...

    @abstractmethod
    def on_insert_class(
        self,
        data: dict,
        index: int,
        cls_name: str,
        db: Any,
        proj_settings: Any,
    ) -> dict | None:
        """插入类别的任务特定操作。

        不支持插入的任务（Classify）返回 None。

        Args:
            data: 当前 data 字典。
            index: 插入位置索引。
            cls_name: 新类别名称。
            db: ImageDatabase 实例。
            proj_settings: 项目设置。

        Returns:
            更新后的 data 字典，不支持时返回 None。
        """
        ...
