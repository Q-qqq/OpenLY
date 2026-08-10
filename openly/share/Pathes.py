"""项目与实验路径统一管理。

所有模块通过 ``PATHES`` 单例获取路径，避免硬编码路径拼接。
"""

from __future__ import annotations

from pathlib import Path


class Pathes:
    """项目与实验路径的集中管理。

    通过 ``set_project_dir()`` 和 ``set_experiment_dir()`` 配置后，
    各模块通过 getter 方法获取统一路径。

    Usage::

        from openly.share.Pathes import PATHES

        PATHES.set_project_dir("/path/to/project")
        db_path = PATHES.get_database_path()  # /path/to/project/data/data.db
    """

    project_dir: Path = Path("")
    experiment_dir: Path = Path("")

    # ═══════════════════════════════════════════════════════
    # 路径配置
    # ═══════════════════════════════════════════════════════

    def set_project_dir(self, proj_dir: str) -> None:
        """设置项目根路径。

        Args:
            proj_dir: 项目根目录路径。
        """
        self.project_dir = Path(proj_dir)

    def set_experiment_dir(self, exp_dir: str) -> None:
        """设置实验目录路径。

        支持两种调用方式：
        - 传入完整路径：``PATHES.set_experiment_dir("/path/to/exp")``
        - 传入实验名：``PATHES.set_experiment_dir("exp_name")``
          此时会自动拼接为 ``<project_dir>/experiments/<exp_name>``。

        Args:
            exp_dir: 实验目录完整路径或实验名称。
        """
        p = Path(exp_dir)
        if p.is_absolute():
            self.experiment_dir = p
        else:
            self.experiment_dir = self.project_dir / "experiments" / exp_dir

    # ═══════════════════════════════════════════════════════
    # 项目数据目录路径
    # ═══════════════════════════════════════════════════════

    def get_data_dir(self) -> Path:
        """数据根目录：``<project>/data/``。"""
        return self.project_dir / "data"

    def get_dataset_dir(self) -> Path:
        """数据集根目录：``<project>/data/dataset/``。"""
        return self.project_dir / "data" / "dataset"

    def get_database_path(self) -> Path:
        """数据库文件路径：``<project>/data/data.db``。"""
        return self.project_dir / "data" / "data.db"

    def get_thumbnails_dir(self) -> Path:
        """缩略图目录：``<project>/data/thumbnails/``。"""
        return self.project_dir / "data" / "thumbnails"

    # ═══════════════════════════════════════════════════════
    # 数据集子目录路径
    # ═══════════════════════════════════════════════════════

    def get_train_images_dir(self) -> Path:
        """训练集图像目录：``<project>/data/dataset/images/train/``。"""
        return self.project_dir / "data" / "dataset" / "images" / "train"

    def get_val_images_dir(self) -> Path:
        """验证集图像目录：``<project>/data/dataset/images/val/``。"""
        return self.project_dir / "data" / "dataset" / "images" / "val"

    def get_data_yaml_path(self) -> Path:
        """YOLO 数据集配置文件：``<project>/data/dataset/data.yaml``。"""
        return self.project_dir / "data" / "dataset" / "data.yaml"

    def get_dataset_yaml_path(self) -> Path:
        """分类数据集配置文件：``<project>/data/dataset/dataset.yaml``。"""
        return self.project_dir / "data" / "dataset" / "dataset.yaml"

    # ═══════════════════════════════════════════════════════
    # 实验路径
    # ═══════════════════════════════════════════════════════

    def get_experiments_root(self) -> Path:
        """实验根目录：``<project>/experiments/``。"""
        return self.project_dir / "experiments"

    def get_experiment_dir(self, name: str) -> Path:
        """指定实验目录：``<project>/experiments/<name>/``。

        Args:
            name: 实验名称。
        """
        return self.project_dir / "experiments" / name

    def get_experiment_settings_path(self, name: str) -> Path:
        """实验设置文件路径：``<project>/experiments/<name>/SETTINGS.json``。

        Args:
            name: 实验名称。
        """
        return self.get_experiment_dir(name) / "SETTINGS.json"

    def get_weights_dir(self) -> Path:
        """模型权重目录：``<exp>/weights/``。"""
        return self.experiment_dir / "weights"

    def get_cfgs_dir(self) -> Path:
        """训练配置目录：``<exp>/cfgs/``。"""
        return self.experiment_dir / "cfgs"

    def get_params_path(self, param_group: str = "train") -> Path:
        """参数 JSON 文件：``<exp>/cfgs/params_<group>.json``。

        Args:
            param_group: 操作分组（train/val/predict/export）。
        """
        return self.experiment_dir / "cfgs" / f"params_{param_group}.json"

    def get_predict_labels_dir(self) -> Path:
        """预测标签目录：``<exp>/labels/``。"""
        return self.experiment_dir / "pred_labels"

    def get_pred_labels_path(self, im_file: str | Path) -> Path:
        """预测标签文件路径：``<exp>/labels/<stem>.txt``。

        Args:
            im_file: 图像文件路径。

        Returns:
            对应的预测标签 .txt 文件路径。
        """
        return self.get_predict_labels_dir() / f"{Path(im_file).stem}.txt"

    def get_confusion_matrix_imfiles_path(self) -> Path:
        """混淆矩阵图像文件列表路径：``<exp>/metrics/Confusion_Matrix_Imfiles.yaml``。"""
        return self.experiment_dir / "metrics" / "Confusion_Matrix_Imfiles.yaml"

    def get_confusion_matrix_path(self) -> Path:
        """混淆矩阵数值路径：``<exp>/metrics/Confusion_Matrix.json``。"""
        return self.experiment_dir / "metrics" / "Confusion_Matrix.json"

    def get_metrics_path(self) -> Path:
        """训练指标路径：``<exp>/metrics/metrics.csv``。"""
        return self.experiment_dir / "metrics" / "metrics.csv"

    def get_train_loss_path(self) -> Path:
        """训练损失 CSV：``<exp>/metrics/train_loss.csv``。"""
        return self.experiment_dir / "metrics" / "train_loss.csv"

    def get_val_loss_path(self) -> Path:
        """验证损失 CSV：``<exp>/metrics/val_loss.csv``。

        与训练损失格式相同（epoch + loss 分量列），仅训练中验证时写入。
        """
        return self.experiment_dir / "metrics" / "val_loss.csv"

    def get_val_metrics_path(self) -> Path:
        """验证指标 JSON：``<exp>/metrics/val_metrics.json``。

        存储所有 epoch 的 mAP / precision / recall / F1 / rates / confusion。
        """
        return self.experiment_dir / "metrics" / "val_metrics.json"

    def get_loss_path(self) -> Path:
        """损失曲线路径：``<exp>/metrics/loss.csv``。

        .. deprecated::
            使用 ``get_train_loss_path`` 代替。
        """
        return self.experiment_dir / "metrics" / "loss.csv"

    def get_slice_dataset_path(self) -> Path:
        """切片数据集配置路径：``<exp>/datasets/slice/dataset.yaml``。"""
        return self.experiment_dir / "datasets" / "slice" / "dataset.yaml"

    def get_train_cfg_path(self) -> Path:
        """训练配置文件路径：``<exp>/cfgs/train_cfg.yaml``。"""
        return self.experiment_dir / "cfgs" / "train_cfg.yaml"

    def get_models_dir(self) -> Path:
        """模型配置文件目录：``<exp>/cfgs/models/``。"""
        return self.experiment_dir / "cfgs" / "models"


PATHES = Pathes()
