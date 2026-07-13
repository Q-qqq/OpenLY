"""YOLO 图像分类训练器。

重写数据路径、验证集检查和标签保存等钩子以适配分类任务。
"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path

import torch

from openly.modules.training.models.yolo.yolo_model import YoloModel


class YoloClassify(YoloModel):
    """YOLO 图像分类训练器。

    分类任务使用目录结构作为数据集输入（非 yaml），
    验证集检查图像文件而非标签文件，预测结果保存为简洁格式。
    """

    def _hook_resolve_data_path(self, data_parent: Path) -> str:
        """分类任务数据路径为数据集目录本身。"""
        return str(data_parent)

    def _hook_resolve_val_path(self, data_path: str) -> Path:
        """分类任务验证集在数据集目录下的 val 子目录。"""
        return Path(data_path) / "val"

    def _hook_validate_val_exists(self, val_path: Path) -> None:
        """分类任务验证集检查图像文件。"""
        image_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
        vals = []
        for ext in image_exts:
            vals.extend(glob_module.glob(str(val_path / "**" / ext), recursive=True))
        assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"

    def _hook_supports_sahi(self) -> bool:
        """分类任务不支持 SAHI 切片。"""
        return False

    def _hook_save_pred_label(
        self,
        label_file: str,
        conf: torch.Tensor | None,
        cls: torch.Tensor | None,
        bboxes=None,
        segments=None,
        keypoints=None,
    ) -> None:
        """分类任务保存简洁的 conf,cls 格式。"""
        if not Path(label_file).parent.exists():
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        with open(label_file, "w") as f:
            f.write(f"{conf},{cls}")
