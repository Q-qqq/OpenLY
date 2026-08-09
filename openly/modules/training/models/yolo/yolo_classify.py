"""YOLO 图像分类训练器。

重写数据路径、验证集检查、标签保存和预测结果提取等钩子以适配分类任务。
"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances

from openly.modules.training.models.yolo.yolo_model import YoloModel


class YoloClassify(YoloModel):
    """YOLO 图像分类训练器。

    分类任务使用目录结构作为数据集输入（非 yaml），
    验证集检查图像文件而非标签文件，预测结果保存为简洁格式。
    """

    def _hook_extract_prediction(self, result) -> AnnotationInstances:
        """从预测结果中提取分类数据。"""
        prob = result.probs.top1 if result.probs is not None else None
        if prob is None:
            raise SyntaxError("预测结果中无分类数据")

        return AnnotationInstances(
            classify=AnnotationInstances._to_classify(
                cls=int(prob), conf=float(result.probs.top1conf),
            ),
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _hook_resolve_data_path(self, data_parent: Path, split: str = "") -> str:
        """分类任务数据路径为数据集目录本身，不使用 data.yaml。"""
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

    def _hook_restore_data_path(self) -> None:
        """分类任务不使用 data.yaml，无需恢复 val 路径。"""
        pass

    def _hook_supports_sahi(self) -> bool:
        """分类任务不支持 SAHI 切片。"""
        return False

    def _hook_save_pred_label(
        self,
        anno: AnnotationInstances,
    ) -> None:
        """分类任务保存简洁的 conf,cls 格式。"""
        try:
            label_file = self._pred_path_for(anno.im_file)
            if not Path(label_file).parent.exists():
                Path(label_file).parent.mkdir(parents=True, exist_ok=True)
            if anno.classify is not None:
                with open(label_file, "w") as f:
                    f.write(f"{anno.classify.conf},{anno.classify.cls}")
        except Exception as e:
            LOGGER.error(f"保存分类预测标签失败 file={anno.im_file}: {e}")
