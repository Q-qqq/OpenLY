"""YOLO 图像分类训练器。

重写数据路径、验证集检查、标签保存和预测结果提取等钩子以适配分类任务。
训练、验证和预测通过自定义引擎类使用 LetterBox，保留整张图像。
"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances

from openly.modules.training.models.yolo.model import YoloModel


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

    def _collect_pred_cls(self, img_path: str, result) -> None:
        """分类结果无 boxes，从 probs.top1 收集 pred_cls。"""
        if result.probs is None:
            return
        im_name = Path(img_path).name
        self.pred_labels[im_name] = {
            "pred_cls": f"{int(result.probs.top1)},"
        }

    def _hook_resolve_data_path(
        self, data_parent: Path, split: str, param_group: str,  # noqa: ARG002
    ) -> tuple[str, str]:
        """分类任务数据路径为数据集目录本身，不使用 data.yaml。

        训练中 ``split=train``（或 val 为空回退）时，真正把验证路径指到
        ``train/`` 由基类 ``_cb_pretrain_routine_start`` 完成。

        Args:
            data_parent: 数据集根目录。
            split: 用户选择的分割方式（"train" / "val"）。
            param_group: 当前操作分组（"train" / "val"）。

        Returns:
            (data_path, effective_split): 数据集目录和实际生效的 split。
        """
        effective_split = split
        if split == "val":
            val_path = self._hook_resolve_val_path(str(data_parent))
            try:
                self._hook_validate_val_exists(val_path)
            except AssertionError:
                LOGGER.warning(f"验证集为空 path={val_path}，回退为 train")
                effective_split = "train"
        # 基类按 yaml 父目录下的 train/ 查找图像，分类任务同样适用
        self._hook_validate_train_exists(data_parent / "dataset.yaml")
        return str(data_parent), effective_split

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

    def _hook_engine_overrides(self, mode: str) -> dict[str, type]:
        """分类任务注入 LetterBox 训练器、验证器和预测器。

        Args:
            mode: 当前操作，``train`` / ``val`` / ``predict``。

        Returns:
            传给 ultralytics 对应方法的自定义类。其它 mode 返回空字典。
        """
        from openly.modules.training.models.yolo.classify_letterbox import (
            LetterboxClassifyPredictor,
            LetterboxClassifyTrainer,
            LetterboxClassifyValidator,
        )

        if mode == "train":
            return {"trainer": LetterboxClassifyTrainer}
        if mode == "val":
            return {"validator": LetterboxClassifyValidator}
        if mode == "predict":
            return {"predictor": LetterboxClassifyPredictor}
        return {}
