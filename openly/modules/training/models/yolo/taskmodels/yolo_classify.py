"""YOLO 图像分类训练器。

重写数据路径、验证集检查、预测缓存和结果提取等钩子以适配分类任务。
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
    验证集检查图像文件而非标签文件，预测结果缓存为 conf,cls 格式。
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
        entry = self.pred_labels.setdefault(im_name, {})
        entry["pred_cls"] = f"{int(result.probs.top1)},"
        entry.setdefault("task", getattr(self, "_predict_task", "classify"))
        entry.setdefault("yolo_lines", None)
        entry.setdefault("classify", None)

    def _hook_resolve_data_path(
        self, data_parent: Path, split: str, param_group: str,
    ) -> tuple[str, str]:
        """分类任务数据路径为数据集目录本身，不使用 data.yaml。

        训练中 ``split=train``（或 val 为空回退）时，真正把验证路径指到
        ``train/`` 由基类 ``_cb_pretrain_routine_start`` 完成。
        独立验证（``param_group=val``）时所选 split 为空则禁止操作。

        Args:
            data_parent: 数据集根目录。
            split: 用户选择的分割方式（"train" / "val"）。
            param_group: 当前操作分组（"train" / "val"）。

        Returns:
            (data_path, effective_split): 数据集目录和实际生效的 split。
        """
        # 假 yaml 路径：父目录即 data_parent，复用基类空集检查逻辑
        yaml_path = data_parent / "dataset.yaml"
        effective_split = self._hook_ensure_split_nonempty(
            yaml_path, split, param_group,
        )
        return str(data_parent), effective_split

    def _hook_resolve_val_path(self, data_path: str) -> Path:
        """分类任务验证集在数据集目录下的 val 子目录。

        ``data_path`` 可能是数据集根目录，也可能是假 yaml 路径
        （``dataset.yaml``，由 ``_hook_ensure_split_nonempty`` 传入）。
        """
        path = Path(data_path)
        return path.parent / "val" if path.suffix in (".yaml", ".yml") else path / "val"

    def _hook_validate_val_exists(self, val_path: Path) -> None:
        """分类任务验证集检查图像文件。"""
        image_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.webp")
        vals = []
        for ext in image_exts:
            vals.extend(glob_module.glob(str(val_path / "**" / ext), recursive=True))
        assert vals, "所选验证集为空，请至少添加一个验证集样本"

    def _hook_supports_sahi(self) -> bool:
        """分类任务不支持 SAHI 切片。"""
        return False

    def _hook_cache_pred_label(
        self,
        anno: AnnotationInstances,
    ) -> None:
        """分类任务：将 conf,cls 写入内存 ``pred_labels``（由 Dataset 落库）。"""
        try:
            filename = Path(anno.im_file).name
            entry = self.pred_labels.setdefault(filename, {})
            entry["task"] = getattr(self, "_predict_task", "classify") or "classify"
            entry["yolo_lines"] = None
            if anno.classify is not None:
                entry["classify"] = f"{anno.classify.conf},{anno.classify.cls}"
                entry["pred_cls"] = f"{int(anno.classify.cls)},"
            else:
                entry.setdefault("classify", None)
                entry.setdefault("pred_cls", "")
        except Exception:
            LOGGER.exception(f"缓存分类预测标签失败 file={anno.im_file}")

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
