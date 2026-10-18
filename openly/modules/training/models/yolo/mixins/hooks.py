"""YoloModel 默认钩子 —— 任务子类按需覆盖 ``_hook_*``。"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openly.share import LOGGER
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.datamodel.LYBox import Bboxes
from openly.share.file_io import read_yaml, write_yaml, write_txt
from openly.share.Pathes import PATHES
from openly.modules.training.models.slice_results import SliceResults

if TYPE_CHECKING:
    from openly.modules.training.models.yolo.ultralytics import YOLO, RTDETR


class YoloHooksMixin:
    """默认任务钩子。``YoloClassify`` 等子类覆盖同名方法。"""

    @property
    def _slice_dataset_path(self) -> str:
        """切片数据集 yaml 路径。"""
        return str(PATHES.get_slice_dataset_path())

    def _hook_create_model(self, model_path: str, task: str) -> YOLO | RTDETR:
        """创建并返回模型实例。

        Args:
            model_path: 模型权重或配置路径。
            task: 任务类型（detect / classify / segment / pose / obb / rt_detr）。

        Returns:
            YOLO 或 RTDETR 模型实例。
        """
        from openly.modules.training.models.yolo.ultralytics import YOLO
        return YOLO(model_path, task)

    def _hook_resolve_data_path(
        self, data_parent: Path, split: str, param_group: str,  # noqa: ARG002
    ) -> tuple[str, str]:
        """解析数据集路径，返回 (data_path, effective_split)。

        仅做 yaml 卫生修正（去掉 ``path``、校正 ``train``/``val`` 相对路径）
        与空集检查。训练期 ``split=train`` / val 为空时真正的验证路径对齐
        由 ``_cb_pretrain_routine_start`` 在内存中完成，不改写 yaml 的 val。

        Args:
            data_parent: 数据集根目录。
            split: 用户选择的分割方式（"train" / "val"）。
            param_group: 当前操作分组（"train" / "val"），保留供子类区分。

        Returns:
            (data_path, effective_split): yaml 路径和实际生效的 split。
        """
        effective_split = split
        yaml_path = data_parent / "dataset.yaml"
        if yaml_path.exists():
            data = read_yaml(yaml_path)
            corrected = False

            # ── 移除 path 字段（ultralytics 回退到 yaml 父目录） ──
            if "path" in data:
                del data["path"]
                corrected = True

            # ── 修正 train / val 相对路径 ──
            if data.get("train") != "train/images":
                data["train"] = "train/images"
                corrected = True
            if data.get("val") != "val/images":
                data["val"] = "val/images"
                corrected = True

            # ── val 为空时回退 split（训练期路径对齐交给回调） ──
            if split == "val":
                val_path = self._hook_resolve_val_path(str(yaml_path))
                try:
                    self._hook_validate_val_exists(val_path)
                except AssertionError:
                    LOGGER.warning(f"验证集为空 path={val_path}，回退为 train")
                    effective_split = "train"

            if corrected:
                write_yaml(yaml_path, data)
                LOGGER.info(f"已修正数据集 YAML 路径配置 path={yaml_path}")

            # ── 检查训练集非空 ──
            self._hook_validate_train_exists(yaml_path)

        return str(yaml_path), effective_split

    def _hook_resolve_val_path(self, data_path: str) -> Path:
        """解析验证集路径。

        Args:
            data_path: 已解析的数据集路径字符串。

        Returns:
            验证集目录路径。
        """
        return Path(data_path).parent / "val"

    def _hook_validate_val_exists(self, val_path: Path) -> None:
        """验证验证集样本存在性，不存在则抛出 AssertionError。

        Args:
            val_path: 验证集目录路径。
        """
        vals = glob_module.glob(str(val_path / "**" / "**.txt"), recursive=True)
        assert vals, "数据集中不存在验证样本，请至少添加一个验证集样本再开始训练"

    def _hook_validate_train_exists(self, yaml_path: Path) -> None:
        """验证训练集样本存在性，不存在则抛出 AssertionError。

        Args:
            yaml_path: dataset.yaml 路径。
        """
        train_path = yaml_path.parent / "train"
        imgs = glob_module.glob(str(train_path / "**" / "*.jpg"), recursive=True)
        imgs += glob_module.glob(str(train_path / "**" / "*.png"), recursive=True)
        imgs += glob_module.glob(str(train_path / "**" / "*.bmp"), recursive=True)
        assert imgs, "数据集中不存在训练样本，请至少添加一个训练集样本"

    def _hook_supports_sahi(self) -> bool:
        """是否支持 SAHI 切片预测/训练。"""
        return True

    def _hook_ensure_semantic_masks(self, data_yaml: str) -> str:
        """确保语义分割训练数据就绪，返回实际使用的数据路径。

        基类默认透传；``YoloSemantic`` 覆写为生成掩膜与训练专用 yaml。

        Args:
            data_yaml: 当前数据 yaml 路径。

        Returns:
            实际使用的数据 yaml 路径。
        """
        return data_yaml

    def _hook_extract_slice_segments(self, result: Any) -> Any:
        """从 SAHI 切片结果中提取分割多边形（如有）。

        Args:
            result: ultralytics Results 对象。

        Returns:
            分割多边形 (N, *, 2) 或 None。
        """
        return result.masks.xy if result.masks is not None else None

    def _hook_sahi_concat(
        self, slice_results: list[SliceResults], ori_w: int, ori_h: int,
    ) -> SliceResults:
        """SAHI 切片结果合并策略。

        Args:
            slice_results: 切片结果列表。
            ori_w: 原图宽度。
            ori_h: 原图高度。

        Returns:
            合并后的 SliceResults。
        """
        return SliceResults.box_concate(slice_results)

    def _hook_extract_prediction(self, result: Any) -> AnnotationInstances:
        """从 ultralytics 预测结果中提取结构化数据（detect 默认：boxes）。

        子类重写此方法以提取任务特定的数据类型。

        Args:
            result: ultralytics Results 对象。

        Returns:
            AnnotationInstances 对象。
        """
        boxes = result.boxes.xyxyn if result.boxes is not None else None
        if boxes is None:
            raise SyntaxError("预测结果中无检测框数据")

        boxes_list = AnnotationInstances._array_to_boxes(
            boxes, cls=result.boxes.cls, conf=result.boxes.conf,
        )
        return AnnotationInstances(
            bboxes=Bboxes(boxes_list) if boxes_list else None,
            normalized=True,
            ori_shape=result.orig_shape,
            im_file=result.path,
        )

    def _hook_encode_keypoints(self, keypoints: Any, result: Any) -> tuple:
        """编码关键点数据（含可见性标记）。

        Args:
            keypoints: 归一化关键点张量 (N, nkpt, ndim)。
            result: ultralytics Results 对象。

        Returns:
            (nkpt, ndim, 处理后的 keypoints 张量)。
        """
        import numpy as np
        import torch

        nkpt, ndim = 0, 0
        if keypoints is not None:
            nkpt, ndim = keypoints.shape[1:]
            if result.keypoints.has_visible:
                keypoints = (
                    torch.cat([keypoints, result.keypoints.conf], -1)
                    if isinstance(keypoints, torch.Tensor)
                    else np.concatenate([keypoints, result.keypoints.conf], -1)
                )
        return nkpt, ndim, keypoints

    def _hook_save_pred_label(self, anno: AnnotationInstances) -> None:
        """保存预测标签为 YOLO TXT 格式。

        标签输出路径通过 ``_pred_path_for(anno.im_file)`` 推导。

        Args:
            anno: AnnotationInstances 对象。
        """
        try:
            label_file = self._pred_path_for(anno.im_file)
            if not Path(label_file).parent.exists():
                Path(label_file).parent.mkdir(parents=True, exist_ok=True)
            write_txt(label_file, anno.get_yolo_data())
        except Exception:
            LOGGER.exception(f"保存预测标签失败 file={anno.im_file}")

    def _hook_get_model_items(self, task: str) -> list[str] | None:
        """获取模型选项列表（用于 UI）。

        Args:
            task: 任务名称。

        Returns:
            模型选项列表，或 None 表示使用默认逻辑。
        """
        return None

    def _hook_engine_overrides(self, mode: str) -> dict[str, Any]:  # noqa: ARG002
        """返回传给 ultralytics train / val / predict 的自定义类。

        默认不注入，检测等任务保持原预处理。分类任务覆盖此方法，改用 LetterBox。

        Args:
            mode: 当前操作，``train`` / ``val`` / ``predict``。

        Returns:
            关键字参数字典，例如 ``{"trainer": SomeTrainer}``。空字典表示使用默认类。
        """
        return {}
