"""RT-DETR 在线切片 Trainer / Validator / Predictor。

检测切片的数据集与原图合并沿用 ``slice_detect``。
模型构建和后处理保持 RT-DETR，避免套上 YOLO 检测头的 NMS 与损失。
"""

from __future__ import annotations

from copy import copy
from typing import Any

import torch

from ultralytics.models.rtdetr.predict import RTDETRPredictor
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRValidator
from ultralytics.utils.torch_utils import unwrap_model

from openly.modules.training.models.yolo.slice_detect import (
    SliceDetectPredictor,
    SliceDetectValidator,
    _slice_enabled,
    build_slice_dataset,
)


class SliceRTDETRTrainer(RTDETRTrainer):
    """RT-DETR 训练器：训练集与训练内验证使用在线切片数据集。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建在线切片检测数据集。

        Args:
            img_path: 图像路径。
            mode: ``train`` / ``val``。
            batch: batch 大小。

        Returns:
            ``SliceYOLODataset``。
        """
        gs = max(int(unwrap_model(self.model).stride.max() if self.model is not None else 0), 32)
        return build_slice_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=gs,
        )

    def get_validator(self) -> SliceRTDETRValidator:
        """返回 RT-DETR 后处理的切片验证器。

        Returns:
            ``SliceRTDETRValidator``。
        """
        return SliceRTDETRValidator(
            self.test_loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks,
        )


class SliceRTDETRValidator(SliceDetectValidator):
    """RT-DETR 验证器：解码器输出转框后，再按原图合并计分。"""

    def postprocess(
        self, preds: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor],
    ) -> list[dict[str, torch.Tensor]]:
        """用 RT-DETR 的置信度过滤，输出与检测验证器相同的框字典。

        Args:
            preds: 解码器输出，形状 ``(bs, num_queries, 6)``。

        Returns:
            每张切片的 ``bboxes`` / ``conf`` / ``cls``。
        """
        return RTDETRValidator.postprocess(self, preds)


class SliceRTDETRPredictor(SliceDetectPredictor):
    """RT-DETR 预测器：切片推理使用 RT-DETR 后处理，再合并回原图。"""

    scale_fill = True

    def postprocess(self, preds: Any, img: torch.Tensor, orig_imgs: Any) -> list[Any]:
        """把 RT-DETR 归一化框映射到切片像素坐标。

        Args:
            preds: 模型输出。
            img: 网络输入。
            orig_imgs: 切片原图。

        Returns:
            每张切片一张 ``Results``。
        """
        return RTDETRPredictor.postprocess(self, preds, img, orig_imgs)

    def stream_inference(self, source=None, model=None, *args: Any, **kwargs: Any):
        """未开切片时走 RT-DETR 预测器，避免落到 YOLO NMS。"""
        if not _slice_enabled(self.args):
            yield from RTDETRPredictor.stream_inference(self, source, model, *args, **kwargs)
            return
        yield from SliceDetectPredictor.stream_inference(self, source, model, *args, **kwargs)
