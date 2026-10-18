"""分类任务 LetterBox 预处理。

用 ``ClassifyLetterBox`` 替换分类默认的 ``RandomResizedCrop`` / ``CenterCrop``，
训练、验证和预测都按比例缩放并填充，保留整张图像。
"""

from __future__ import annotations

from copy import copy

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from ultralytics.data.augment import ClassifyLetterBox, DEFAULT_MEAN, DEFAULT_STD
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.models.yolo.classify import (
    ClassificationPredictor,
    ClassificationTrainer,
    ClassificationValidator,
)


def _letterbox_hw(size: int | tuple[int, ...] | list[int]) -> tuple[int, int]:
    """把 imgsz 规范成 ``(高, 宽)``。

    Args:
        size: 整数边长，或 Ultralytics 的 ``[高, 宽]`` 列表。

    Returns:
        目标高宽。
    """
    if isinstance(size, int):
        return size, size
    vals = [int(v) for v in size]
    if len(vals) == 1:
        return vals[0], vals[0]
    return vals[0], vals[1]


class PilClassifyLetterBox:
    """把 ``ClassifyLetterBox`` 接到 torchvision 流水线。

    ``ClassificationDataset`` 在调用 ``torch_transforms`` 之前已把图像转成 PIL。
    ``ClassifyLetterBox`` 只接受 HWC ndarray，这里做双向转换，后续翻转和颜色增强
    仍然收到 PIL 图像。``auto=False``，输出严格等于目标高宽。
    """

    def __init__(self, size: int | tuple[int, ...] | list[int] = (640, 640)):
        """按目标尺寸创建 letterbox。

        Args:
            size: 整数边长，或 ``(高, 宽)`` / ``[高, 宽]``。
        """
        self.size = _letterbox_hw(size)
        self._box = ClassifyLetterBox(size=self.size, auto=False)

    def __call__(self, im: Image.Image | np.ndarray) -> Image.Image:
        """等比缩放并填充，返回 PIL 图像。

        Args:
            im: PIL 图像或 HWC ndarray。

        Returns:
            填充到目标尺寸的 RGB PIL 图像。
        """
        if isinstance(im, Image.Image):
            arr = np.asarray(im)
        else:
            arr = im
        return Image.fromarray(self._box(arr))


def letterbox_val_transforms(size: int | tuple[int, ...] | list[int]) -> T.Compose:
    """验证和预测用的 letterbox 变换。

    不做随机增强。归一化与分类默认的 ``DEFAULT_MEAN`` / ``DEFAULT_STD`` 一致。

    Args:
        size: 目标尺寸，整数或 ``[高, 宽]``。

    Returns:
        torchvision 变换组合。
    """
    return T.Compose(
        [
            PilClassifyLetterBox(size),
            T.ToTensor(),
            T.Normalize(mean=torch.tensor(DEFAULT_MEAN), std=torch.tensor(DEFAULT_STD)),
        ]
    )


class LetterboxClassifyDataset(ClassificationDataset):
    """分类数据集：几何变换改为 letterbox，其余增强沿用父类。"""

    def __init__(self, root, args, augment: bool = False, prefix: str = "", names=None):
        """在父类建好变换后，把裁剪换成 letterbox。

        训练仍走 ``classify_augmentations``（翻转、``auto_augment``、HSV、随机擦除），
        只替换开头的 ``RandomResizedCrop``。验证不裁剪、不拉伸。

        Args:
            root: 分类数据集目录（类别子文件夹）。
            args: 训练或验证参数。
            augment: 为 True 时使用训练增强。
            prefix: 日志前缀，同时用于选择 split 的 fraction。
            names: 类别名，用于把文件夹对齐到模型类别顺序。
        """
        super().__init__(root, args, augment, prefix, names)
        if augment:
            # 父类已按参数建好增强链，只换掉会裁掉图像的第一步
            steps = list(self.torch_transforms.transforms)
            steps[0] = PilClassifyLetterBox(args.imgsz)
            self.torch_transforms = T.Compose(steps)
        else:
            self.torch_transforms = letterbox_val_transforms(args.imgsz)


class LetterboxClassifyTrainer(ClassificationTrainer):
    """分类训练器：训练集和训练中的验证集都使用 letterbox 数据集。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch=None) -> LetterboxClassifyDataset:  # noqa: ARG002
        """创建 letterbox 分类数据集。

        Args:
            img_path: 图像目录。
            mode: ``train`` 时开启增强，其余关闭。
            batch: 未使用，与父类签名保持一致。

        Returns:
            Letterbox 分类数据集。
        """
        return LetterboxClassifyDataset(
            root=img_path,
            args=self.args,
            augment=mode == "train",
            prefix="train" if mode == "train" else self.args.split,
            names=self.data["names"],
        )

    def get_validator(self) -> LetterboxClassifyValidator:
        """返回使用同一套 letterbox 数据集的验证器。

        Returns:
            ``LetterboxClassifyValidator`` 实例。
        """
        return LetterboxClassifyValidator(
            self.test_loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )


class LetterboxClassifyValidator(ClassificationValidator):
    """分类验证器：独立验证不裁剪图像。"""

    def build_dataset(self, img_path: str) -> LetterboxClassifyDataset:
        """创建不带增强的 letterbox 分类数据集。

        Args:
            img_path: 验证图像目录。

        Returns:
            Letterbox 分类数据集。
        """
        return LetterboxClassifyDataset(
            root=img_path,
            args=self.args,
            augment=False,
            prefix=self.args.split,
            names=self.names,
        )


class LetterboxClassifyPredictor(ClassificationPredictor):
    """分类预测器：忽略权重里保存的 CenterCrop，始终 letterbox。"""

    def setup_source(self, source) -> None:
        """设置输入源，并装上验证用的 letterbox 变换。

        ``host_transforms`` 与 ``device_transform`` 置空后，父类 ``preprocess``
        会整段执行 ``self.transforms``，而不会套用 ``Resize`` + ``CenterCrop``。

        Args:
            source: 预测输入源。
        """
        super(ClassificationPredictor, self).setup_source(source)
        self.transforms = letterbox_val_transforms(self.imgsz)
        self.host_transforms = None
        self.device_transform = None
