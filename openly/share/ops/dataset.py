"""数据集工具 —— 线程数与 YOLO 数据集校验的共享入口。

``NUM_THREADS`` 为独立常量，不依赖 ultralytics。
``check_det_dataset`` / ``check_cls_dataset`` 延迟转调 vendored ultralytics，
避免 ``share`` 在 import 时加载训练引擎。
"""

from __future__ import annotations

import os
from pathlib import Path


NUM_THREADS = min(8, max(1, (os.cpu_count() or 1) - 1))


def check_class_names(names: list | dict) -> dict[int, str]:
    """将类别名称规范为 ``{int: str}``。

    不依赖 ultralytics；不含 ImageNet ``n0*`` 映射（datasets 用不到）。

    Args:
        names: 类别名称列表或索引→名称字典。

    Returns:
        整数索引到名称的字典。

    Raises:
        KeyError: 索引不连续或超出 ``0..n-1``。
    """
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v) for k, v in names.items()}
    n = len(names)
    if n and max(names.keys()) >= n:
        raise KeyError(
            f"{n}-class dataset requires class indices 0-{n - 1}, "
            f"but you have invalid class indices "
            f"{min(names.keys())}-{max(names.keys())}"
        )
    return names


def check_det_dataset(
    dataset: str,
    autodownload: bool = True,
    split: str = "",
) -> dict:
    """解析检测/分割/姿态/OBB 数据集 yaml，返回路径与类别信息。

    延迟导入 vendored ultralytics，调用方无需直接依赖训练模块。

    Args:
        dataset: 数据集路径或 yaml 描述文件。
        autodownload: 本地不存在时是否自动下载。
        split: 调用方所需的数据划分。

    Returns:
        解析后的数据集信息字典（含 train/val/names 等）。
    """
    import openly.modules.training.models.yolo  # noqa: F401  — 注册 vendored sys.path
    from openly.modules.training.models.yolo.ultralytics.data.utils import (
        check_det_dataset as _check_det_dataset,
    )

    return _check_det_dataset(dataset, autodownload=autodownload, split=split)


def check_cls_dataset(dataset: str | Path, split: str = "") -> dict:
    """解析分类数据集目录，返回路径与类别信息。

    Args:
        dataset: 数据集目录或名称。
        split: 数据划分（val / test / 空）。

    Returns:
        解析后的数据集信息字典（含 train/val/nc/names 等）。
    """
    import openly.modules.training.models.yolo  # noqa: F401  — 注册 vendored sys.path
    from openly.modules.training.models.yolo.ultralytics.data.utils import (
        check_cls_dataset as _check_cls_dataset,
    )

    return _check_cls_dataset(dataset, split=split)
