"""数据验证工具模块。

纯 Python 实现，无 Qt 依赖。
"""

from __future__ import annotations

import glob as glob_module
from pathlib import Path
from random import sample

from PIL import Image, ImageOps

from openly.modules.training.models.yolo.ultralytics.data.utils import (
    exif_size, FORMATS_HELP_MSG, check_det_dataset, img2label_paths,
)
from openly.modules.training.models.yolo.ultralytics.utils import ROOT
from openly.modules.training.models.yolo.ultralytics.utils.checks import check_file
from openly.modules.training.models.yolo.ultralytics.nn.tasks import (
    guess_model_task, yaml_model_load, parse_model,
)
from openly.share.ops.modeling import attempt_load_one_weight
from openly.share import IMG_FORMATS, LOGGER

from openly.share.file_io import read_yaml, write_yaml


def get_default_dataset(root: str | Path, task: str) -> dict:
    """为指定任务类型创建默认数据集结构。

    Args:
        root: 数据集根目录。
        task: 任务类型（"classify" 或其他）。

    Returns:
        包含数据集配置的字典。
    """
    root = Path(root)
    if task != "classify":
        (root / "train.txt").touch()
        (root / "val.txt").touch()
        return {"names": [], "path": "./", "train": "train.txt", "val": "val.txt"}
    else:
        (root / "train").mkdir(parents=True, exist_ok=True)
        (root / "val").mkdir(parents=True, exist_ok=True)
        return {"names": [], "path": "./"}


def verify_image(args: tuple) -> tuple:
    """验证单张图像。

    从 ``APP.Data.__init__.verify_image`` 迁移。

    Args:
        args: ``((im_file, cls), prefix)`` 元组。

    Returns:
        ``((im_file, cls), nf, nc, msg, shape)`` 元组。
    """
    (im_file, cls), prefix = args
    nf, nc, msg = 0, 0, ""
    try:
        im = Image.open(im_file)
        im.verify()
        shape = exif_size(im)
        shape = (shape[1], shape[0])  # hw
        assert (shape[0] > 9) & (shape[1] > 9), f"image size {shape} <10 pixels"
        assert im.format.lower() in IMG_FORMATS, f"Invalid image format {im.format}. {FORMATS_HELP_MSG}"
        if im.format.lower() in {"jpg", "jpeg"}:
            with open(im_file, "rb") as f:
                f.seek(-2, 2)
                if f.read() != b"\xff\xd9":
                    ImageOps.exif_transpose(Image.open(im_file)).save(
                        im_file, "JPEG", subsampling=0, quality=100
                    )
                    msg = f"{prefix}WARNING ⚠️ {im_file}: corrupt JPEG restored and saved"
        nf = 1
    except Exception as e:
        nc = 1
        msg = f"{prefix}WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}"
    return (im_file, cls), nf, nc, msg, shape


def format_im_files(im_files: str | Path | list[str | Path]) -> list[str]:
    """标准化图像文件路径列表。

    Args:
        im_files: 单个路径或路径列表。

    Returns:
        标准化后的绝对路径字符串列表。
    """
    im_files = im_files if isinstance(im_files, list) else [im_files]
    return [str(Path(f)) for f in im_files]


def verify_pred_label(
    im_file: str,
    lb: str,
    num_cls: int,
    keypoint: bool,
    nkpt: int,
    ndim: int,
    prefix: str,
) -> tuple:
    """验证预测标签的格式和内容。

    从 ``APP.Data.utils.verify_pred_label`` 迁移。

    Args:
        im_file: 图像文件路径。
        lb: 标签文本。
        num_cls: 类别数量。
        keypoint: 是否为关键点任务。
        nkpt: 关键点数量。
        ndim: 关键点维度。
        prefix: 日志前缀。

    Returns:
        ``(lb, segments, keypoints, msg)`` 元组。
    """
    import numpy as np
    from openly.share.ops.geometry import segments2boxes

    try:
        segments, keypoints, msg = [], None, ""
        lb = [x.split() for x in lb.strip().splitlines() if len(x)]
        if any(len(x) > 7 for x in lb) and (not keypoint):
            classes = np.array([x[0] for x in lb], dtype=np.float32)
            segments = [np.array(x[1:-1], dtype=np.float32).reshape(-1, 2) for x in lb]
            confs = np.array([x[-1] for x in lb], dtype=np.float32)
            lb = np.concatenate(
                (classes.reshape(-1, 1), segments2boxes(segments), confs.reshape(-1, 1)), 1
            )
        lb = np.array(lb, dtype=np.float32)

        if nl := len(lb):
            if keypoint:
                assert lb.shape[1] == (6 + nkpt * ndim), f"labels require {(6 + nkpt * ndim)} columns each"
                points = lb[:, 6:].reshape(-1, ndim)[:, :2]
            else:
                assert lb.shape[1] == 6, f"labels require 6 columns, {lb.shape[1]} columns detected"
                points = lb[:, 2:]
            assert points.max() <= 1, f"non-normalized or out of bounds coordinates {points[points > 1]}"
            assert lb.min() >= 0, f"negative label values {lb[lb < 0]}"

            max_cls = lb[:, 1].max()
            assert max_cls < num_cls, (
                f"Label class {int(max_cls)} exceeds dataset class count {num_cls}. "
                f"Possible class labels are 0-{num_cls - 1}"
            )
            _, i = np.unique(lb, axis=0, return_index=True)
            if len(i) < nl:
                lb = lb[i]
                if segments:
                    segments = [segments[x] for x in i]
                msg = f"{prefix}WARNING ⚠️ {im_file}: {nl - len(i)} duplicate labels removed"
        else:
            lb = np.zeros((0, (6 + nkpt * ndim) if keypoint else 6), dtype=np.float32)

        if keypoint:
            keypoints = lb[:, 6:].reshape(-1, nkpt, ndim)
            if ndim == 2:
                kpt_mask = np.where(
                    (keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0
                ).astype(np.float32)
                keypoints = np.concatenate([keypoints, kpt_mask[..., None]], axis=-1)
        lb = lb[:, :6]
        return lb, segments, keypoints, msg
    except Exception as e:
        msg = f"{prefix}WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}"
        return [None, None, None, msg]


# ═══════════════════════════════════════════════════════════
# 数据集 & 模型推断
# ═══════════════════════════════════════════════════════════


def check_dataset(root: str | Path | None, task: str) -> Path:
    """验证并构建检测数据集结构。

    若 root 不存在则回退到项目默认 data/dataset 路径。
    若 dataset.yaml 不存在则自动生成。

    Args:
        root: 数据集根目录或 yaml 路径。
        task: 任务类型（"classify" 或其他）。

    Returns:
        数据集 yaml 文件路径。

    Raises:
        FileNotFoundError: 数据集路径不存在。
    """
    if root is None or root == "" or not Path(root).exists():
        # 回退到默认路径——调用者应注入项目路径
        LOGGER.warning(f"数据集 {root} 不存在")
        return Path(".")  # 调用者负责设置正确的默认值

    if task == "classify":
        root = Path(root) / "dataset.yaml"
    root = Path(root)
    if not root.exists():
        write_yaml(root, get_default_dataset(root.parent, task))

    data = read_yaml(root)
    if not Path(data["path"]).is_absolute():
        path = (root.parent / data["path"]).resolve()
        if not path.exists():
            raise FileNotFoundError(f"数据集路径 {data['path']} 和 {path} 不存在")
    elif not Path(data["path"]).exists():
        raise FileNotFoundError(f"数据集路径 {data['path']} 不存在")
    return root


def guess_dataset_task(dataset: str | Path) -> list[str]:
    """检查数据集支持的可用任务类型。

    Args:
        dataset: 数据集路径。文件夹为分类数据集，yaml 为检测/分割/关键点/obb 数据集。

    Returns:
        任务类型列表，如 ``["classify", "detect", "segment", "obb", "pose"]``。
    """
    from openly.data.formats.labels import read_label_file

    if not dataset or not Path(dataset).exists():
        return ["classify", "detect", "segment", "obb", "pose"]
    dataset = Path(dataset)
    if dataset.is_dir():
        return ["classify"]
    elif dataset.suffix == ".yaml":
        try:
            data = check_det_dataset(dataset)
        except Exception:
            return ["classify", "detect", "segment", "obb", "pose"]
        train_path = data["train"]
        val_path = data["val"]
        with open(train_path) as f:
            train_img = f.read().strip().splitlines()
        with open(val_path) as f:
            val_img = f.read().strip().splitlines()
        if len(train_img) == 0 and len(val_img) == 0:
            return ["classify", "detect", "segment", "obb", "pose"]

        label_len = []
        src_imgs = train_img if len(train_img) > 0 else val_img
        for img in sample(src_imgs, min(10, len(src_imgs))):
            img = str(Path(data["path"]) / img if img.startswith(".") else img)
            label_path = img2label_paths([img])[0]
            label = read_label_file(label_path)
            if len(label) == 0:
                continue
            label_len += [len(l) for l in label]

        if len(label_len) == 0:
            return ["detect", "segment", "obb", "pose"]
        elif label_len == [5] * len(label_len):
            return ["detect"]
        elif label_len == [9] * len(label_len):
            return ["obb"]
        elif min(label_len) == max(label_len):
            return ["pose"]
        else:
            return ["segment"]
    else:
        raise SyntaxError(f"数据集 {dataset} 格式错误，应为分类文件夹或 yaml 数据集文件")


def get_models(task: str) -> list[str]:
    """根据任务类型获取可用的 ultralytics 模型配置列表。

    Args:
        task: 任务类型（"detect", "segment", "pose", "obb", "classify" 等）。

    Returns:
        模型配置文件名列表。
    """
    models = glob_module.glob(
        str(ROOT / "cfg" / "models" / task / "**"), recursive=False
    )
    return [Path(m).name for m in models]


def guess_pt_task(model: str | Path) -> str:
    """从 .pt 模型文件推断任务类型。

    Args:
        model: .pt 或 .pth 模型文件路径。

    Returns:
        任务类型字符串（"detect", "segment", "pose", "obb", "classify"）。

    Raises:
        AssertionError: 模型文件不存在或格式不正确。
    """
    model = Path(model)
    assert model.exists() and model.suffix in (".pt", ".pth"), (
        f"模型 {model} 不存在或不为 pt 模型"
    )
    ckpt, _ = attempt_load_one_weight(str(model), "cpu")
    return ckpt.task


def guess_yaml_task(model: str | Path) -> str:
    """从 .yaml 模型配置文件推断任务类型。

    Args:
        model: .yaml 或 .yml 模型配置文件路径。

    Returns:
        任务类型字符串。

    Raises:
        AssertionError: 模型文件不存在或格式不正确。
    """
    model = check_file(str(model))
    model = Path(model)
    assert model.exists() and model.suffix in (".yaml", ".yml"), (
        f"模型 {model} 不存在或不为 yaml 文件"
    )
    net = yaml_model_load(model)
    parsed = parse_model(net, 3, False)[0]
    return guess_model_task(parsed)
